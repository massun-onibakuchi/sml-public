// Playing strength of endgame proofs (docs/specs/search.md#endgame-proofs): one ONNX actor's
// PUCT search with proofs (player A) against the same search without them (player B),
// seat-swapped from initial setups. Every exposed decision of every game is then audited
// by the solver, independently of how it was played: certified wins the actor did not keep,
// and choices proven to let the opponent force a win while some alternative was not. Each
// B error becomes a before/after sample: the proof-enabled search re-run on that decision.
// Finally both searches are timed on the audited endgame decisions. Every game's result,
// choice digest and audited errors are written too, so runs sharing setups and seeds can
// be compared game by game; `audit=h_res` audits with the solver's bound terms off, so the
// audit stays fixed across solver versions. At every audited endgame decision of either
// player, the root queries of player A's proofs -- the actor's win, and the loss after the
// choice played -- are replayed at A's horizon and root budget with the relaxed release
// alone, with the purchase terms, with the draws bound and with all of them; per-setting
// statuses, nodes and time are counted and the first queries whose status changes listed.
//
//   CPPSML_ORT_LIB=<libonnxruntime> cppsml_proof_strength <actor dir> <pairs> <out.json>
//       [simulations=128] [horizon=4] [root_budget=100000] [entry_budget=2000]
//       [workers=4] [concurrent=8] [arena_root=2026110500] [baseline_simulations=simulations]
//       [audit=full|h_res]
#include "cppsml/arena/arena.hpp"
#include "cppsml/common/public_state.hpp"
#include "cppsml/inference/search_evaluator.hpp"
#include "cppsml/search/search.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/episode/start.hpp"
#include "cppsml/common/game.hpp"
#include "dfpn/solver_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cppsml;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kMaxGamePlies = 160;
// The audit's own proof query, larger than any configured player's.
constexpr std::uint32_t kAuditHorizon = 4;
constexpr std::uint64_t kAuditBudget = 400'000;
// Complete-world check nodes per audit certificate.
constexpr std::uint64_t kCheckLimit = 300'000;
constexpr std::uint16_t kEndgamePrestige = 10;
constexpr std::size_t kSampleLimit = 40;
constexpr std::size_t kLatencyLimit = 160;

std::string argument(int argc, char** argv, int index, const char* fallback) {
    return argc > index ? argv[index] : fallback;
}

std::string json_string(const std::string& value) {
    std::string out = "\"";
    for (const char c : value) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + '"';
}

// FNV-1a over a game's exposed choice keys: equal digests mean the same play, so runs that
// share setups and seeds can be compared game by game.
std::string choices_digest(const std::vector<std::string>& choices) {
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    for (const std::string& key : choices) {
        for (const char c : key) hash = (hash ^ static_cast<unsigned char>(c)) * 0x100000001B3ULL;
        hash = (hash ^ 0xFFU) * 0x100000001B3ULL;
    }
    std::ostringstream out;
    out << std::hex << hash;
    return out.str();
}

// A certified win is kept when the played choice still proves a win, missed when it is
// refuted within the audit horizon, and unresolved when the audit budget decides neither.
struct Audit {
    std::uint64_t decisions{};
    std::uint64_t endgame_decisions{};
    std::uint64_t certified_wins{};
    std::uint64_t kept_wins{};
    std::uint64_t missed_wins{};
    std::uint64_t unresolved_wins{};
    // Each audit certificate checked over every compatible complete world.
    std::uint64_t certificates_valid{};
    std::uint64_t certificates_invalid{};
    std::uint64_t certificates_incomplete{};
    std::uint64_t losing_choices{};
    std::uint64_t losing_with_alternative{};
    std::uint64_t losing_without_alternative{};
};

// One game's audited errors, indexed by player (A first).
struct GameErrors {
    std::array<std::uint32_t, 2> missed{};
    std::array<std::uint32_t, 2> losing{};
};

struct Sample {
    std::string player;
    std::string category;
    std::uint64_t pair{};
    std::uint8_t orientation{};
    std::uint32_t ply{};
    std::uint8_t seat{};
    std::array<std::uint16_t, kPlayerCount> prestige{};
    std::string phase;
    std::string chosen;
    std::string certified;
    std::string proof_search;
    std::string proof_search_verdict;
    Decision view;
};

// The solver's verdicts on one decision, from its actor's own view: the audit's at its own
// horizon, budget and bound terms, and any proof search's root queries.
class Auditor {
public:
    Auditor(const Catalog& catalog, const internal::BoundTerms terms)
        : solver_(kMaxGamePlies, catalog), catalog_(catalog), terms_(terms) {}

    // A certified first choice of the actor, if the actor can force a win; its certificate
    // is then checked over every compatible complete world.
    std::optional<TurnChoice> certified_win(const Decision& view, Audit& audit) {
        const internal::ProofOutcome outcome = win(view, kAuditHorizon, kAuditBudget, terms_);
        if (outcome.status != internal::ProofStatus::Proven) return std::nullopt;
        const internal::CertificateCheck check = internal::check_certificate(
            solver_.certificate(), view, kMaxGamePlies, catalog_,
            kCheckLimit);
        switch (check.verdict) {
            case internal::CertificateVerdict::Valid: ++audit.certificates_valid; break;
            case internal::CertificateVerdict::Invalid:
                ++audit.certificates_invalid;
                std::cerr << "INVALID certificate at ply " << view.state.game_ply << ": "
                          << check.failure << "\n";
                break;
            case internal::CertificateVerdict::Incomplete: ++audit.certificates_incomplete; break;
        }
        return outcome.choice;
    }

    // Whether the actor still forces a win after `choice`.
    internal::ProofStatus keeps_win(const Decision& view, const TurnChoice& choice) {
        const std::uint8_t seat = actor(view);
        const internal::ProofGame game(seat, internal::ProverKnowledge::OwnView, kMaxGamePlies, catalog_);
        internal::ProofNode after;
        game.after_choice(internal::decision_node(view), choice, after);
        return solver_
            .solve(after, query(view, seat, internal::ProverKnowledge::OwnView, kAuditHorizon, kAuditBudget, terms_))
            .status;
    }

    // Whether the other seat forces a win after `choice`, knowing only what is public.
    bool loses(const Decision& view, const TurnChoice& choice) {
        return loss(view, choice, kAuditHorizon, kAuditBudget, terms_).status == internal::ProofStatus::Proven;
    }

    // The actor's own win, as a proof search's root query.
    internal::ProofOutcome win(
        const Decision& view, const std::uint32_t horizon, const std::uint64_t budget,
        const internal::BoundTerms terms) {
        return solver_.solve(
            internal::decision_node(view),
            query(view, actor(view), internal::ProverKnowledge::OwnView, horizon, budget, terms));
    }

    // The other seat's win after `choice` from public knowledge, as a proof search verifies
    // the choice it is about to play.
    internal::ProofOutcome loss(
        const Decision& view, const TurnChoice& choice, const std::uint32_t horizon,
        const std::uint64_t budget, const internal::BoundTerms terms) {
        const std::uint8_t other = next_seat(view.state, actor(view));
        Decision shared = view;
        internal::conceal_all(shared.state);
        const internal::ProofGame game(other, internal::ProverKnowledge::Public, kMaxGamePlies, catalog_);
        internal::ProofNode after;
        game.after_choice(internal::decision_node(shared), choice, after);
        return solver_.solve(after, query(view, other, internal::ProverKnowledge::Public, horizon, budget, terms));
    }

private:
    static std::uint8_t actor(const Decision& view) { return view.state.current_player; }
    static internal::ProofQuery query(
        const Decision& view, const std::uint8_t prover, const internal::ProverKnowledge knowledge,
        const std::uint32_t horizon, const std::uint64_t budget, const internal::BoundTerms terms) {
        internal::ProofQuery query;
        query.prover = prover;
        query.knowledge = knowledge;
        query.start_ply = view.state.game_ply;
        query.horizon_turns = horizon;
        query.node_budget = budget;
        query.terms = terms;
        return query;
    }

    internal::ProofSolver solver_;
    const Catalog& catalog_;
    internal::BoundTerms terms_;
};

// Deployed-query ablations: relaxed releases, purchase terms, draws, and the complete
// envelope without the coupled final turn or the opponent purchase race. The first and
// last are compared query by query.
struct ReplaySetting {
    const char* name;
    internal::BoundTerms terms;
};
constexpr internal::BoundTerms kRelaxedTerms{.hold_limit = false, .gem_supply = false,
                                             .draws = false, .final_score = false, .race = false,
                                             .secure_plan = false, .blocking = false};
constexpr ReplaySetting kReplaySettings[] = {
    {"h_res", kRelaxedTerms},
    {"h_res+h_cap+h_n", {.draws = false, .final_score = false, .race = false, .secure_plan = false,
                         .blocking = false}},
    {"h_res+draws", {.hold_limit = false, .gem_supply = false, .final_score = false, .race = false,
                     .secure_plan = false, .blocking = false}},
    {"independent-final", {.final_score = false}},
    {"no-race", {.race = false}},
    {"no-plan", {.secure_plan = false}},
    {"no-block", {.blocking = false}},
    {"full", {}},
};
constexpr std::size_t kReplaySettingCount = std::size(kReplaySettings);

// One kind of root query replayed under every setting: statuses per setting (order Proven,
// Disproven, Unknown), nodes and seconds per setting, and statuses by pair of the first and
// last settings.
struct QueryReplay {
    std::array<std::array<std::uint64_t, 3>, kReplaySettingCount> statuses{};
    std::array<std::uint64_t, kReplaySettingCount> nodes{};
    std::array<double, kReplaySettingCount> seconds{};
    std::array<std::array<std::uint64_t, 3>, 3> transitions{};
};

// A replayed query whose status differs between the first and last settings.
struct ReplayChange {
    std::string kind;
    std::uint64_t pair{};
    std::uint8_t orientation{};
    std::uint32_t ply{};
    std::uint8_t seat{};
    std::array<std::uint16_t, kPlayerCount> prestige{};
    std::string chosen;
    std::array<internal::ProofStatus, kReplaySettingCount> statuses{};
    std::array<std::uint64_t, kReplaySettingCount> nodes{};
    std::string certified;
};

const char* status_name(const internal::ProofStatus status) {
    switch (status) {
        case internal::ProofStatus::Proven: return "proven";
        case internal::ProofStatus::Disproven: return "refuted";
        case internal::ProofStatus::Unknown: return "unknown";
    }
    return "?";
}

double percentile(std::vector<double> values, const double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(fraction * static_cast<double>(values.size() - 1))];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: cppsml_proof_strength <actor dir> <pairs> <out.json> [simulations] "
                     "[horizon] [root_budget] [entry_budget] [workers] [concurrent] [arena_root] "
                     "[baseline_simulations] [audit=full|h_res] [law=leaf|staged]\n";
        return 2;
    }
    const char* runtime = std::getenv("CPPSML_ORT_LIB");
    if (!runtime) throw std::runtime_error("CPPSML_ORT_LIB must name the ONNX Runtime library");
    const std::filesystem::path actor = argv[1];
    const std::uint64_t pairs = std::stoull(argv[2]);
    const std::string out_path = argv[3];
    const auto simulations = static_cast<std::uint32_t>(std::stoul(argument(argc, argv, 4, "128")));
    const auto horizon = static_cast<std::uint32_t>(std::stoul(argument(argc, argv, 5, "4")));
    const auto root_budget = static_cast<std::uint32_t>(std::stoul(argument(argc, argv, 6, "100000")));
    const auto entry_budget = static_cast<std::uint32_t>(std::stoul(argument(argc, argv, 7, "2000")));
    const auto workers = static_cast<std::uint16_t>(std::stoul(argument(argc, argv, 8, "4")));
    const auto concurrent = static_cast<std::uint16_t>(std::stoul(argument(argc, argv, 9, "8")));
    const std::uint64_t arena_root = std::stoull(argument(argc, argv, 10, "2026110500"));
    const auto baseline_simulations = static_cast<std::uint32_t>(
        std::stoul(argument(argc, argv, 11, std::to_string(simulations).c_str())));
    const std::string audit_terms = argument(argc, argv, 12, "full");
    if (audit_terms != "full" && audit_terms != "h_res") {
        throw std::invalid_argument("audit must be full or h_res");
    }
    // The actor's policy law, as its manifest's model configuration names it.
    const PolicyLaw law = policy_law_named(argument(argc, argv, 13, "leaf"));

    const Catalog catalog = Catalog::load(
        CPPSML_CATALOG);
    // One actor directory is one model; the memo never mixes identities across runs.
    const std::string identity = "proof-strength:" + actor.filename().string();
    const std::string graph = (actor / "model.onnx").string();

    const auto puct = [](const std::uint32_t budget) {
        PuctSearchConfig config{budget, 0.75, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
        config.cleanup = PuctCleanupAllocation{budget, 0};
        config.model_simulations = budget;
        return config;
    };
    const PuctSearchConfig baseline = puct(baseline_simulations);
    PuctSearchConfig proving = puct(simulations);
    proving.proof = SearchProofConfig{horizon, root_budget, entry_budget};

    const std::vector<EpisodeStart> starts =
        internal::initial_setup_starts(catalog, kMaxGamePlies, arena_root, 0, pairs);
    const ActorSource model{EatOnnxActorFiles{graph, law}, identity};
    const ArenaMatchup matchup{
        {{ModelSearchArenaPlayer{model, proving}}, {ModelSearchArenaPlayer{model, baseline}}},
        arena_root, starts};
    const auto arena_started = Clock::now();
    const std::vector<ArenaStartResult> results =
        run_arenas_from_starts(catalog, kMaxGamePlies, runtime, {matchup}, concurrent, workers)
            .front();
    const double arena_seconds = std::chrono::duration<double>(Clock::now() - arena_started).count();

    // Player A's score per pair: win 1, draw 1/2, loss 0, averaged over both orientations.
    std::vector<double> scores;
    std::uint64_t wins = 0, draws = 0, losses = 0, caps = 0;
    std::array<std::uint64_t, 2> simulated{};
    for (const ArenaStartResult& pair : results) {
        double score = 0.0;
        for (const ArenaGameResult& game : pair.games) {
            const ArenaResult result = game.results[0];
            score += result == ArenaResult::Win ? 1.0 : result == ArenaResult::Draw ? 0.5 : 0.0;
            wins += result == ArenaResult::Win;
            draws += result == ArenaResult::Draw;
            losses += result == ArenaResult::Loss;
            caps += game.terminal_reason == MatchTermination::MaxGamePlies;
            simulated[0] += game.work[0].simulations;
            simulated[1] += game.work[1].simulations;
        }
        scores.push_back(score / 2.0);
    }
    const double mean = std::accumulate(scores.begin(), scores.end(), 0.0) / static_cast<double>(scores.size());
    double variance = 0.0;
    for (const double score : scores) variance += (score - mean) * (score - mean);
    const double standard_error =
        scores.size() > 1 ? std::sqrt(variance / static_cast<double>(scores.size() - 1) / static_cast<double>(scores.size())) : 0.0;
    std::cout << "arena: pairs " << pairs << " A score " << mean << " se " << standard_error
              << " W/D/L " << wins << "/" << draws << "/" << losses << " caps " << caps << " wall "
              << arena_seconds << "s\n";

    // Audit every exposed decision of both players by replaying each game's keys.
    Auditor auditor(catalog, audit_terms == "h_res" ? kRelaxedTerms : internal::BoundTerms{});
    QueryReplay win_replay;
    QueryReplay loss_replay;
    std::vector<ReplayChange> replay_changes;
    std::array<Audit, 2> audits{};
    std::vector<Sample> samples;
    std::vector<Decision> endgame_views;
    std::vector<GameErrors> game_errors(2 * results.size());
    const auto audit_started = Clock::now();
    for (std::size_t index = 0; index < results.size(); ++index) {
        for (std::uint8_t orientation = 0; orientation < 2; ++orientation) {
            const ArenaGameResult& game = results[index].games[orientation];
            GameErrors& errors = game_errors[2 * index + orientation];
            Decision decision{starts[index].state, DecisionPhase::Main};
            const detail::EpisodeSeeds seeds(game.episode_seed);
            std::vector<TurnChoice> choices;
            for (const std::string& key : game.choices) {
                if (detail::play_forced(decision, choices, seeds, kMaxGamePlies, catalog)) break;
                const TurnChoice chosen = find_choice(choices, key);
                const std::uint8_t seat = decision.state.current_player;
                const std::size_t player = seat == orientation ? 0 : 1;
                Audit& audit = audits[player];
                ++audit.decisions;
                const Decision view = observe_actor(decision).decision();
                const auto& players = view.state.players;
                const bool endgame = std::any_of(players.begin(), players.end(), [](const PlayerState& p) {
                    return p.prestige >= kEndgamePrestige;
                });
                if (endgame) {
                    ++audit.endgame_decisions;
                    if (endgame_views.size() < kLatencyLimit && index % 2 == 0) endgame_views.push_back(view);
                    const auto replay = [&](QueryReplay& tally, const char* kind, const auto& run) {
                        ReplayChange change;
                        for (std::size_t setting = 0; setting < kReplaySettingCount; ++setting) {
                            const auto started = Clock::now();
                            const internal::ProofOutcome outcome = run(kReplaySettings[setting].terms);
                            tally.seconds[setting] += std::chrono::duration<double>(Clock::now() - started).count();
                            tally.nodes[setting] += outcome.nodes;
                            ++tally.statuses[setting][static_cast<std::size_t>(outcome.status)];
                            change.statuses[setting] = outcome.status;
                            change.nodes[setting] = outcome.nodes;
                            if (outcome.choice) change.certified = choice_key(*outcome.choice);
                        }
                        const internal::ProofStatus first = change.statuses.front();
                        const internal::ProofStatus last = change.statuses.back();
                        ++tally.transitions[static_cast<std::size_t>(first)][static_cast<std::size_t>(last)];
                        if (first == last || replay_changes.size() == kSampleLimit) return;
                        change.kind = kind;
                        change.pair = index;
                        change.orientation = orientation;
                        change.ply = view.state.game_ply;
                        change.seat = seat;
                        for (std::size_t s = 0; s < kPlayerCount; ++s) change.prestige[s] = players[s].prestige;
                        change.chosen = key;
                        replay_changes.push_back(std::move(change));
                    };
                    replay(win_replay, "win", [&](const internal::BoundTerms terms) {
                        return auditor.win(view, horizon, root_budget, terms);
                    });
                    replay(loss_replay, "loss", [&](const internal::BoundTerms terms) {
                        return auditor.loss(view, chosen, horizon, root_budget, terms);
                    });
                }
                const auto sample = [&](const std::string& category, const std::string& certified) {
                    Sample entry;
                    entry.player = player == 0 ? "A" : "B";
                    entry.category = category;
                    entry.pair = index;
                    entry.orientation = orientation;
                    entry.ply = view.state.game_ply;
                    entry.seat = seat;
                    for (std::size_t s = 0; s < kPlayerCount; ++s) entry.prestige[s] = players[s].prestige;
                    entry.phase = view.phase == DecisionPhase::Main ? "main" : "cleanup";
                    entry.chosen = key;
                    entry.certified = certified;
                    entry.view = view;
                    samples.push_back(std::move(entry));
                };
                if (const std::optional<TurnChoice> win = auditor.certified_win(view, audit)) {
                    ++audit.certified_wins;
                    const internal::ProofStatus kept = chosen == *win
                        ? internal::ProofStatus::Proven
                        : auditor.keeps_win(view, chosen);
                    if (kept == internal::ProofStatus::Proven) {
                        ++audit.kept_wins;
                    } else if (kept == internal::ProofStatus::Disproven) {
                        ++audit.missed_wins;
                        ++errors.missed[player];
                        sample("missed certified win", choice_key(*win));
                    } else {
                        ++audit.unresolved_wins;
                    }
                } else if (auditor.loses(view, chosen)) {
                    ++audit.losing_choices;
                    std::optional<std::string> alternative;
                    for (const TurnChoice& option : choices) {
                        if (option == chosen || auditor.loses(view, option)) continue;
                        alternative = choice_key(option);
                        break;
                    }
                    if (alternative) {
                        ++audit.losing_with_alternative;
                        ++errors.losing[player];
                        sample("proven-losing choice with an uncertified alternative", *alternative);
                    } else {
                        ++audit.losing_without_alternative;
                    }
                }
                if (detail::play_choice(decision, chosen, seeds, kMaxGamePlies, catalog)) break;
            }
        }
    }
    const double audit_seconds = std::chrono::duration<double>(Clock::now() - audit_started).count();

    // The proof-enabled search on each recorded B error, and both searches' latency on
    // the sampled endgame decisions.
    auto evaluator =
        std::make_shared<EatOnnxSearchEvaluator>(graph, runtime, identity, law, catalog);
    for (Sample& entry : samples) {
        if (entry.player != "B") continue;
        SearchSession session(proving, evaluator, kMaxGamePlies, catalog);
        const SearchResult result = session.run(observe_actor(entry.view), 7, 0);
        entry.proof_search = choice_key(result.selected_choice);
        if (entry.category == "missed certified win") {
            entry.proof_search_verdict =
                auditor.keeps_win(entry.view, result.selected_choice) == internal::ProofStatus::Proven
                ? "keeps the win"
                : "does not keep the win";
        } else {
            entry.proof_search_verdict = auditor.loses(entry.view, result.selected_choice)
                ? "proven losing"
                : "not proven losing";
        }
    }
    std::vector<double> latency_proving, latency_baseline;
    for (const Decision& view : endgame_views) {
        for (const bool proof : {false, true}) {
            SearchSession session(proof ? proving : baseline, evaluator, kMaxGamePlies, catalog);
            const auto started = Clock::now();
            session.run(observe_actor(view), 11, 0);
            (proof ? latency_proving : latency_baseline)
                .push_back(std::chrono::duration<double, std::milli>(Clock::now() - started).count());
        }
    }

    std::ofstream out(out_path);
    out << std::fixed;
    out << "{\"actor\":" << json_string(actor.string()) << ",\"pairs\":" << pairs
        << ",\"arena_root\":" << arena_root << ",\"simulations\":" << simulations
        << ",\"baseline_simulations\":" << baseline_simulations
        << ",\"proof\":{\"horizon_turns\":" << horizon << ",\"root_node_budget\":" << root_budget
        << ",\"entry_node_budget\":" << entry_budget << "},\"audit\":{\"horizon_turns\":"
        << kAuditHorizon << ",\"node_budget\":" << kAuditBudget << ",\"terms\":"
        << json_string(audit_terms) << "},\"score\":" << mean
        << ",\"standard_error\":" << standard_error << ",\"wins\":" << wins << ",\"draws\":" << draws
        << ",\"losses\":" << losses << ",\"capped_games\":" << caps << ",\"simulations_a\":"
        << simulated[0] << ",\"simulations_b\":" << simulated[1] << ",\"arena_seconds\":"
        << arena_seconds << ",\"audit_seconds\":" << audit_seconds << ",\"players\":{";
    for (std::size_t player = 0; player < 2; ++player) {
        const Audit& audit = audits[player];
        out << (player ? "," : "") << json_string(player == 0 ? "A" : "B") << ":{\"decisions\":"
            << audit.decisions << ",\"endgame_decisions\":" << audit.endgame_decisions
            << ",\"certified_wins\":" << audit.certified_wins << ",\"kept_wins\":" << audit.kept_wins
            << ",\"missed_wins\":" << audit.missed_wins << ",\"unresolved_wins\":"
            << audit.unresolved_wins << ",\"certificates_valid\":" << audit.certificates_valid
            << ",\"certificates_invalid\":" << audit.certificates_invalid
            << ",\"certificates_incomplete\":" << audit.certificates_incomplete
            << ",\"losing_choices\":" << audit.losing_choices
            << ",\"losing_with_alternative\":" << audit.losing_with_alternative
            << ",\"losing_without_alternative\":" << audit.losing_without_alternative << "}";
    }
    // Each replayed query kind: per setting its proven/refuted/unknown counts, nodes and
    // milliseconds, and the first-by-last setting status pairs (rows and columns proven,
    // refuted, unknown).
    const auto write_counts = [&](const std::array<std::uint64_t, 3>& counts) {
        out << "[" << counts[0] << "," << counts[1] << "," << counts[2] << "]";
    };
    const auto write_replay = [&](const QueryReplay& replay) {
        out << "{\"settings\":[";
        for (std::size_t setting = 0; setting < kReplaySettingCount; ++setting) {
            out << (setting ? "," : "") << "{\"name\":" << json_string(kReplaySettings[setting].name)
                << ",\"statuses\":";
            write_counts(replay.statuses[setting]);
            out << ",\"nodes\":" << replay.nodes[setting] << ",\"ms\":" << 1000.0 * replay.seconds[setting]
                << "}";
        }
        out << "],\"transitions\":[";
        for (std::size_t row = 0; row < 3; ++row) {
            if (row) out << ",";
            write_counts(replay.transitions[row]);
        }
        out << "]}";
    };
    out << "},\"query_replay\":{\"win\":";
    write_replay(win_replay);
    out << ",\"loss\":";
    write_replay(loss_replay);
    out << ",\"changes\":[";
    for (std::size_t index = 0; index < replay_changes.size(); ++index) {
        const ReplayChange& change = replay_changes[index];
        out << (index ? "," : "") << "{\"kind\":" << json_string(change.kind) << ",\"pair\":"
            << change.pair << ",\"orientation\":" << int{change.orientation} << ",\"ply\":"
            << change.ply << ",\"seat\":" << int{change.seat} << ",\"prestige\":["
            << change.prestige[0] << "," << change.prestige[1] << "],\"chosen\":"
            << json_string(change.chosen) << ",\"status\":{";
        for (std::size_t setting = 0; setting < kReplaySettingCount; ++setting) {
            out << (setting ? "," : "") << json_string(kReplaySettings[setting].name) << ":"
                << json_string(status_name(change.statuses[setting]));
        }
        out << "},\"nodes\":{";
        for (std::size_t setting = 0; setting < kReplaySettingCount; ++setting) {
            out << (setting ? "," : "") << json_string(kReplaySettings[setting].name) << ":"
                << change.nodes[setting];
        }
        out << "},\"certified\":" << json_string(change.certified) << "}";
    }
    out << "]},\"latency_ms\":{\"positions\":" << endgame_views.size() << ",\"baseline_mean\":"
        << (latency_baseline.empty() ? 0.0 : std::accumulate(latency_baseline.begin(), latency_baseline.end(), 0.0) / static_cast<double>(latency_baseline.size()))
        << ",\"baseline_p99\":" << percentile(latency_baseline, 0.99) << ",\"proving_mean\":"
        << (latency_proving.empty() ? 0.0 : std::accumulate(latency_proving.begin(), latency_proving.end(), 0.0) / static_cast<double>(latency_proving.size()))
        << ",\"proving_p99\":" << percentile(latency_proving, 0.99) << "},\"samples\":[";
    std::size_t written = 0;
    for (const Sample& entry : samples) {
        if (written == kSampleLimit) break;
        out << (written++ ? "," : "") << "{\"player\":" << json_string(entry.player)
            << ",\"category\":" << json_string(entry.category) << ",\"pair\":" << entry.pair
            << ",\"orientation\":" << int{entry.orientation} << ",\"ply\":" << entry.ply
            << ",\"seat\":" << int{entry.seat} << ",\"prestige\":[" << entry.prestige[0] << ","
            << entry.prestige[1] << "],\"phase\":" << json_string(entry.phase)
            << ",\"chosen\":" << json_string(entry.chosen) << ",\"certified\":"
            << json_string(entry.certified) << ",\"proof_search\":" << json_string(entry.proof_search)
            << ",\"proof_search_verdict\":" << json_string(entry.proof_search_verdict)
            << "}";
    }
    // Every game by pair and orientation (player A's seat): A's result, the exposed
    // decisions, a digest of their choices, and each player's audited errors there.
    out << "],\"games\":[";
    for (std::size_t index = 0; index < results.size(); ++index) {
        for (std::uint8_t orientation = 0; orientation < 2; ++orientation) {
            const ArenaGameResult& game = results[index].games[orientation];
            const GameErrors& errors = game_errors[2 * index + orientation];
            out << (index || orientation ? "," : "") << "{\"pair\":" << index
                << ",\"orientation\":" << int{orientation} << ",\"result\":"
                << json_string(game.results[0] == ArenaResult::Win    ? "win"
                               : game.results[0] == ArenaResult::Draw ? "draw"
                                                                      : "loss")
                << ",\"decisions\":" << game.choices.size()
                << ",\"digest\":" << json_string(choices_digest(game.choices))
                << ",\"missed_wins\":[" << errors.missed[0] << "," << errors.missed[1]
                << "],\"losing_with_alternative\":[" << errors.losing[0] << "," << errors.losing[1]
                << "]}";
        }
    }
    out << "]}\n";
    std::cout << "audit: A missed " << audits[0].missed_wins << "/" << audits[0].certified_wins
              << " losing+alt " << audits[0].losing_with_alternative << "; B missed "
              << audits[1].missed_wins << "/" << audits[1].certified_wins << " losing+alt "
              << audits[1].losing_with_alternative << "; audit " << audit_seconds << "s\n";
    return 0;
}
