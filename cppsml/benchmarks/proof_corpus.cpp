// Sure-win proof corpus benchmark (docs/specs/sure-win-proof.md): the solver's operating
// queries on endgame decisions replayed from recorded games, per horizon and solver variant.
//
// Each sampled decision (some seat at 10 prestige or more, several choices) yields the
// actor's own-win query from its view, as a search root asks it, and -- for a recorded game
// -- the loss query of the recorded choice: whether the other seat forces its win after it
// from public knowledge, as the search verifies its selection. Statuses are compared with the
// first variant and optionally with the exhaustive reference; proven own-win certificates are
// optionally checked over every compatible complete world.
//
//   cppsml_proof_corpus <games file | heuristic:GAMES> <stride> <node budget> <horizons>
//                       <variants> [jsonl path] [reference limit] [certificate limit]
//
// A games file holds one game per line: `label game setup_seed episode_seed count key...`,
// the keys of its exposed decisions in order; `TurnEpisode` replays them exactly. Horizons and
// variants are comma-separated; `variants` names entries of `kVariants`.
#include "splendor/episode.hpp"
#include "splendor/seed.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/public_state.hpp"
#include "dfpn/solver_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace cppsml;
using namespace cppsml::internal;

constexpr std::uint32_t kMaxGamePlies = 160;
constexpr std::uint16_t kEndgamePrestige = 10;

struct Variant {
    const char* name;
    bool bounds;
    bool deepening;
    BoundTerms terms;
    bool classes{true};
};
// The first is the solver as shipped; mismatches are counted against it.
constexpr Variant kVariants[] = {
    {"full", true, true, {}},
    {"noblock", true, true, {.blocking = false}},
    {"nodeepen", true, false, {}},
    {"noplan", true, true, {.secure_plan = false}},
    {"noclasses", true, true, {}, false},
    {"plain", false, false,
     {.hold_limit = false, .gem_supply = false, .draws = false, .final_score = false, .race = false,
      .secure_plan = false, .blocking = false}},
};

const Variant& variant_named(const std::string& name) {
    for (const Variant& variant : kVariants) {
        if (name == variant.name) return variant;
    }
    throw std::invalid_argument("unknown variant " + name);
}

struct Sample {
    Decision view;
    std::uint8_t observer{};
    std::optional<TurnChoice> recorded;
    std::string origin;
};

std::vector<std::string> split(const std::string& text, const char separator) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    for (std::string part; std::getline(stream, part, separator);) {
        if (!part.empty()) parts.push_back(part);
    }
    return parts;
}

bool endgame(const State& state) {
    return std::any_of(state.players.begin(), state.players.begin() + state.player_count,
                       [](const PlayerState& player) { return player.prestige >= kEndgamePrestige; });
}

std::vector<Sample> replay_samples(const std::string& path, const Catalog& catalog, const std::size_t stride) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read " + path);
    std::vector<Sample> samples;
    std::size_t seen = 0;
    for (std::string line; std::getline(input, line);) {
        std::istringstream fields(line);
        std::string label;
        std::uint64_t game = 0, setup = 0, episode_seed = 0;
        std::size_t count = 0;
        fields >> label >> game >> setup >> episode_seed >> count;
        TurnEpisode episode(catalog, kPlayerCount, kMaxGamePlies, setup, episode_seed);
        for (std::size_t step = 0; step < count; ++step) {
            std::string key;
            fields >> key;
            if (episode.is_terminal()) throw std::runtime_error("a recorded game outlasts its end");
            const Decision& world = episode.world();
            if (endgame(world.state) && episode.legal_choices().size() > 1 && seen++ % stride == 0) {
                const auto found = std::find_if(
                    episode.legal_choices().begin(), episode.legal_choices().end(),
                    [&](const TurnChoice& choice) { return choice_key(choice) == key; });
                if (found == episode.legal_choices().end()) throw std::runtime_error("unknown key " + key);
                samples.push_back(Sample{observe_actor(world).decision(), world.state.current_player,
                                         *found, label + ":" + std::to_string(game) + ":" + std::to_string(step)});
            }
            episode.select(key);
        }
    }
    return samples;
}

// The proof benchmark's greedy builder games, for a corpus without recorded games.
std::vector<Sample> heuristic_samples(const Catalog& catalog, const std::uint64_t games, const std::size_t stride) {
    std::vector<Sample> samples;
    std::size_t seen = 0;
    for (std::uint64_t game = 0; game < games; ++game) {
        const std::uint64_t game_seed = derive64(2026110501, "proof-bench-game", {{game}});
        Decision decision{initial_state(catalog, kPlayerCount, kMaxGamePlies, game_seed), DecisionPhase::Main};
        for (std::uint64_t step = 0;; ++step) {
            const std::vector<TurnChoice> choices = decision_choices(decision, kMaxGamePlies, catalog);
            std::vector<double> weights;
            for (const TurnChoice& choice : choices) {
                double weight = 1.0;
                if (choice.phase == DecisionPhase::Cleanup) {
                    weight = choice.noble_slot ? 10.0 : 1.0;
                } else {
                    const Primary& primary = choice.primary;
                    const double prestige =
                        primary.target_card_id ? catalog.card(*primary.target_card_id).prestige : 0.0;
                    switch (primary.family) {
                        case PrimaryFamily::BuyVisible:
                        case PrimaryFamily::BuyReserved:
                            weight = 6.0 + 4.0 * prestige + (choice.eligible_nobles == 0 ? 0.0 : 6.0);
                            break;
                        case PrimaryFamily::ReserveVisible: weight = 0.3 + 0.3 * prestige; break;
                        case PrimaryFamily::ReserveBlind: weight = 0.3; break;
                        case PrimaryFamily::Take: weight = is_null_take(primary) ? 0.05 : 2.0; break;
                        case PrimaryFamily::PassForced: weight = 1.0; break;
                    }
                }
                weights.push_back(weight);
            }
            const std::size_t picked =
                sample_categorical(weights, derive64(game_seed, "proof-bench-choice", {{step}}));
            if (choices.size() > 1 && endgame(decision.state) && seen++ % stride == 0) {
                samples.push_back(Sample{observe_actor(decision).decision(), decision.state.current_player,
                                         choices[picked], "heuristic:" + std::to_string(game) + ":" + std::to_string(step)});
            }
            TurnStep next;
            if (decision.phase == DecisionPhase::Cleanup) {
                next = apply_cleanup(decision, choices[picked], kMaxGamePlies, catalog);
            } else {
                MainOutcome outcome = apply_main(decision, choices[picked], kMaxGamePlies, catalog);
                if (outcome.terminal) break;
                std::optional<std::uint16_t> card;
                if (outcome.draw) {
                    const std::vector<double> uniform(outcome.outcome_card_ids.size(), 1.0);
                    card = outcome.outcome_card_ids[sample_categorical(
                        uniform, derive64(game_seed, "proof-bench-draw", {{step}}))];
                }
                next = resolve_main(std::move(outcome), card, kMaxGamePlies, catalog);
            }
            if (next.terminal) break;
            decision = std::move(next.decision);
        }
    }
    return samples;
}

struct Tally {
    std::uint64_t queries{}, proven{}, refuted{}, unknown{}, nodes{};
    double seconds{};
    std::uint64_t mismatches{}, reference_checked{}, reference_mismatches{};
    std::uint64_t certificates_valid{}, certificates_invalid{}, certificates_incomplete{};
};

const char* status_name(const ProofStatus status) {
    switch (status) {
        case ProofStatus::Proven: return "proven";
        case ProofStatus::Disproven: return "refuted";
        case ProofStatus::Unknown: return "unknown";
    }
    return "?";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: cppsml_proof_corpus <games|heuristic:N> <stride> <budget> <horizons> "
                     "<variants> [jsonl] [reference limit] [certificate limit]\n";
        return 2;
    }
    const std::string source = argv[1];
    const std::size_t stride = std::strtoull(argv[2], nullptr, 10);
    const std::uint64_t budget = std::strtoull(argv[3], nullptr, 10);
    std::vector<std::uint32_t> horizons;
    for (const std::string& text : split(argv[4], ',')) horizons.push_back(std::stoul(text));
    std::vector<const Variant*> variants;
    for (const std::string& name : split(argv[5], ',')) variants.push_back(&variant_named(name));
    std::ofstream jsonl;
    if (argc > 6 && std::string(argv[6]) != "-") jsonl.open(argv[6]);
    const std::uint64_t reference_limit = argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 0;
    const std::uint64_t certificate_limit = argc > 8 ? std::strtoull(argv[8], nullptr, 10) : 0;
    // Optional: only the samples whose origin a file lists, one per line.
    std::vector<std::string> only;
    if (argc > 9) {
        std::ifstream list(argv[9]);
        for (std::string line; std::getline(list, line);) {
            if (!line.empty()) only.push_back(line);
        }
        std::sort(only.begin(), only.end());
    }

    const Catalog catalog = Catalog::load(CPPSML_CATALOG);
    const std::vector<Sample> all_samples = source.rfind("heuristic:", 0) == 0
        ? heuristic_samples(catalog, std::stoull(source.substr(10)), stride)
        : replay_samples(source, catalog, stride);
    std::vector<Sample> kept;
    for (const Sample& sample : all_samples) {
        if (only.empty() || std::binary_search(only.begin(), only.end(), sample.origin)) kept.push_back(sample);
    }
    const std::vector<Sample>& samples = kept;
    std::cout << "samples " << samples.size() << " budget " << budget << "\n";
    ProofSolver solver(kMaxGamePlies, catalog);
    // (query kind, horizon, variant) -> tally; kind 0 own win, 1 recorded choice's loss.
    std::map<std::tuple<int, std::uint32_t, std::size_t>, Tally> tallies;
    using Clock = std::chrono::steady_clock;
    for (std::size_t index = 0; index < samples.size(); ++index) {
        const Sample& sample = samples[index];
        // Own win from the actor's view.
        const ProofNode own = decision_node(sample.view);
        // The recorded choice's loss query, from public knowledge.
        std::optional<ProofNode> after;
        std::uint8_t other = static_cast<std::uint8_t>(1 - sample.observer);
        if (sample.recorded) {
            Decision shared = sample.view;
            conceal_all(shared.state);
            const ProofNode root = decision_node(std::move(shared));
            const ProofGame game(other, ProverKnowledge::Public, kMaxGamePlies, catalog);
            ProofNode node;
            game.after_choice(root, *sample.recorded, node);
            if (node.kind != ProofNodeKind::Terminal) after = node;
        }
        for (const std::uint32_t horizon : horizons) {
            for (int kind = 0; kind < 2; ++kind) {
                if (kind == 1 && !after) continue;
                const ProofNode& root = kind == 0 ? own : *after;
                std::optional<bool> exact;
                if (reference_limit > 0) {
                    ProofGame game(kind == 0 ? sample.observer : other,
                                   kind == 0 ? ProverKnowledge::OwnView : ProverKnowledge::Public,
                                   kMaxGamePlies, catalog);
                    exact = exhaustive_win(game, root, sample.view.state.game_ply, horizon, reference_limit);
                }
                ProofStatus first = ProofStatus::Unknown;
                for (std::size_t slot = 0; slot < variants.size(); ++slot) {
                    const Variant& variant = *variants[slot];
                    Tally& tally = tallies[{kind, horizon, slot}];
                    ProofQuery query;
                    query.prover = kind == 0 ? sample.observer : other;
                    query.knowledge = kind == 0 ? ProverKnowledge::OwnView : ProverKnowledge::Public;
                    query.start_ply = sample.view.state.game_ply;
                    query.horizon_turns = horizon;
                    query.node_budget = budget;
                    query.bounds = variant.bounds;
                    query.estimates = variant.bounds;
                    query.deepening = variant.deepening;
                    query.classes = variant.classes;
                    query.terms = variant.terms;
                    const auto started = Clock::now();
                    const ProofOutcome outcome = solver.solve(root, query);
                    tally.seconds += std::chrono::duration<double>(Clock::now() - started).count();
                    ++tally.queries;
                    tally.nodes += outcome.nodes;
                    switch (outcome.status) {
                        case ProofStatus::Proven: ++tally.proven; break;
                        case ProofStatus::Disproven: ++tally.refuted; break;
                        case ProofStatus::Unknown: ++tally.unknown; break;
                    }
                    if (slot == 0) first = outcome.status;
                    if (outcome.status != ProofStatus::Unknown && first != ProofStatus::Unknown
                        && outcome.status != first) {
                        ++tally.mismatches;
                        std::cout << "MISMATCH " << variant.name << " " << sample.origin << " kind " << kind
                                  << " H" << horizon << "\n";
                    }
                    if (exact) {
                        ++tally.reference_checked;
                        if (outcome.status != ProofStatus::Unknown
                            && (outcome.status == ProofStatus::Proven) != *exact) {
                            ++tally.reference_mismatches;
                            std::cout << "REFERENCE MISMATCH " << variant.name << " " << sample.origin
                                      << " kind " << kind << " H" << horizon << "\n";
                        }
                    }
                    std::string verdict = "none";
                    if (certificate_limit > 0 && kind == 0 && outcome.status == ProofStatus::Proven) {
                        const CertificateCheck check = check_certificate(
                            solver.certificate(), sample.view, kMaxGamePlies, catalog, certificate_limit);
                        switch (check.verdict) {
                            case CertificateVerdict::Valid: ++tally.certificates_valid; verdict = "valid"; break;
                            case CertificateVerdict::Invalid:
                                ++tally.certificates_invalid;
                                verdict = "invalid";
                                std::cout << "INVALID " << variant.name << " " << sample.origin << " H"
                                          << horizon << ": " << check.failure << "\n";
                                break;
                            case CertificateVerdict::Incomplete:
                                ++tally.certificates_incomplete;
                                verdict = "incomplete";
                                break;
                        }
                    }
                    if (jsonl.is_open()) {
                        jsonl << "{\"sample\":" << index << ",\"origin\":\"" << sample.origin
                              << "\",\"query\":\"" << (kind == 0 ? "win" : "loss") << "\",\"horizon\":"
                              << horizon << ",\"variant\":\"" << variant.name << "\",\"status\":\""
                              << status_name(outcome.status) << "\",\"nodes\":" << outcome.nodes
                              << ",\"reference\":\"" << (exact ? (*exact ? "win" : "no-win") : "skipped")
                              << "\",\"certificate\":\"" << verdict << "\"}\n";
                    }
                }
            }
        }
    }
    std::cout << "| query | H | variant | queries | proven | refuted | unknown | nodes/q | ms/q | "
                 "mismatch | reference checked/mismatch | certificates valid/invalid/incomplete |\n";
    std::cout << "|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    std::cout << std::fixed << std::setprecision(2);
    for (const auto& [key, tally] : tallies) {
        const auto& [kind, horizon, slot] = key;
        const double q = static_cast<double>(std::max<std::uint64_t>(1, tally.queries));
        std::cout << "| " << (kind == 0 ? "win" : "loss") << " | " << horizon << " | " << variants[slot]->name
                  << " | " << tally.queries << " | " << tally.proven << " | " << tally.refuted << " | "
                  << tally.unknown << " | " << tally.nodes / q << " | " << 1000.0 * tally.seconds / q << " | "
                  << tally.mismatches << " | " << tally.reference_checked << "/" << tally.reference_mismatches
                  << " | " << tally.certificates_valid << "/" << tally.certificates_invalid << "/"
                  << tally.certificates_incomplete << " |\n";
    }
    return 0;
}
