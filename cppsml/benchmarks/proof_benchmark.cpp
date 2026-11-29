// Sure-win proof benchmark (docs/specs/sure-win-proof.md): endgame decisions from
// heuristic staged games, solved per horizon by each bound variant -- the full solver,
// ablations of its bound terms, and plain DFPN (bounds and estimates off) -- checked
// against the exhaustive reference where it fits its node limit, with every proven
// certificate checked over complete worlds.
//
//   cppsml_proof_benchmark [games=40] [node_budget=200000] [seed=2026110501] [jsonl path]
#include "splendor/seed.hpp"
#include "cppsml/dfpn/proof.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/game.hpp"
#include "dfpn/solver_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

using cppsml::internal::ProofStatus;

constexpr std::uint32_t kMaxGamePlies = 160;
constexpr std::uint16_t kEndgamePrestige = 10;
constexpr std::uint64_t kReferenceLimit = 400'000;
constexpr std::uint64_t kCheckLimit = 2'000'000;
constexpr std::uint32_t kHorizons[] = {1, 2, 3, 4, 5, 6};

struct Variant {
    const char* name;
    bool bounds;
    cppsml::internal::BoundTerms terms;
};
// The first is the solver as shipped; disagreements are counted against it. `h_res` alone
// is the purchase release without refinements, every unknown card counted as available.
// `no-plan`, `no-block`, `no-race` and `independent-final` each drop one refinement of the
// shipped solver; the `h_res` family is the envelope alone, without secured plans or blocking.
using cppsml::internal::BoundTerms;
constexpr BoundTerms kRelaxed{.hold_limit = false, .gem_supply = false, .draws = false,
                              .final_score = false, .race = false, .secure_plan = false,
                              .blocking = false};
constexpr Variant kVariants[] = {
    {"full", true, {}},
    {"no-plan", true, {.secure_plan = false}},
    {"no-block", true, {.blocking = false}},
    {"no-race", true, {.race = false}},
    {"independent-final", true, {.final_score = false}},
    {"h_res", true, kRelaxed},
    {"h_res+h_cap", true, {.gem_supply = false, .draws = false, .final_score = false, .race = false,
                           .secure_plan = false, .blocking = false}},
    {"h_res+h_n", true, {.hold_limit = false, .draws = false, .final_score = false, .race = false,
                         .secure_plan = false, .blocking = false}},
    {"h_res+h_cap+h_n", true, {.draws = false, .final_score = false, .race = false,
                               .secure_plan = false, .blocking = false}},
    {"h_res+draws", true, {.hold_limit = false, .gem_supply = false, .final_score = false, .race = false,
                           .secure_plan = false, .blocking = false}},
    {"plain", false, kRelaxed},
};

// A staged-game policy that plays like a greedy builder: purchases by prestige and
// nobles, occasional reservations (blind ones included), otherwise takes.
double weight(const splendor::TurnChoice& choice, const splendor::Catalog& catalog) {
    using splendor::PrimaryFamily;
    if (choice.phase == splendor::DecisionPhase::Cleanup) return choice.noble_slot ? 10.0 : 1.0;
    const splendor::Primary& primary = choice.primary;
    const double prestige =
        primary.target_card_id ? catalog.card(*primary.target_card_id).prestige : 0.0;
    switch (primary.family) {
        case PrimaryFamily::BuyVisible:
        case PrimaryFamily::BuyReserved:
            return 6.0 + 4.0 * prestige + (choice.eligible_nobles == 0 ? 0.0 : 6.0);
        case PrimaryFamily::ReserveVisible: return 0.3 + 0.3 * prestige;
        case PrimaryFamily::ReserveBlind: return 0.3;
        case PrimaryFamily::Take: return splendor::is_null_take(primary) ? 0.05 : 2.0;
        case PrimaryFamily::PassForced: return 1.0;
    }
    return 1.0;
}

struct Sample {
    splendor::Decision view;
    std::uint8_t observer{};
};

std::vector<Sample> endgame_samples(
    const splendor::Catalog& catalog, const std::uint64_t games, const std::uint64_t seed) {
    std::vector<Sample> samples;
    for (std::uint64_t game = 0; game < games; ++game) {
        const std::uint64_t game_seed = splendor::derive64(seed, "proof-bench-game", {{game}});
        splendor::Decision decision{
            splendor::initial_state(catalog, cppsml::kPlayerCount, kMaxGamePlies, game_seed), splendor::DecisionPhase::Main};
        for (std::uint64_t step = 0;; ++step) {
            const std::vector<splendor::TurnChoice> choices =
                splendor::decision_choices(decision, kMaxGamePlies, catalog);
            const auto& players = decision.state.players;
            const bool endgame = std::any_of(players.begin(), players.end(), [](const auto& player) {
                return player.prestige >= kEndgamePrestige;
            });
            if (choices.size() > 1 && endgame) {
                samples.push_back(Sample{
                    splendor::observe_actor(decision).decision(), decision.state.current_player});
            }
            std::vector<double> weights;
            for (const auto& choice : choices) weights.push_back(weight(choice, catalog));
            const std::size_t picked = cppsml::sample_categorical(
                weights, splendor::derive64(game_seed, "proof-bench-choice", {{step}}));
            splendor::TurnStep next;
            if (decision.phase == splendor::DecisionPhase::Cleanup) {
                next = splendor::apply_cleanup(decision, choices[picked], kMaxGamePlies, catalog);
            } else {
                splendor::MainOutcome outcome =
                    splendor::apply_main(decision, choices[picked], kMaxGamePlies, catalog);
                if (outcome.terminal) break;
                std::optional<std::uint16_t> card;
                if (outcome.draw) {
                    const std::vector<double> uniform(outcome.outcome_card_ids.size(), 1.0);
                    card = outcome.outcome_card_ids[cppsml::sample_categorical(
                        uniform, splendor::derive64(game_seed, "proof-bench-draw", {{step}}))];
                }
                next = splendor::resolve_main(std::move(outcome), card, kMaxGamePlies, catalog);
            }
            if (next.terminal) break;
            decision = std::move(next.decision);
        }
    }
    return samples;
}

struct Tally {
    std::uint64_t positions{};
    std::uint64_t proven{};
    std::uint64_t refuted{};
    std::uint64_t unknown{};
    std::uint64_t nodes{};
    double seconds{};
    std::uint64_t reference_disagreements{};
    std::uint64_t full_disagreements{};
    std::uint64_t certificates_valid{};
    std::uint64_t certificates_invalid{};
    std::uint64_t certificates_incomplete{};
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
    using namespace cppsml::internal;
    const std::uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 40;
    const std::uint64_t budget = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 200'000;
    const std::uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 2026110501;
    std::ofstream jsonl;
    if (argc > 4) jsonl.open(argv[4]);
    const splendor::Catalog catalog = splendor::Catalog::load(
        CPPSML_CATALOG);
    const std::vector<Sample> samples = endgame_samples(catalog, games, seed);
    std::cout << "samples " << samples.size() << " from " << games << " games, budget " << budget
              << "\n";

    // How often each purchase term raises the observer's release of a prestige card, and
    // how often it moves a release of at most three own turns -- the most any horizon here
    // offers -- past that.
    std::uint64_t releases = 0, cap_raised = 0, supply_raised = 0, raised = 0, crossed = 0;
    for (const Sample& sample : samples) {
        const splendor::PlayerState& player = sample.view.state.players[sample.observer];
        for (std::uint16_t id = 0; id < splendor::kCardCount; ++id) {
            const splendor::Card& card = catalog.card(id);
            if (card.prestige == 0) continue;
            const auto turns = [&](const bool cap, const bool supply) {
                return purchase_turns(
                    PurchaseResources(player, BoundTerms{cap, supply, false}, cppsml::kGemSupply), card);
            };
            const std::uint32_t relaxed = turns(false, false);
            const std::uint32_t tightened = turns(true, true);
            ++releases;
            cap_raised += turns(true, false) > relaxed;
            supply_raised += turns(false, true) > relaxed;
            raised += tightened > relaxed;
            crossed += relaxed <= 3 && tightened > 3;
        }
    }
    std::cout << "prestige-card releases above h_res: h_cap " << cap_raised << ", h_n "
              << supply_raised << ", either " << raised << " of " << releases
              << "; moved past three own turns " << crossed << "\n";

    ProofSolver solver(kMaxGamePlies, catalog);
    constexpr std::size_t kVariantCount = std::size(kVariants);
    std::vector<std::array<Tally, kVariantCount>> tallies(std::size(kHorizons));
    std::vector<std::uint64_t> reference_checked(std::size(kHorizons));
    using Clock = std::chrono::steady_clock;
    for (std::size_t index = 0; index < samples.size(); ++index) {
        const Sample& sample = samples[index];
        ProofGame game(sample.observer, ProverKnowledge::OwnView, kMaxGamePlies, catalog);
        const ProofNode root = decision_node(sample.view);
        for (std::size_t slot = 0; slot < std::size(kHorizons); ++slot) {
            const std::uint32_t horizon = kHorizons[slot];
            const std::optional<bool> exact =
                exhaustive_win(game, root, sample.view.state.game_ply, horizon, kReferenceLimit);
            reference_checked[slot] += exact.has_value();
            ProofStatus shipped = ProofStatus::Unknown;
            for (std::size_t variant = 0; variant < kVariantCount; ++variant) {
                Tally& tally = tallies[slot][variant];
                ++tally.positions;
                ProofQuery query;
                query.prover = sample.observer;
                query.start_ply = sample.view.state.game_ply;
                query.horizon_turns = horizon;
                query.node_budget = budget;
                query.bounds = kVariants[variant].bounds;
                query.estimates = kVariants[variant].bounds;
                query.terms = kVariants[variant].terms;
                const auto started = Clock::now();
                const ProofOutcome outcome = solver.solve(root, query);
                tally.seconds += std::chrono::duration<double>(Clock::now() - started).count();
                tally.nodes += outcome.nodes;
                if (outcome.status == ProofStatus::Proven) ++tally.proven;
                if (outcome.status == ProofStatus::Disproven) ++tally.refuted;
                if (outcome.status == ProofStatus::Unknown) ++tally.unknown;
                if (variant == 0) shipped = outcome.status;
                if (outcome.status != ProofStatus::Unknown && shipped != ProofStatus::Unknown
                    && outcome.status != shipped) {
                    ++tally.full_disagreements;
                    std::cout << "DISAGREEMENT " << kVariants[variant].name << " sample " << index
                              << " H" << horizon << "\n";
                }
                if (exact && outcome.status != ProofStatus::Unknown
                    && (outcome.status == ProofStatus::Proven) != *exact) {
                    ++tally.reference_disagreements;
                    std::cout << "DISAGREEMENT reference " << kVariants[variant].name << " sample "
                              << index << " H" << horizon << "\n";
                }
                std::string verdict = "none";
                if (outcome.status == ProofStatus::Proven) {
                    const CertificateCheck check = check_certificate(
                        solver.certificate(), sample.view, kMaxGamePlies, catalog, kCheckLimit);
                    switch (check.verdict) {
                        case CertificateVerdict::Valid:
                            ++tally.certificates_valid;
                            verdict = "valid";
                            break;
                        case CertificateVerdict::Invalid:
                            ++tally.certificates_invalid;
                            verdict = "invalid:" + check.failure;
                            std::cout << "INVALID certificate " << kVariants[variant].name
                                      << " sample " << index << " H" << horizon << ": "
                                      << check.failure << "\n";
                            break;
                        case CertificateVerdict::Incomplete:
                            ++tally.certificates_incomplete;
                            verdict = "incomplete";
                            break;
                    }
                }
                if (jsonl.is_open()) {
                    jsonl << "{\"sample\":" << index << ",\"horizon\":" << horizon
                          << ",\"variant\":\"" << kVariants[variant].name << "\",\"ply\":"
                          << sample.view.state.game_ply << ",\"phase\":\""
                          << (sample.view.phase == splendor::DecisionPhase::Main ? "main" : "cleanup")
                          << "\",\"status\":\"" << status_name(outcome.status)
                          << "\",\"nodes\":" << outcome.nodes << ",\"reference\":\""
                          << (exact ? (*exact ? "win" : "no-win") : "skipped")
                          << "\",\"certificate\":\"" << verdict << "\"}\n";
                }
            }
        }
    }
    std::cout << "| H | variant | proven | refuted | unknown | nodes/pos | ms/pos | reference "
                 "checked | reference mismatches | mismatches vs full | certificates "
                 "valid/invalid/incomplete |\n";
    std::cout << "|---|---|---|---|---|---|---|---|---|---|---|\n";
    std::cout << std::fixed << std::setprecision(2);
    for (std::size_t slot = 0; slot < std::size(kHorizons); ++slot) {
        for (std::size_t variant = 0; variant < kVariantCount; ++variant) {
            const Tally& tally = tallies[slot][variant];
            const double positions = static_cast<double>(std::max<std::uint64_t>(1, tally.positions));
            std::cout << "| " << kHorizons[slot] << " | " << kVariants[variant].name << " | "
                      << tally.proven << " | " << tally.refuted << " | " << tally.unknown << " | "
                      << static_cast<double>(tally.nodes) / positions << " | "
                      << 1000.0 * tally.seconds / positions << " | " << reference_checked[slot]
                      << " | " << tally.reference_disagreements << " | "
                      << tally.full_disagreements << " | " << tally.certificates_valid << "/"
                      << tally.certificates_invalid << "/" << tally.certificates_incomplete
                      << " |\n";
        }
    }
    return 0;
}
