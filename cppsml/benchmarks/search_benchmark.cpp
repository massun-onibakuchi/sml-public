#include "splendor/seed.hpp"
#include "cppsml/eat/features.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/search/worker.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <vector>

namespace {
std::atomic<std::uint64_t> g_allocations{0};
}

void* operator new(const std::size_t size) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

void mix(std::uint64_t& checksum, const std::uint64_t value) {
    checksum ^= value;
    checksum *= 1'099'511'628'211ULL;
}

void mix(std::uint64_t& checksum, const std::string& value) {
    for (const unsigned char byte : value) mix(checksum, byte);
}

class FeatureEvaluator final : public cppsml::SearchEvaluator {
public:
    explicit FeatureEvaluator(const splendor::Catalog& catalog) : catalog_(catalog) {}

    std::vector<cppsml::SearchEvaluation> evaluate(
        const std::span<const cppsml::SearchEvaluationInput> inputs) override {
        std::vector<cppsml::SearchEvaluation> result;
        result.reserve(inputs.size());
        for (const cppsml::SearchEvaluationInput& input : inputs) {
            cppsml::extract_produced_eat_features(
                input.view, input.choices, catalog_, features_);
            ++rows_;
            float state = 0.0F;
            for (std::size_t entity = 0; entity < cppsml::kEatEntityCount; ++entity) {
                if (!features_.entity_masks[entity]) continue;
                const auto& token = features_.entity_tokens[entity];
                state += token[(entity * 7) % token.size()]
                    + token[(entity * 13 + 5) % token.size()];
            }
            cppsml::SearchEvaluation evaluation;
            const std::size_t width = features_.candidate_action_tokens.size();
            evaluation.policy_logits.reserve(width);
            for (std::size_t index = 0; index < width; ++index) {
                float logit = 0.0F;
                const auto& token = features_.candidate_action_tokens[index];
                for (std::size_t column = 0; column < token.size(); ++column) {
                    logit += token[column] * static_cast<float>(column + 1) * 0.1F;
                }
                const auto& reference = features_.entity_reference_indices[index];
                logit += static_cast<float>((reference[0] + 2) % 5) * 0.07F;
                logit += static_cast<float>((reference[1] + 2) % 3) * 0.03F;
                evaluation.policy_logits.push_back(logit);
            }
            const float value = static_cast<float>(
                (static_cast<std::uint64_t>(std::abs(state) * 64.0F) % 41)) / 20.0F - 1.0F;
            evaluation.utility = cppsml::zero_sum_utility(input.view.actor(), value * 0.9F);
            result.push_back(std::move(evaluation));
        }
        return result;
    }

    std::string identity() const override { return "search-self-play-benchmark-v1"; }
    std::uint64_t rows() const { return rows_; }

private:
    const splendor::Catalog& catalog_;
    cppsml::EatFeatureRow features_;
    std::uint64_t rows_{};
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6 || argc > 8) {
        std::cerr << "usage: cppsml_search_benchmark <catalog.json> <episodes> <simulations> "
                     "<model_simulations> <self-play|arena|gumbel> [search|uniform] [seed]\n";
        return 2;
    }
    const splendor::Catalog catalog = splendor::Catalog::load(argv[1]);
    const std::uint64_t episodes = std::stoull(argv[2]);
    const auto simulations = static_cast<std::uint32_t>(std::stoul(argv[3]));
    const auto model_simulations = static_cast<std::uint32_t>(std::stoul(argv[4]));
    if (episodes == 0 || simulations == 0) {
        std::cerr << "episodes and simulations must be positive\n";
        return 2;
    }
    const std::string mode = argv[5];
    const std::string trajectory = argc > 6 ? argv[6] : "search";
    if (trajectory != "search" && trajectory != "uniform") {
        std::cerr << "unknown trajectory " << trajectory << '\n';
        return 2;
    }
    const std::uint64_t seed_root = argc > 7 ? std::stoull(argv[7]) : 20261024;
    constexpr std::uint32_t max_game_plies = 160;
    cppsml::SearchConfig config;
    auto use = cppsml::SearchUse::FullResult;
    if (mode == "self-play" || mode == "arena") {
        const bool arena = mode == "arena";
        config = cppsml::PuctSearchConfig{
            simulations,
            0.75,
            0.0,
            arena ? std::nullopt : std::optional(cppsml::PuctRootNoise{0.3, 0.25}),
            arena ? cppsml::PuctMoveSelection{0.0, std::nullopt}
                  : cppsml::PuctMoveSelection{0.0, cppsml::PuctOpeningMoveSelection{16, 1.0}},
            !arena,
            cppsml::PuctCleanupAllocation{simulations, 0},
            model_simulations,
        };
        if (arena) use = cppsml::SearchUse::SelectedAction;
    } else if (mode == "gumbel") {
        config = cppsml::GumbelSearchConfig{simulations, 16, 1.0, false, model_simulations};
    } else {
        std::cerr << "unknown mode " << mode << '\n';
        return 2;
    }
    FeatureEvaluator evaluator(catalog);

    std::uint64_t checksum = 1'469'598'103'934'665'603ULL;
    std::uint64_t searched = 0;
    std::uint64_t simulated = 0;
    std::uint64_t modelled = 0;
    std::uint64_t blind_reserves = 0;
    std::uint64_t concealed_roots = 0;
    const std::uint64_t allocations_before = g_allocations.load();
    const auto started = std::chrono::steady_clock::now();
    for (std::uint64_t episode = 0; episode < episodes; ++episode) {
        cppsml::SearchWorker worker(config, max_game_plies, catalog, use);
        const std::uint64_t seed = splendor::derive64(seed_root, "host-bench", {{episode}});
        splendor::Decision decision{
            splendor::initial_state(catalog, cppsml::kPlayerCount, max_game_plies, seed), splendor::DecisionPhase::Main};
        std::uint32_t ordinal = 0;
        while (true) {
            const std::vector<splendor::TurnChoice> choices =
                splendor::decision_choices(decision, max_game_plies, catalog);
            splendor::TurnChoice selected;
            const std::uint64_t decision_seed = splendor::derive64(seed, "decision", {{ordinal}});
            if (choices.size() == 1) {
                selected = choices.front();
            } else {
                const splendor::PlayerView view = splendor::observe_actor(decision);
                for (const auto& reserve : view.state().players[view.actor()].reserves) {
                    if (reserve && reserve->concealed) {
                        ++concealed_roots;
                        break;
                    }
                }
                worker.begin(view, decision_seed, decision.state.game_ply);
                while (!worker.pending().empty()) {
                    std::vector<cppsml::SearchEvaluation> evaluations =
                        evaluator.evaluate(worker.pending());
                    worker.supply(evaluations);
                }
                selected = worker.selected_choice();
                mix(checksum, splendor::choice_key(selected));
                // Seeded moves keep roots identical across modes and builds.
                if (trajectory == "uniform") {
                    const std::uint64_t pick = splendor::derive64(seed, "bench-move", {{ordinal}});
                    selected = choices[static_cast<std::size_t>(
                        splendor::u01(pick) * static_cast<double>(choices.size()))];
                }
                ++searched;
                simulated += worker.completed_simulations();
                if (use == cppsml::SearchUse::FullResult) {
                    const cppsml::SearchResult& result = worker.take_result();
                    modelled += result.model_simulations;
                    for (const std::uint64_t visits : result.visit_counts) mix(checksum, visits);
                    mix(checksum, std::bit_cast<std::uint32_t>(result.root_value));
                    for (const double target : result.policy_target) {
                        mix(checksum, std::bit_cast<std::uint64_t>(target));
                    }
                } else {
                    mix(checksum, worker.completed_simulations());
                }
            }
            mix(checksum, splendor::choice_key(selected));
            if (selected.is_main() && selected.family() == splendor::PrimaryFamily::ReserveBlind) ++blind_reserves;
            ++ordinal;
            splendor::TurnStep step;
            if (decision.phase == splendor::DecisionPhase::Main) {
                splendor::MainOutcome outcome =
                    splendor::apply_main(decision, selected, max_game_plies, catalog);
                std::optional<std::uint16_t> card;
                if (outcome.awaiting_draw()) {
                    const std::uint64_t draw = splendor::derive64(seed, "draw", {{ordinal}});
                    card = outcome.outcome_card_ids[static_cast<std::size_t>(
                        splendor::u01(draw) * static_cast<double>(outcome.outcome_card_ids.size()))];
                }
                step = splendor::resolve_main(std::move(outcome), card, max_game_plies, catalog);
            } else {
                step = splendor::apply_cleanup(decision, selected, max_game_plies, catalog);
            }
            decision = std::move(step.decision);
            if (step.terminal) {
                mix(checksum, decision.state.game_ply);
                break;
            }
        }
    }
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    const std::uint64_t allocations = g_allocations.load() - allocations_before;
    std::cout << "mode=" << mode << " trajectory=" << trajectory << " episodes=" << episodes
              << " searched=" << searched
              << " concealed_roots=" << concealed_roots << " simulations=" << simulated
              << " model_simulations=";
    if (use == cppsml::SearchUse::FullResult) std::cout << modelled;
    else std::cout << "unavailable";
    std::cout << " rows=" << evaluator.rows()
              << " blind_reserves=" << blind_reserves << " ms=" << elapsed
              << " us_per_root_sim=" << 1000.0 * elapsed / static_cast<double>(simulated)
              << " allocs_per_root_sim="
              << static_cast<double>(allocations) / static_cast<double>(simulated)
              << " checksum=" << checksum << '\n';
}
