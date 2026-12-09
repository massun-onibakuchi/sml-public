#include "cppsml/search/search.hpp"
#include "cppsml/common/contracts.hpp"
#include "cppsml/search/turn_timer.hpp"
#include "cppsml/play/turn.hpp"
#include "cppsml/inference/onnx.hpp"
#include "cppsml/eat/features.hpp"
#include "endgame_fixtures.hpp"
#include "splendor/detail/episode.hpp"
#include "splendor/seed.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/task_pool.hpp"
#include "search/draw_internal.hpp"
#include "cppsml/search/worker.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using cppsml::fixtures::closer_can_score;
using cppsml::fixtures::closer_can_score_twice;
using cppsml::fixtures::closer_threatens_win;
using cppsml::fixtures::starter_can_close;

// Prefers one MAIN family; CLEANUP rows keep the other logit.
class FakeEvaluator final : public cppsml::SearchEvaluator {
public:
    FakeEvaluator(
        const splendor::PrimaryFamily preferred,
        const float value,
        const bool aligned = true,
        const float other_logit = -10.0F)
        : preferred_(preferred), value_(value), aligned_(aligned), other_logit_(other_logit) {}

    std::vector<cppsml::SearchEvaluation> evaluate(
        const std::span<const cppsml::SearchEvaluationInput> inputs) override {
        std::vector<cppsml::SearchEvaluation> result;
        for (const cppsml::SearchEvaluationInput& input : inputs) {
            seen.push_back(input.view.decision());
            cppsml::SearchEvaluation evaluation;
            evaluation.utility =
                cppsml::zero_sum_utility(input.view.state().current_player, value_);
            for (const splendor::TurnChoice& choice : input.choices) {
                const bool preferred = choice.is_main() && choice.family() == preferred_;
                evaluation.policy_logits.push_back(preferred ? 10.0F : other_logit_);
            }
            if (!aligned_) evaluation.policy_logits.pop_back();
            result.push_back(std::move(evaluation));
        }
        return result;
    }

    std::string identity() const override { return "fake-evaluator-v1"; }

    std::vector<splendor::Decision> seen;

private:
    splendor::PrimaryFamily preferred_;
    float value_;
    bool aligned_;
    float other_logit_;
};

class PeakedEvaluator final : public cppsml::SearchEvaluator {
public:
    explicit PeakedEvaluator(std::optional<splendor::PrimaryFamily> family = {}) : family_(family) {}
    std::vector<cppsml::SearchEvaluation> evaluate(
        const std::span<const cppsml::SearchEvaluationInput> inputs) override {
        std::vector<cppsml::SearchEvaluation> result;
        result.reserve(inputs.size());
        for (const cppsml::SearchEvaluationInput& input : inputs) {
            cppsml::SearchEvaluation evaluation;
            evaluation.utility =
                cppsml::zero_sum_utility(input.view.state().current_player, 0.1F);
            auto preferred = family_ ? std::find_if(input.choices.begin(), input.choices.end(),
                [&](const auto& c) {
                    return c.is_main() && c.family() == *family_;
                }) : input.choices.begin();
            if (preferred == input.choices.end()) preferred = input.choices.begin();
            evaluation.policy_logits.assign(input.choices.size(), -120.0F);
            if (!input.choices.empty()) evaluation.policy_logits[preferred - input.choices.begin()] = 0.0F;
            result.push_back(std::move(evaluation));
        }
        return result;
    }

    std::string identity() const override { return "peaked-evaluator-v1"; }

private:
    std::optional<splendor::PrimaryFamily> family_;
};

// Native features on every decision, as the ONNX evaluator receives them.
class FeatureEvaluator final : public cppsml::SearchEvaluator {
public:
    FeatureEvaluator(const std::uint32_t max_game_plies, splendor::Catalog catalog)
        : max_game_plies_(max_game_plies), catalog_(std::move(catalog)) {}

    std::vector<cppsml::SearchEvaluation> evaluate(
        const std::span<const cppsml::SearchEvaluationInput> inputs) override {
        std::vector<cppsml::SearchEvaluation> result;
        result.reserve(inputs.size());
        for (const cppsml::SearchEvaluationInput& input : inputs) {
            cppsml::extract_eat_features(
                input.view, input.choices, max_game_plies_, catalog_, features_);
            cleanups += input.view.phase() == splendor::DecisionPhase::Cleanup;
            cppsml::SearchEvaluation evaluation;
            const std::size_t width = features_.candidate_action_tokens.size();
            evaluation.policy_logits.reserve(width);
            for (std::size_t index = 0; index < width; ++index) {
                evaluation.policy_logits.push_back(
                    static_cast<float>(index % 7) * 0.05F);
            }
            evaluation.utility = cppsml::zero_sum_utility(
                input.view.state().current_player,
                static_cast<float>(input.view.state().game_ply % 5) * 0.05F - 0.1F);
            result.push_back(std::move(evaluation));
        }
        return result;
    }

    std::string identity() const override { return "feature-evaluator-v1"; }

    std::size_t cleanups{};

private:
    std::uint32_t max_game_plies_;
    splendor::Catalog catalog_;
    cppsml::EatFeatureRow features_;
};

// Pure: logit from key, utility from prestige and token lead.
class SplitEvaluator final : public cppsml::SearchEvaluator {
public:
    explicit SplitEvaluator(const bool defers) : defers_(defers) {}
    bool state_only_value() const noexcept override { return defers_; }
    std::vector<cppsml::SearchEvaluation> evaluate(
        const std::span<const cppsml::SearchEvaluationInput> inputs) override {
        using namespace cppsml;
        std::vector<SearchEvaluation> out;
        for (const SearchEvaluationInput& input : inputs) {
            const State& state = input.view.state();
            SearchEvaluation evaluation;
            if (input.need != EvaluationNeed::Policy) {
                ++utility_rows;
                const std::uint8_t actor = state.current_player;
                const auto tokens = [&](const std::uint8_t seat) {
                    const auto& held = state.players[seat].tokens;
                    return std::accumulate(held.begin(), held.end(), 0.0F);
                };
                const float lead = static_cast<float>(state.players[actor].prestige)
                    - static_cast<float>(state.players[1 - actor].prestige)
                    + 0.1F * (tokens(actor) - tokens(static_cast<std::uint8_t>(1 - actor)));
                evaluation.utility = zero_sum_utility(actor, std::tanh(0.2F * lead));
            }
            if (input.need != EvaluationNeed::Utility || !defers_) {
                ++policy_rows;
                for (const TurnChoice& choice : input.choices) {
                    const auto score = splendor::derive64(0, splendor::choice_key(choice));
                    evaluation.policy_logits.push_back(static_cast<float>(score % 997) / 200.0F);
                }
            }
            out.push_back(std::move(evaluation));
        }
        return out;
    }
    std::string identity() const override { return "split-evaluator-v1"; }
    std::uint64_t utility_rows{};
    std::uint64_t policy_rows{};

private:
    bool defers_;
};

void expect_same_search(const cppsml::SearchResult& actual, const cppsml::SearchResult& expected) {
    EXPECT_EQ(actual.candidate_keys, expected.candidate_keys);
    EXPECT_EQ(actual.visit_counts, expected.visit_counts);
    EXPECT_EQ(actual.noise_visit_counts, expected.noise_visit_counts);
    EXPECT_EQ(actual.mean_action_values, expected.mean_action_values);
    EXPECT_EQ(actual.policy_target, expected.policy_target);
    EXPECT_EQ(actual.root_priors, expected.root_priors);
    EXPECT_EQ(actual.root_evaluator_value, expected.root_evaluator_value);
    EXPECT_EQ(actual.root_value, expected.root_value);
    EXPECT_EQ(actual.selected_choice, expected.selected_choice);
    EXPECT_EQ(actual.completed_simulations, expected.completed_simulations);
    EXPECT_EQ(actual.model_simulations, expected.model_simulations);
    EXPECT_EQ(actual.reused_tree, expected.reused_tree);
}

splendor::Catalog load_catalog() {
    return splendor::Catalog::load(
        CPPSML_CATALOG);
}

splendor::Decision main_of(const splendor::State& state) {
    return splendor::Decision{state, splendor::DecisionPhase::Main};
}

std::size_t selected_index(const cppsml::SearchResult& result) {
    const auto found = std::find(
        result.candidate_keys.begin(), result.candidate_keys.end(),
        splendor::choice_key(result.selected_choice));
    if (found == result.candidate_keys.end()) throw std::logic_error("selection is not a key");
    return static_cast<std::size_t>(found - result.candidate_keys.begin());
}

// Through refill and forced cleanup; terminal facts if the game ended.
std::optional<splendor::TerminalFacts> play(
    splendor::Decision& decision,
    const splendor::TurnChoice& choice,
    const std::uint64_t seed,
    const std::uint32_t max_game_plies,
    const splendor::Catalog& catalog) {
    return splendor::detail::play_choice(
        decision, choice, splendor::detail::EpisodeSeeds(seed), max_game_plies, catalog);
}

// Exact actor value through the public turn, if any.
std::optional<double> main_value(
    const splendor::Decision& decision,
    const splendor::TurnChoice& choice,
    const std::uint32_t max_game_plies,
    const splendor::Catalog& catalog) {
    using namespace cppsml;
    const std::uint8_t actor = decision.state.current_player;
    const auto value = [&](const TerminalFacts& facts) {
        const std::optional<std::uint8_t> winner = sole_winner(facts.winners);
        return !winner ? 0.0 : (*winner == actor ? 1.0 : -1.0);
    };
    const MainOutcome outcome = apply_main(decision, choice, max_game_plies, catalog);
    if (outcome.terminal) return value(*outcome.terminal);
    const std::optional<std::uint16_t> card = outcome.awaiting_draw()
        ? std::optional<std::uint16_t>(outcome.outcome_card_ids.front())
        : std::nullopt;
    const TurnStep step = resolve_main(outcome, card, max_game_plies, catalog);
    if (step.decision.phase != DecisionPhase::Cleanup) return std::nullopt;
    std::optional<double> best;
    bool all = true;
    for (const TurnChoice& cleanup : decision_choices(step.decision, max_game_plies, catalog)) {
        const TurnStep done = apply_cleanup(step.decision, cleanup, max_game_plies, catalog);
        if (!done.terminal) {
            all = false;
            continue;
        }
        if (value(*done.terminal) == 1.0) return 1.0;
        best = best ? std::max(*best, value(*done.terminal)) : value(*done.terminal);
    }
    return all ? best : std::nullopt;
}

std::uint64_t visit_sum(const cppsml::SearchResult& result) {
    return std::accumulate(
        result.visit_counts.begin(), result.visit_counts.end(), std::uint64_t{0});
}

double target_sum(const cppsml::SearchResult& result) {
    return std::accumulate(
        result.policy_target.begin(), result.policy_target.end(), 0.0);
}

}  // namespace

TEST(SearchTest, PriorTemperatureChangesAllocationAndMemoDoesNotRetemper) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    const Decision root = main_of(initial_state(catalog, cppsml::kPlayerCount, 160, 42));
    PuctSearchConfig config{128, 1.5, 0.0, {}, PuctMoveSelection{0.0, {}}, false};
    const auto run = [&](const double temperature) {
        config.prior_temperature = temperature;
        auto evaluator = std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.0F, true, 8.0F);
        SearchSession session(config, evaluator, 160, catalog);
        const SearchResult first = session.run(observe_actor(root), 73, 0);
        const SearchResult memoized = session.run(observe_actor(root), 73, 0);
        EXPECT_EQ(first.root_priors, memoized.root_priors);
        EXPECT_EQ(first.visit_counts, memoized.visit_counts);
        return first;
    };
    const SearchResult cold = run(0.5);
    const SearchResult baseline = run(1.0);
    const SearchResult hot = run(2.0);
    const auto maximum = [](const auto& values) {
        return *std::max_element(values.begin(), values.end());
    };
    // Reported priors stay the evaluator's, not the search correction.
    EXPECT_EQ(cold.root_priors, baseline.root_priors);
    EXPECT_EQ(baseline.root_priors, hot.root_priors);
    EXPECT_GT(maximum(cold.visit_counts), maximum(hot.visit_counts));
    EXPECT_NE(cold.policy_target, hot.policy_target);
    EXPECT_EQ(cold.root_evaluator_value, hot.root_evaluator_value);
    for (const double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()}) {
        config.prior_temperature = invalid;
        EXPECT_FALSE(validate_search_config(config));
    }
}

TEST(SearchTest, OpeningPriorFollowsNodePlyAcrossReuseAndLateStarts) {
    using namespace cppsml;
    class Evaluator final : public SearchEvaluator {
    public:
        explicit Evaluator(bool oracle) : oracle_(oracle) {}
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            std::vector<SearchEvaluation> output;
            for (const auto& input : inputs) {
                SearchEvaluation row;
                const auto& state = input.view.state();
                row.utility = zero_sum_utility(state.current_player,
                    0.1F * static_cast<float>(token_count(state.players[state.current_player]) % 5));
                for (std::size_t i = 0; i < input.choices.size(); ++i) {
                    const auto& choice = input.choices[i];
                    // Public worlds: the oracle must not change hidden-policy sampling.
                    float logit = choice.is_cleanup()
                            || choice.family() == PrimaryFamily::Take
                        ? static_cast<float>(2 * (i % 4)) : -1000.0F;
                    if (oracle_ && state.game_ply < 8) logit /= 2.0F;
                    row.policy_logits.push_back(logit);
                }
                output.push_back(std::move(row));
            }
            return output;
        }
        std::string identity() const override { return oracle_ ? "opening-oracle" : "opening-raw"; }
    private:
        bool oracle_;
    };
    const Catalog catalog = load_catalog();
    PuctSearchConfig config{128, 1.5, 2.0, {}, PuctMoveSelection{0.0, {}}, true};
    SearchSession oracle(config, std::make_shared<Evaluator>(true), 160, catalog);
    config.prior_opening = PuctPriorOpening{8, 2.0};
    SearchSession scheduled(config, std::make_shared<Evaluator>(false), 160, catalog);
    Decision decision = main_of(initial_state(catalog, cppsml::kPlayerCount, 160, 42));
    bool reused_after_boundary = false;
    for (std::uint32_t step = 0; step < 16; ++step) {
        const auto actual = scheduled.run(observe_actor(decision), 73 + step, 0);
        const auto expected = oracle.run(observe_actor(decision), 73 + step, 0);
        EXPECT_EQ(actual.visit_counts, expected.visit_counts);
        EXPECT_EQ(actual.selected_choice, expected.selected_choice);
        reused_after_boundary |= decision.state.game_ply >= 8 && actual.reused_tree;
        ASSERT_FALSE(play(decision, actual.selected_choice, 99, 160, catalog));
    }
    EXPECT_TRUE(reused_after_boundary);
    // Ordinal zero on a detached late start must not restart the opening.
    config.reuse_tree = false;
    SearchSession late(config, std::make_shared<Evaluator>(false), 160, catalog);
    config.prior_opening.reset();
    SearchSession base(config, std::make_shared<Evaluator>(false), 160, catalog);
    EXPECT_EQ(late.run(observe_actor(decision), 123, 0).visit_counts,
              base.run(observe_actor(decision), 123, 0).visit_counts);
    config.prior_opening = PuctPriorOpening{0, 1.5};
    EXPECT_FALSE(validate_search_config(config));
    config.prior_opening = PuctPriorOpening{8, 0.0};
    EXPECT_FALSE(validate_search_config(config));
}

TEST(SearchTest, SearchesThroughChanceIntoTheSameActorsCleanup) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    // Ten tokens: every reserve takes gold and owes a return.
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5);
    PlayerState& actor = state.players[state.current_player];
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        actor.tokens[color] = 2;
        state.bank_tokens[color] = 2;
    }
    auto evaluator = std::make_shared<FakeEvaluator>(PrimaryFamily::ReserveVisible, 0.3F);
    SearchSession session(
        PuctSearchConfig{24, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true},
        evaluator, max_game_plies, catalog);
    const SearchResult main = session.run(observe_actor(main_of(state)), 31, 0);
    EXPECT_EQ(main.selected_choice.family(), PrimaryFamily::ReserveVisible);
    std::vector<Decision> cleanups;
    for (const Decision& seen : evaluator->seen) {
        if (seen.phase == DecisionPhase::Cleanup) cleanups.push_back(seen);
    }
    ASSERT_FALSE(cleanups.empty());
    for (const Decision& cleanup : cleanups) {
        EXPECT_EQ(cleanup.state.current_player, state.current_player);
        EXPECT_EQ(cleanup.state.game_ply, state.game_ply);
        EXPECT_EQ(token_count(cleanup.state.players[state.current_player]), 11U);
    }
    // Same actor: 0.3 backs up unflipped.
    EXPECT_NEAR(*main.mean_action_values[selected_index(main)], 0.3, 1e-6);

    Decision decision = main_of(state);
    ASSERT_FALSE(play(decision, main.selected_choice, 7, max_game_plies, catalog));
    ASSERT_EQ(decision.phase, DecisionPhase::Cleanup);
    const SearchResult cleanup = session.run(observe_actor(decision), 32, 1);
    EXPECT_EQ(cleanup.candidate_keys.size(), kTokenColorCount);
    for (const std::string& key : cleanup.candidate_keys) {
        EXPECT_TRUE(key.starts_with("cleanup|d="));
    }
    EXPECT_NEAR(target_sum(cleanup), 1.0, 1e-9);
}

TEST(SearchTest, CleanupAllocationVisitsEveryChoiceAndSelectsByValue) {
    using namespace cppsml;
    // Prior peaks on the first choice; value grows with the other seat's white tokens.
    class WhiteEvaluator final : public SearchEvaluator {
    public:
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            std::vector<SearchEvaluation> result;
            for (const SearchEvaluationInput& input : inputs) {
                SearchEvaluation evaluation;
                const State& state = input.view.state();
                evaluation.utility = zero_sum_utility(
                    state.current_player,
                    0.1F * static_cast<float>(state.players[1 - state.current_player].tokens[0]));
                for (std::size_t index = 0; index < input.choices.size(); ++index) {
                    evaluation.policy_logits.push_back(index == 0 ? 0.0F : -120.0F);
                }
                result.push_back(std::move(evaluation));
            }
            return result;
        }
        std::string identity() const override { return "white-evaluator-v1"; }
    };
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5);
    PlayerState& actor = state.players[state.current_player];
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        actor.tokens[color] = 2;
        state.bank_tokens[color] = 2;
    }
    Decision decision = main_of(state);
    const std::vector<TurnChoice> mains = decision_choices(decision, max_game_plies, catalog);
    const auto reserve = std::find_if(mains.begin(), mains.end(), [](const TurnChoice& choice) {
        return choice.family() == PrimaryFamily::ReserveVisible;
    });
    ASSERT_NE(reserve, mains.end());
    ASSERT_FALSE(play(decision, *reserve, 7, max_game_plies, catalog));
    ASSERT_EQ(decision.phase, DecisionPhase::Cleanup);
    const std::vector<TurnChoice> cleanups = decision_choices(decision, max_game_plies, catalog);
    const std::size_t count = cleanups.size();
    const auto returns_white = static_cast<std::size_t>(
        std::find_if(cleanups.begin(), cleanups.end(), [](const TurnChoice& choice) {
            return choice.returned(0) == 1;
        }) - cleanups.begin());
    ASSERT_LT(returns_white, count);
    ASSERT_NE(returns_white, 0U);  // the prior's favourite is another choice

    const auto allocation = [](const std::uint32_t minimum, const std::uint32_t additional) {
        PuctSearchConfig config{24, 1.5, 0.0, PuctRootNoise{0.3, 0.25},
                                PuctMoveSelection{1.0, {}}, false};
        config.cleanup = PuctCleanupAllocation{minimum, additional};
        return config;
    };
    SearchSession one_each(allocation(1, 0), std::make_shared<WhiteEvaluator>(),
                           max_game_plies, catalog);
    const SearchResult valued = one_each.run(observe_actor(decision), 11, 0);
    EXPECT_EQ(valued.completed_simulations, count);
    EXPECT_EQ(selected_index(valued), returns_white);
    // Target softmax((50 + N_max) * Q), N_max = 1; values -0.1 / -0.2.
    double partition = 0.0;
    for (std::size_t action = 0; action < count; ++action) {
        EXPECT_EQ(valued.visit_counts[action], 1U);
        EXPECT_EQ(valued.noise_visit_counts[action], 0U);
        EXPECT_NEAR(*valued.mean_action_values[action],
                    action == returns_white ? -0.1 : -0.2, 1e-6);
        partition += std::exp(51.0 * (*valued.mean_action_values[action] + 0.1));
    }
    double expected_value = 0.0;
    for (std::size_t action = 0; action < count; ++action) {
        const double q = *valued.mean_action_values[action];
        const double expected = std::exp(51.0 * (q + 0.1)) / partition;
        EXPECT_NEAR(valued.policy_target[action], expected, 1e-9);
        expected_value += expected * q;
    }
    EXPECT_NEAR(valued.root_value, expected_value, 1e-6);

    SearchSession forced_only(allocation(4, 0), std::make_shared<WhiteEvaluator>(),
                              max_game_plies, catalog);
    for (const std::uint64_t visits : forced_only.run(observe_actor(decision), 15, 0).visit_counts) {
        EXPECT_EQ(visits, 4U);
    }

    SearchSession allocated(allocation(4, 10), std::make_shared<WhiteEvaluator>(),
                            max_game_plies, catalog);
    const SearchResult deep = allocated.run(observe_actor(decision), 12, 0);
    EXPECT_EQ(deep.completed_simulations, 4 * count + 10);
    for (const std::uint64_t visits : deep.visit_counts) EXPECT_GE(visits, 4U);
    EXPECT_EQ(allocated.run(observe_actor(main_of(state)), 13, 0).completed_simulations, 24U);
    SearchSession unallocated(
        PuctSearchConfig{static_cast<std::uint32_t>(4 * count + 10), 1.5, 0.0, std::nullopt,
                         PuctMoveSelection{0.0, {}}, false},
        std::make_shared<WhiteEvaluator>(), max_game_plies, catalog);
    const SearchResult starved = unallocated.run(observe_actor(decision), 12, 0);
    EXPECT_TRUE(std::any_of(starved.visit_counts.begin(), starved.visit_counts.end(),
                            [](const std::uint64_t visits) { return visits == 0; }));

    // Selected-action cannot stop early: any simulation may revise Q.
    PuctSearchConfig clean = allocation(4, 10);
    clean.root_noise.reset();
    clean.move_selection.temperature = 0.0;
    SearchWorker worker(clean, max_game_plies, catalog, SearchUse::SelectedAction);
    WhiteEvaluator evaluator;
    worker.begin(observe_actor(decision), 14, 0);
    SearchEvaluationBatch batch(1);
    while (true) {
        batch.add_pending(worker);
        if (batch.empty()) break;
        batch.evaluate(evaluator);
    }
    EXPECT_EQ(worker.completed_simulations(), 4 * count + 10);
}

// Turn reaches the cap, so every return draws.
TEST(SearchTest, ResolvedCleanupRootIgnoresTheForcedPhase) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 1;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5);
    PlayerState& actor = state.players[state.current_player];
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        actor.tokens[color] = 2;
        state.bank_tokens[color] = 2;
    }
    Decision decision = main_of(state);
    const std::vector<TurnChoice> mains = decision_choices(decision, max_game_plies, catalog);
    const auto reserve = std::find_if(mains.begin(), mains.end(), [](const TurnChoice& choice) {
        return choice.family() == PrimaryFamily::ReserveVisible;
    });
    ASSERT_NE(reserve, mains.end());
    ASSERT_FALSE(play(decision, *reserve, 7, max_game_plies, catalog));
    ASSERT_EQ(decision.phase, DecisionPhase::Cleanup);
    const std::size_t count = decision_choices(decision, max_game_plies, catalog).size();
    PuctSearchConfig config{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, false};
    config.cleanup = PuctCleanupAllocation{2, 0};
    SearchSession session(config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.4F),
                          max_game_plies, catalog);
    const SearchResult result = session.run(observe_actor(decision), 21, 0);
    EXPECT_EQ(result.completed_simulations, 2 * count);
    EXPECT_EQ(selected_index(result), 0U);
    EXPECT_EQ(result.visit_counts[0], 2 * count);
    EXPECT_EQ(result.root_value, 0.0F);
    for (std::size_t action = 0; action < count; ++action) {
        EXPECT_DOUBLE_EQ(result.policy_target[action], 1.0 / static_cast<double>(count));
    }

    PuctSearchConfig timed_config = config;
    timed_config.reuse_tree = true;
    SearchSession timed_session(
        timed_config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.4F),
        max_game_plies, catalog, 16);
    GameClock clock({ClockKind::Turn, {250, 250}});
    clock.run(decision.state.current_player, decision.state.game_ply, 0.0);
    TurnTimer timer(TimeAllocation{}, clock, 0.0, SimulatedTime{1.0, 2.0, 3.0});
    const SearchStop running;
    const SearchResult timed = timed_session.run_open_ended(
        observe_actor(decision), 21, 0, running, 64, &timer);
    EXPECT_EQ(timer.end(), TurnTimerEnd::Resolved);
    EXPECT_EQ(timed.completed_simulations, 0U);
    EXPECT_EQ(timed.selected_choice, result.selected_choice);
    EXPECT_EQ(timed.policy_target, result.policy_target);
    EXPECT_EQ(timed.root_value, result.root_value);

    SearchWorker worker(config, max_game_plies, catalog, SearchUse::SelectedAction);
    FakeEvaluator evaluator(PrimaryFamily::Take, 0.4F);
    worker.begin(observe_actor(decision), 21, 0);
    SearchEvaluationBatch batch(1);
    while (true) {
        batch.add_pending(worker);
        if (batch.empty()) break;
        batch.evaluate(evaluator);
    }
    EXPECT_EQ(worker.selected_choice(), result.selected_choice);
    EXPECT_EQ(worker.completed_simulations(), 2 * count);
}

// Credit must not change model simulation count (shaped by the concealed card).
TEST(SearchTest, ReusedCleanupRootCreditsInheritedVisitsAndKeepsItsMinimum) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5);
    PlayerState& actor = state.players[state.current_player];
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        actor.tokens[color] = 2;
        state.bank_tokens[color] = 2;
    }
    const std::uint16_t concealed = state.unknown_card_ids.front();
    actor.reserves[0] = Reserve{catalog.card(concealed).tier, concealed, true};
    state.unknown_card_ids.erase(concealed);
    PuctSearchConfig config{2048, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    config.cleanup = PuctCleanupAllocation{3, 0};
    config.model_simulations = 16;
    SearchSession session(
        config, std::make_shared<FakeEvaluator>(PrimaryFamily::ReserveVisible, 0.3F),
        max_game_plies, catalog);
    Decision decision = main_of(state);
    const SearchResult main = session.run(observe_actor(decision), 31, 0);
    EXPECT_EQ(main.completed_simulations, 2048U);
    EXPECT_EQ(main.model_simulations, 16U);
    ASSERT_FALSE(play(decision, main.selected_choice, 7, max_game_plies, catalog));
    ASSERT_EQ(decision.phase, DecisionPhase::Cleanup);
    const SearchResult cleanup = session.run(observe_actor(decision), 32, 1);
    ASSERT_TRUE(cleanup.reused_tree);
    const std::size_t count = cleanup.candidate_keys.size();
    EXPECT_LT(cleanup.completed_simulations, 3 * count);
    EXPECT_GE(visit_sum(cleanup), 3 * count);
    EXPECT_EQ(cleanup.model_simulations, 16U);
    std::uint64_t most = 0;
    for (const std::uint64_t visits : cleanup.visit_counts) {
        EXPECT_GE(visits, 3U);
        most = std::max(most, visits);
    }
    std::vector<double> scores;
    for (const auto& value : cleanup.mean_action_values) {
        scores.push_back((50.0 + static_cast<double>(most)) * *value);
    }
    const double peak = *std::max_element(scores.begin(), scores.end());
    double partition = 0.0;
    for (const double score : scores) partition += std::exp(score - peak);
    for (std::size_t action = 0; action < count; ++action) {
        EXPECT_NEAR(cleanup.policy_target[action], std::exp(scores[action] - peak) / partition,
                    1e-9);
    }
}

TEST(SearchTest, GumbelTargetKeepsMassBelowTheFloatFloor) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const State initial = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    SearchSession gumbel(
        GumbelSearchConfig{16, 4, 1.0, false},
        std::make_shared<PeakedEvaluator>(),
        max_game_plies,
        catalog);
    const SearchResult result = gumbel.run(observe_actor(main_of(initial)), 4242, 0);
    const double smallest = *std::min_element(
        result.policy_target.begin(), result.policy_target.end());
    EXPECT_GT(smallest, 0.0) << "improved target keeps mass on every candidate";
    EXPECT_LT(smallest, static_cast<double>(std::numeric_limits<float>::denorm_min()))
        << "a peaked prior drives improved mass below the float32 floor";
    EXPECT_NEAR(target_sum(result), 1.0, 1e-9);
}

TEST(SearchTest, BatchedWorkersPreserveIndependentSearchResults) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 6;
    const std::vector<SearchConfig> configs{
        PuctSearchConfig{7, 1.5, 0.1, PuctRootNoise{0.3, 0.25},
                         PuctMoveSelection{1.0, {}}, false},
        PuctSearchConfig{1, 1.5, 0.0, {}, PuctMoveSelection{0.0, {}}, false},
        GumbelSearchConfig{16, 4, 1.0, false},
    };
    auto evaluator = std::make_shared<FeatureEvaluator>(max_game_plies, catalog);
    std::vector<SearchWorker> workers;
    std::vector<SearchResult> expected;
    workers.reserve(configs.size());
    for (std::size_t index = 0; index < configs.size(); ++index) {
        const Decision decision = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210 + index));
        const std::uint64_t seed = 4242 + index;
        SearchSession session(configs[index], evaluator, max_game_plies, catalog);
        expected.push_back(session.run(observe_actor(decision), seed, 0));
        workers.emplace_back(
            configs[index], max_game_plies, catalog, SearchUse::FullResult);
        workers.back().begin(observe_actor(decision), seed, 0);
    }
    SearchEvaluationBatch batch(workers.size());
    while (true) {
        for (auto& worker : workers) batch.add_pending(worker);
        if (batch.empty()) break;
        batch.evaluate(*evaluator);
    }
    for (std::size_t index = 0; index < workers.size(); ++index) {
        const auto& actual = workers[index].take_result();
        const auto& reference = expected[index];
        EXPECT_EQ(actual.candidate_keys, reference.candidate_keys);
        EXPECT_EQ(actual.selected_choice, reference.selected_choice);
        EXPECT_EQ(actual.policy_target, reference.policy_target);
        EXPECT_EQ(actual.visit_counts, reference.visit_counts);
        EXPECT_EQ(actual.noise_visit_counts, reference.noise_visit_counts);
        EXPECT_EQ(actual.mean_action_values, reference.mean_action_values);
        EXPECT_EQ(actual.root_evaluator_value, reference.root_evaluator_value);
        EXPECT_EQ(actual.root_value, reference.root_value);
        EXPECT_EQ(actual.completed_simulations, reference.completed_simulations);
    }
}

// Self-play builds every game's worker on a scheduler thread and advances them on its task pool:
// recycled tree nodes belong to the advancing thread's pool, never to the builder's.
TEST(SearchTest, WorkersAdvancedOnATaskPoolRecycleTreesPerThread) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::size_t count = 48;
    const SearchConfig config = PuctSearchConfig{48, 1.5, 0.0, {}, PuctMoveSelection{0.0, {}}, false};
    auto evaluator = std::make_shared<FeatureEvaluator>(max_game_plies, catalog);
    std::vector<SearchWorker> workers;
    workers.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        workers.emplace_back(config, max_game_plies, catalog, SearchUse::FullResult);
    }
    TaskPool pool(3);
    SearchEvaluationBatch batch(count);
    // Each round releases the previous round's trees, so later rounds search on recycled nodes.
    for (std::uint64_t round = 0; round < 4; ++round) {
        std::vector<Decision> decisions;
        for (std::size_t index = 0; index < count; ++index) {
            decisions.push_back(main_of(initial_state(
                catalog, cppsml::kPlayerCount, max_game_plies, 7000 + 97 * round + index)));
            workers[index].begin(observe_actor(decisions.back()), 31 * round + index, 0);
        }
        while (true) {
            for (auto& worker : workers) batch.add_pending(worker);
            if (batch.empty()) break;
            batch.evaluate(*evaluator, &pool);
        }
        for (std::size_t index = 0; index < count; ++index) {
            const auto& actual = workers[index].take_result();
            SearchSession session(config, evaluator, max_game_plies, catalog);
            const SearchResult expected = session.run(observe_actor(decisions[index]), 31 * round + index, 0);
            EXPECT_EQ(actual.visit_counts, expected.visit_counts);
            EXPECT_EQ(actual.mean_action_values, expected.mean_action_values);
            EXPECT_EQ(actual.root_value, expected.root_value);
        }
    }
}

TEST(SearchTest, LeafBatchesSpendTheBudgetInFewerEvaluatorCalls) {
    using namespace cppsml;
    class BatchRecorder final : public SearchEvaluator {
    public:
        BatchRecorder(const std::uint32_t max_game_plies, Catalog catalog)
            : inner_(max_game_plies, std::move(catalog)) {}
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            widths.push_back(inputs.size());
            for (std::size_t left = 0; left < inputs.size(); ++left) {
                for (std::size_t right = left + 1; right < inputs.size(); ++right) {
                    if (inputs[left].view.decision() == inputs[right].view.decision()) {
                        ++duplicates;
                    }
                }
            }
            return inner_.evaluate(inputs);
        }
        std::string identity() const override { return inner_.identity(); }
        std::vector<std::size_t> widths;
        std::size_t duplicates{};

    private:
        FeatureEvaluator inner_;
    };
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::uint32_t budget = 64;
    // Peaked priors force contention, so waits occur.
    PuctSearchConfig config{budget, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, false};
    config.model_simulations = 32;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 2024);
    const std::uint16_t concealed = state.unknown_card_ids.front();
    state.players[state.current_player].reserves[0] =
        Reserve{catalog.card(concealed).tier, concealed, true};
    state.unknown_card_ids.erase(concealed);
    const Decision decision = main_of(state);

    std::vector<std::size_t> calls;
    for (const std::uint32_t leaf_batch : {1U, 4U, 16U}) {
        SCOPED_TRACE(leaf_batch);
        auto recorder = std::make_shared<BatchRecorder>(max_game_plies, catalog);
        SearchSession session(config, recorder, max_game_plies, catalog, leaf_batch);
        const SearchResult result = session.run(observe_actor(decision), 77, 0);
        EXPECT_EQ(result.completed_simulations, budget);
        EXPECT_EQ(result.model_simulations, 32U);
        EXPECT_EQ(visit_sum(result), budget);
        EXPECT_EQ(recorder->duplicates, 0U);
        EXPECT_LE(*std::max_element(recorder->widths.begin(), recorder->widths.end()), leaf_batch);
        calls.push_back(recorder->widths.size());
        const Decision open = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 2025));
        PuctSearchConfig reusing = config;
        reusing.reuse_tree = true;
        reusing.model_simulations = 0;
        auto takes = std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.2F);
        SearchSession retained(reusing, takes, max_game_plies, catalog, leaf_batch);
        const SearchResult first = retained.run(observe_actor(open), 77, 0);
        Decision next = open;
        ASSERT_FALSE(play(next, first.selected_choice, 3, max_game_plies, catalog));
        ASSERT_EQ(next.phase, DecisionPhase::Main) << "a take completes its turn";
        const std::vector<TurnChoice> replies = decision_choices(next, max_game_plies, catalog);
        const TurnChoice& take = *std::find_if(
            replies.begin(), replies.end(), [](const TurnChoice& choice) {
                return choice.family() == PrimaryFamily::Take;
            });
        ASSERT_FALSE(play(next, take, 4, max_game_plies, catalog));
        const SearchResult reply = retained.run(observe_actor(next), 78, 1);
        EXPECT_TRUE(reply.reused_tree);
        EXPECT_EQ(visit_sum(reply), budget) << "credited visits complete the budget exactly";
    }
    EXPECT_GT(calls[0], 4 * calls[2]) << "sixteen leaves per call cut the calls";
    EXPECT_GT(calls[0], calls[1]);

    State held = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5);
    PlayerState& actor = held.players[held.current_player];
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        actor.tokens[color] = 2;
        held.bank_tokens[color] = 2;
    }
    Decision cleanup = main_of(held);
    const std::vector<TurnChoice> mains = decision_choices(cleanup, max_game_plies, catalog);
    const auto reserve = std::find_if(mains.begin(), mains.end(), [](const TurnChoice& choice) {
        return choice.family() == PrimaryFamily::ReserveVisible;
    });
    ASSERT_FALSE(play(cleanup, *reserve, 7, max_game_plies, catalog));
    ASSERT_EQ(cleanup.phase, DecisionPhase::Cleanup);
    const std::size_t count = decision_choices(cleanup, max_game_plies, catalog).size();
    ASSERT_GT(count, 1U);
    PuctSearchConfig allocated{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, false};
    allocated.cleanup = PuctCleanupAllocation{3, 2};
    SearchSession session(
        allocated, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.4F), max_game_plies,
        catalog, 8);
    const SearchResult covered = session.run(observe_actor(cleanup), 21, 0);
    EXPECT_EQ(covered.completed_simulations, 3 * count + 2);
    for (const std::uint64_t visits : covered.visit_counts) EXPECT_GE(visits, 3U);
}

TEST(SearchTest, OpenEndedLeafBatchesHonorTheLimitAndTheStop) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const Decision decision = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 31337));
    PuctSearchConfig config{16, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    config.model_simulations = 16;
    const SearchStop running;
    SearchSession session(
        config, std::make_shared<FeatureEvaluator>(max_game_plies, catalog), max_game_plies,
        catalog, 8);
    const SearchResult limited = session.run_open_ended(observe_actor(decision), 5, 0, running, 70);
    EXPECT_EQ(visit_sum(limited), 70U);
    EXPECT_EQ(limited.completed_simulations, 70U);
    SearchStop stopped;
    stopped.request();
    SearchSession fresh(
        config, std::make_shared<FeatureEvaluator>(max_game_plies, catalog), max_game_plies,
        catalog, 8);
    const SearchResult minimal = fresh.run_open_ended(observe_actor(decision), 5, 0, stopped, 70);
    EXPECT_EQ(minimal.completed_simulations, 1U) << "one visit makes a PUCT root ready";
}

TEST(SearchTest, AnOpenEndedLimitEndsTheSearchByItsOwnWork) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const Decision root = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210));
    const PuctSearchConfig config{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    SearchSession session(
        config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.2F),
        max_game_plies, catalog);
    GameClock clock({ClockKind::Bank, {3'000, 3'000}});
    clock.run(root.state.current_player, root.state.game_ply, 0.0);
    // Even shares over 30 turns: 100 ms; a simulation costs one.
    TurnTimer timer(
        TimeAllocation{30.0, 8.0, std::nullopt, 1.0}, clock, 0.0,
        SimulatedTime{1.0, 0.0, 0.0});
    const SearchStop running;

    const SearchResult slice =
        session.run_open_ended(observe_actor(root), 11, 0, running, 40, &timer);
    EXPECT_EQ(slice.completed_simulations, 40U) << "the visit limit ended the slice";
    EXPECT_EQ(timer.end(), TurnTimerEnd::None);
    const SearchResult rest =
        session.run_open_ended(observe_actor(root), 11, 0, running, 100'000, &timer);
    EXPECT_EQ(rest.completed_simulations, 60U);
    EXPECT_EQ(timer.end(), TurnTimerEnd::Budget);
    EXPECT_DOUBLE_EQ(timer.elapsed_ms(), 100.0);
}

TEST(SearchTest, ClockedResolvedRootsStopWithoutHeuristicSettling) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    struct Case {
        State state;
        std::uint32_t max_game_plies;
        std::optional<SearchProofConfig> proof;
        ClockKind clock;
        std::uint32_t leaf_batch;
    };
    const std::vector<Case> cases{
        {closer_can_score(catalog, 160).first, 160, {}, ClockKind::Bank, 1},
        {starter_can_close(catalog, 160).first, 160,
         SearchProofConfig{2, 20'000, 0}, ClockKind::Bank, 16},
        {closer_can_score(catalog, 160, 0).first, 160, {}, ClockKind::Turn, 16},
        {starter_can_close(catalog, 3).first, 3, {}, ClockKind::Turn, 1},
    };
    for (const Case& test : cases) {
        PuctSearchConfig config{16, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
        config.proof = test.proof;
        auto evaluator = std::make_shared<FakeEvaluator>(PrimaryFamily::Take, -0.5F);
        SearchSession session(config, evaluator, test.max_game_plies, catalog, test.leaf_batch);
        const PlayerView root = observe_actor(main_of(test.state));
        GameClock clock({test.clock, {3'000, 3'000}});
        clock.run(test.state.current_player, test.state.game_ply, 0.0);
        TurnTimer timer(TimeAllocation{}, clock, 0.0, SimulatedTime{1.0, 2.0, 3.0});
        const SearchStop running;
        const SearchResult timed = session.run_open_ended(root, 11, 0, running, 64, &timer);
        ASSERT_TRUE(timed.resolved);
        EXPECT_EQ(timer.end(), TurnTimerEnd::Resolved);
        EXPECT_EQ(timed.completed_simulations, 0U);
        EXPECT_DOUBLE_EQ(timer.elapsed_ms(), 5.0) << "root row and call are still charged";
        EXPECT_EQ(timed.root_evaluator_value, -0.5F);
        EXPECT_EQ(evaluator->seen.size(), 1U);

        const SearchResult analysis = session.run_open_ended(root, 11, 0, running, 64);
        EXPECT_TRUE(analysis.reused_tree);
        EXPECT_EQ(visit_sum(analysis), 64U);
        EXPECT_EQ(analysis.selected_choice, timed.selected_choice);
        EXPECT_EQ(analysis.policy_target, timed.policy_target);
        EXPECT_EQ(analysis.root_value, timed.root_value);

        SearchSession training(config, evaluator, test.max_game_plies, catalog, test.leaf_batch);
        const SearchResult fixed = training.run(root, 11, 0);
        EXPECT_EQ(fixed.completed_simulations, config.simulation_budget);
        EXPECT_EQ(fixed.selected_choice, timed.selected_choice);
        EXPECT_EQ(fixed.policy_target, timed.policy_target);
    }
}

TEST(SearchTest, SelectedActionSearchKeepsTheWholeBudgetSelection) {
    using namespace cppsml;
    class CountingEvaluator final : public SearchEvaluator {
    public:
        CountingEvaluator(const std::uint32_t max_game_plies, Catalog catalog)
            : inner_(max_game_plies, std::move(catalog)) {}
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            rows += inputs.size();
            return inner_.evaluate(inputs);
        }
        std::string identity() const override { return inner_.identity(); }
        std::size_t rows{};

    private:
        FeatureEvaluator inner_;
    };
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::uint32_t budget = 48;
    const SearchConfig clean = PuctSearchConfig{
        budget, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false};
    const std::vector<SearchConfig> whole_budget{
        PuctSearchConfig{budget, 1.5, 0.25, PuctRootNoise{0.3, 0.25},
                         PuctMoveSelection{0.0, {}}, false},
        PuctSearchConfig{budget, 1.5, 0.25, std::nullopt,
                         PuctMoveSelection{0.0, PuctOpeningMoveSelection{1, 1.0}}, false},
        PuctSearchConfig{budget, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, true},
        GumbelSearchConfig{budget, 4, 1.0, false},
    };
    CountingEvaluator evaluator(max_game_plies, catalog);
    struct Selection {
        TurnChoice choice;
        std::size_t rows{};
    };
    const auto search = [&](SearchWorker& worker, const SearchUse use,
                            const Decision& decision, const std::uint64_t seed) {
        const std::size_t before = evaluator.rows;
        worker.begin(observe_actor(decision), seed, 0);
        SearchEvaluationBatch batch(1);
        while (true) {
            batch.add_pending(worker);
            if (batch.empty()) break;
            batch.evaluate(evaluator);
        }
        if (use == SearchUse::SelectedAction) {
            EXPECT_THROW(static_cast<void>(worker.take_result()), std::logic_error);
        } else {
            EXPECT_EQ(worker.take_result().selected_choice, worker.selected_choice());
        }
        return Selection{worker.selected_choice(), evaluator.rows - before};
    };
    const auto settle = [&](Decision& decision, const std::uint64_t seed) {
        for (;;) {
            const std::vector<TurnChoice> choices =
                decision_choices(decision, max_game_plies, catalog);
            if (choices.size() != 1) return true;
            if (play(decision, choices.front(), seed, max_game_plies, catalog)) return false;
        }
    };
    std::size_t saved_rows = 0;
    for (std::uint64_t sample = 0; sample < 24; ++sample) {
        Decision decision = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 7000 + sample));
        bool live = settle(decision, sample);
        for (std::uint64_t step = 0; live && step < sample % 9; ++step) {
            const std::vector<TurnChoice> choices =
                decision_choices(decision, max_game_plies, catalog);
            live = !play(decision, choices[(sample * 7 + step) % choices.size()], sample,
                         max_game_plies, catalog)
                && settle(decision, sample);
        }
        if (!live) continue;
        for (const SearchConfig& config : whole_budget) {
            SearchWorker full(config, max_game_plies, catalog, SearchUse::FullResult);
            SearchWorker selected(config, max_game_plies, catalog, SearchUse::SelectedAction);
            const Selection reference = search(full, SearchUse::FullResult, decision, 900 + sample);
            const Selection actual =
                search(selected, SearchUse::SelectedAction, decision, 900 + sample);
            EXPECT_EQ(actual.choice, reference.choice) << sample;
            EXPECT_EQ(actual.rows, reference.rows) << sample;
        }
        SearchWorker full(clean, max_game_plies, catalog, SearchUse::FullResult);
        SearchWorker selected(clean, max_game_plies, catalog, SearchUse::SelectedAction);
        std::size_t full_rows = 0;
        std::size_t selected_rows = 0;
        for (std::uint64_t step = 0; step < 6; ++step) {
            const std::uint64_t seed = 900 + sample * 16 + step;
            const Selection expected = search(
                full, SearchUse::FullResult, decision, seed);
            const Selection actual = search(
                selected, SearchUse::SelectedAction, decision, seed);
            EXPECT_EQ(actual.choice, expected.choice) << sample << ':' << step;
            full_rows += expected.rows;
            selected_rows += actual.rows;
            if (play(decision, expected.choice, seed, max_game_plies, catalog)
                || !settle(decision, seed)) {
                break;
            }
        }
        EXPECT_LE(selected_rows, full_rows) << sample;
        saved_rows += full_rows - selected_rows;
    }
    EXPECT_GT(saved_rows, 0U);
}

TEST(SearchTest, RejectsWrongBatchSizeBeforeAdvancingAnyWorker) {
    using namespace cppsml;
    class ShortEvaluator final : public SearchEvaluator {
    public:
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            FakeEvaluator evaluator(PrimaryFamily::Take, 0.2F);
            auto results = evaluator.evaluate(inputs);
            results.pop_back();
            return results;
        }
        std::string identity() const override { return "short-evaluator"; }
    };
    const Catalog catalog = load_catalog();
    const State state = initial_state(catalog, cppsml::kPlayerCount, 6, 90210);
    const SearchConfig config = PuctSearchConfig{
        1, 1.5, 0.0, {}, PuctMoveSelection{0.0, {}}, false};
    SearchWorker first(config, 6, catalog, SearchUse::FullResult);
    SearchWorker second(config, 6, catalog, SearchUse::FullResult);
    first.begin(observe_actor(main_of(state)), 41, 0);
    second.begin(observe_actor(main_of(state)), 42, 0);
    SearchEvaluationBatch batch(2);
    batch.add_pending(first);
    batch.add_pending(second);
    ShortEvaluator malformed;
    EXPECT_THROW(batch.evaluate(malformed), std::runtime_error);
    // Partial supply must not replace either root.
    ASSERT_EQ(first.pending().size(), 1U);
    ASSERT_EQ(second.pending().size(), 1U);
    EXPECT_EQ(first.pending().front().view.state().game_ply, state.game_ply);
    EXPECT_EQ(second.pending().front().view.state().game_ply, state.game_ply);
}

TEST(SearchTest, InvalidPolicyDoesNotPoisonTheRootOrLeafMemo) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    const auto root = main_of(initial_state(catalog, kPlayerCount, 6, 90210));
    for (const bool at_leaf : {false, true}) {
        SearchWorker worker(PuctSearchConfig{1, 0.75, 0.0, {}, {}, true},
                            6, catalog, SearchUse::FullResult);
        worker.begin(observe_actor(root), 41, 0);
        FakeEvaluator evaluator(PrimaryFamily::Take, 0.2F);
        if (at_leaf) {
            auto valid = evaluator.evaluate(worker.pending());
            worker.supply(valid);
        }
        auto bad = evaluator.evaluate(worker.pending());
        ASSERT_EQ(bad.size(), 1U);
        ASSERT_FALSE(bad.front().policy_logits.empty());
        const Decision retry = worker.pending().front().view.decision();
        bad.front().policy_logits.back() = -std::numeric_limits<float>::infinity();
        EXPECT_THROW(worker.supply(bad), std::invalid_argument);
        worker.begin(observe_actor(retry), 42, retry.state.game_ply);
        ASSERT_EQ(worker.pending().size(), 1U);
        EXPECT_EQ(worker.pending().front().view.decision(), retry);
        EXPECT_EQ(worker.pending().front().need, EvaluationNeed::Utility);
    }
}

TEST(SearchTest, RejectsUtilitiesOutsideTheSeatedSeats) {
    using namespace cppsml;
    class SeatEvaluator final : public SearchEvaluator {
    public:
        SeatEvaluator(const std::size_t seat, const float value) : seat_(seat), value_(value) {}
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            FakeEvaluator evaluator(PrimaryFamily::Take, 0.2F);
            auto results = evaluator.evaluate(inputs);
            for (SearchEvaluation& result : results) result.utility[seat_] = value_;
            return results;
        }
        std::string identity() const override { return "seat-evaluator"; }

    private:
        std::size_t seat_;
        float value_;
    };
    const Catalog catalog = load_catalog();
    const State state = initial_state(catalog, cppsml::kPlayerCount, 6, 90210);
    const SearchConfig config = PuctSearchConfig{
        4, 1.5, 0.0, {}, PuctMoveSelection{0.0, {}}, false};
    const auto run = [&](const std::size_t seat, const float value) {
        SearchSession session(config, std::make_shared<SeatEvaluator>(seat, value), 6, catalog);
        return session.run(observe_actor(main_of(state)), 7, 0);
    };
    EXPECT_NO_THROW(run(1, -1.0F));
    EXPECT_THROW(run(1, 1.5F), std::invalid_argument);
    EXPECT_THROW(run(kPlayerCount, 0.25F), std::invalid_argument);
}

TEST(SearchTest, ExecutesPuctGumbelChanceAndReuseContracts) {
    using namespace cppsml;
    ASSERT_TRUE(!validate_search_config(PuctSearchConfig{
        0, 1.0, 0.0, {}, PuctMoveSelection{1.0, {}}, false}))
        << "PUCT zero budget rejection";
    ASSERT_TRUE(!validate_search_config(PuctSearchConfig{
        1, 0.0, 0.0, {}, PuctMoveSelection{1.0, {}}, false}))
        << "PUCT coefficient rejection";
    ASSERT_TRUE(!validate_search_config(PuctSearchConfig{
        1, 1.0, 0.0, PuctRootNoise{0.3, 1.1}, PuctMoveSelection{1.0, {}}, false}))
        << "PUCT root noise rejection";
    ASSERT_TRUE(!validate_search_config(PuctSearchConfig{
        1, 1.0, 0.0, {}, PuctMoveSelection{0.0, PuctOpeningMoveSelection{0, 1.0}}, false}))
        << "PUCT zero-length opening rejection";
    ASSERT_TRUE(!validate_search_config(PuctSearchConfig{
        1, 1.0, 0.0, {}, PuctMoveSelection{0.0, PuctOpeningMoveSelection{1, 0.0}}, false}))
        << "PUCT non-positive opening temperature rejection";
    ASSERT_TRUE(!validate_search_config(GumbelSearchConfig{1, 0, 1.0, false}))
        << "Gumbel candidate-count rejection";

    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 6;
    const State initial = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    const Decision root = main_of(initial);
    auto misaligned_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.0F, false);
    SearchSession misaligned(
        PuctSearchConfig{1, 1.0, 0.0, std::nullopt, PuctMoveSelection{1.0, {}}, false},
        misaligned_evaluator,
        max_game_plies,
        catalog);
    EXPECT_THROW(misaligned.run(observe_actor(root), 43, 0), std::invalid_argument);

    auto perspective_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.75F);
    SearchSession perspective(
        PuctSearchConfig{1, 2.0, 0.0, std::nullopt, PuctMoveSelection{1.0, {}}, false},
        perspective_evaluator,
        max_game_plies,
        catalog);
    const SearchResult one = perspective.run(observe_actor(root), 44, 0);
    ASSERT_TRUE(one.algorithm_contract == kPuctContract) << "PUCT result contract";
    ASSERT_TRUE(one.completed_simulations == 1 && visit_sum(one) == 1)
        << "PUCT exact simulation budget";
    ASSERT_TRUE(one.noise_visit_counts.size() == one.visit_counts.size())
        << "PUCT noise counts are candidate-aligned";
    ASSERT_TRUE(std::isfinite(one.root_evaluator_value)
                && std::isfinite(one.root_value)
                && one.root_value >= -1.0F
                && one.root_value <= 1.0F)
        << "PUCT returns bounded root values";
    ASSERT_TRUE(splendor::choice_key(one.selected_choice).starts_with("main|take|"))
        << "PUCT prior selection";
    ASSERT_TRUE(one.mean_action_values[selected_index(one)].has_value()
                && std::abs(*one.mean_action_values[selected_index(one)] + 0.75) < 1e-6)
        << "a completed turn flips to the decision player's perspective";

    auto puct_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.2F);
    SearchSession puct(
        PuctSearchConfig{12, 1.5, 0.1, std::nullopt, PuctMoveSelection{1.0, {}}, true},
        puct_evaluator,
        max_game_plies,
        catalog);
    const SearchResult first = puct.run(observe_actor(root), 91, 0);
    ASSERT_TRUE(visit_sum(first) == 12) << "PUCT visit accounting";
    ASSERT_TRUE(std::abs(target_sum(first) - 1.0) < 1e-6) << "PUCT target normalization";
    for (std::size_t action = 0; action < first.visit_counts.size(); ++action) {
        ASSERT_TRUE(std::abs(first.policy_target[action]
                    - static_cast<float>(first.visit_counts[action] / 12.0)) < 1e-6F)
            << "PUCT T=1 target";
    }
    Decision played = root;
    ASSERT_FALSE(play(played, first.selected_choice, 1, max_game_plies, catalog));
    ASSERT_EQ(played.phase, DecisionPhase::Main) << "a take completes its turn";
    const SearchResult reused = puct.run(observe_actor(played), 92, 1);
    ASSERT_TRUE(reused.reused_tree) << "direct decision subtree reuse";
    ASSERT_TRUE(visit_sum(reused) >= 12) << "reused aggregate visits retained";

    auto no_reuse_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.2F);
    SearchSession no_reuse(
        PuctSearchConfig{2, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, false},
        no_reuse_evaluator,
        max_game_plies,
        catalog);
    const SearchResult deterministic = no_reuse.run(observe_actor(root), 11, 0);
    ASSERT_TRUE(!deterministic.reused_tree && visit_sum(deterministic) == 2)
        << "disabled tree reuse";
    for (std::size_t action = 0; action < deterministic.visit_counts.size(); ++action) {
        ASSERT_TRUE(std::abs(deterministic.policy_target[action]
                    - static_cast<float>(deterministic.visit_counts[action] / 2.0))
                    < 1e-6F)
            << "PUCT zero move temperature leaves the visit target soft";
    }

    auto opening_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.2F);
    SearchSession opening_selection(
        PuctSearchConfig{
            100, 1.5, 0.0, std::nullopt,
            PuctMoveSelection{0.0, PuctOpeningMoveSelection{1, 10.0}}, false},
        opening_evaluator,
        max_game_plies,
        catalog);
    bool opening_sampled_non_greatest = false;
    for (std::uint64_t seed = 1; seed <= 64; ++seed) {
        const SearchResult opening = opening_selection.run(observe_actor(root), seed, 0);
        const SearchResult closed = opening_selection.run(observe_actor(root), seed, 1);
        const auto opening_max = std::max_element(
            opening.visit_counts.begin(), opening.visit_counts.end());
        const auto closed_max = std::max_element(
            closed.visit_counts.begin(), closed.visit_counts.end());
        opening_sampled_non_greatest = opening_sampled_non_greatest
            || opening.visit_counts[selected_index(opening)] < *opening_max;
        ASSERT_TRUE(closed.visit_counts[selected_index(closed)] == *closed_max)
            << "PUCT base temperature applies at the opening boundary";
    }
    ASSERT_TRUE(opening_sampled_non_greatest)
        << "PUCT opening temperature samples from effective counts";

    auto noisy_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.2F);
    SearchSession noisy(
        PuctSearchConfig{16, 1.5, 0.0, PuctRootNoise{0.3, 0.25}, PuctMoveSelection{0.0, {}}, false},
        noisy_evaluator,
        max_game_plies,
        catalog);
    const SearchResult noise_result = noisy.run(observe_actor(root), 1234, 0);
    const std::uint64_t noise_total = std::accumulate(
        noise_result.noise_visit_counts.begin(),
        noise_result.noise_visit_counts.end(),
        std::uint64_t{0});
    ASSERT_TRUE(noise_total > 0 && noise_total <= 16)
        << "PUCT directly attributes root selection flips";
    const std::uint64_t clean_total = visit_sum(noise_result) - noise_total;
    ASSERT_TRUE(clean_total >= 2) << "PUCT has enough clean mass for subtraction";
    ASSERT_EQ(visit_sum(noise_result), 16U) << "PUCT root holds the whole budget";
    // Clean counts drive behavior and root value; target keeps every visit.
    const auto effective_value = [](const SearchResult& result, const bool use_raw) {
        double value = 0.0;
        double total = 0.0;
        for (std::size_t action = 0; action < result.visit_counts.size(); ++action) {
            const std::uint64_t count = use_raw
                ? result.visit_counts[action]
                : result.visit_counts[action] - result.noise_visit_counts[action];
            if (count == 0) continue;
            value += static_cast<double>(count) * *result.mean_action_values[action];
            total += static_cast<double>(count);
        }
        return value / total;
    };
    std::size_t greatest_clean = 0;
    for (std::size_t action = 0; action < noise_result.visit_counts.size(); ++action) {
        ASSERT_TRUE(noise_result.noise_visit_counts[action]
                    <= noise_result.visit_counts[action])
            << "PUCT noise visits are a subset of aggregate visits";
        const auto clean = noise_result.visit_counts[action]
            - noise_result.noise_visit_counts[action];
        if (clean > noise_result.visit_counts[greatest_clean]
                - noise_result.noise_visit_counts[greatest_clean]) {
            greatest_clean = action;
        }
        ASSERT_NEAR(
            noise_result.policy_target[action],
            static_cast<float>(noise_result.visit_counts[action]) / 16.0F,
            1e-6F)
            << "PUCT target keeps noise-attributed visits";
    }
    ASSERT_EQ(selected_index(noise_result), greatest_clean)
        << "PUCT zero temperature selects the greatest effective count";
    ASSERT_NEAR(noise_result.root_value, effective_value(noise_result, false), 1e-5)
        << "PUCT root value weights clean counts";

    SearchSession low_clean_noise(
        PuctSearchConfig{16, 1.5, 0.0, PuctRootNoise{0.3, 1.0}, PuctMoveSelection{0.0, {}}, false},
        noisy_evaluator,
        max_game_plies,
        catalog);
    bool low_clean_fallback_observed = false;
    bool clean_boundary_observed = false;
    for (std::uint64_t seed = 1; seed <= 64; ++seed) {
        const SearchResult threshold = low_clean_noise.run(observe_actor(root), seed, 0);
        const std::uint64_t raw_total = visit_sum(threshold);
        const std::uint64_t attributed = std::accumulate(
            threshold.noise_visit_counts.begin(),
            threshold.noise_visit_counts.end(),
            std::uint64_t{0});
        const std::uint64_t remaining_clean = raw_total - attributed;
        const std::uint64_t minimum_clean = (raw_total + 7) / 8;
        if (raw_total != 16 || minimum_clean != 2
            || (remaining_clean != 1 && remaining_clean != 2)) continue;
        const double raw_value = effective_value(threshold, true);
        const double clean_value = effective_value(threshold, false);
        if (std::abs(raw_value - clean_value) <= 1e-4) continue;
        const bool use_raw = remaining_clean < minimum_clean;
        ASSERT_NEAR(threshold.root_value, use_raw ? raw_value : clean_value, 1e-5)
            << "PUCT effective counts switch at the inclusive one-eighth threshold";
        for (std::size_t action = 0; action < threshold.visit_counts.size(); ++action) {
            ASSERT_NEAR(
                threshold.policy_target[action],
                static_cast<float>(threshold.visit_counts[action]) / 16.0F,
                1e-6F)
                << "PUCT target is raw on either side of the threshold";
        }
        low_clean_fallback_observed = low_clean_fallback_observed || use_raw;
        clean_boundary_observed = clean_boundary_observed || !use_raw;
        if (low_clean_fallback_observed && clean_boundary_observed) break;
    }
    ASSERT_TRUE(low_clean_fallback_observed)
        << "PUCT nonzero clean mass below the one-eighth threshold";
    ASSERT_TRUE(clean_boundary_observed)
        << "PUCT clean mass exactly at the one-eighth threshold";

    auto chance_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::ReserveVisible, 0.0F);
    SearchSession chance_search(
        PuctSearchConfig{32, 2.0, 0.0, std::nullopt, PuctMoveSelection{1.0, {}}, false},
        chance_evaluator,
        max_game_plies,
        catalog);
    const SearchResult chance_result = chance_search.run(observe_actor(root), 991, 0);
    ASSERT_TRUE(visit_sum(chance_result) == 32) << "chance traversal simulation accounting";
    std::vector<std::vector<std::uint16_t>> ply_one_decks;
    for (const Decision& decision : chance_evaluator->seen) {
        if (decision.state.game_ply == 1) {
            const auto& deck = decision.state.unknown_card_ids;
            ply_one_decks.emplace_back(deck.begin(), deck.end());
        }
    }
    std::sort(ply_one_decks.begin(), ply_one_decks.end());
    ply_one_decks.erase(
        std::unique(ply_one_decks.begin(), ply_one_decks.end()),
        ply_one_decks.end());
    ASSERT_TRUE(ply_one_decks.size() > 1)
        << "chance traversals sample multiple public outcomes";

    auto gumbel_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.1F);
    SearchSession gumbel(
        GumbelSearchConfig{7, 3, 1.0, false},
        gumbel_evaluator,
        max_game_plies,
        catalog);
    const SearchResult halving = gumbel.run(observe_actor(root), 818, 0);
    SearchSession softer_gumbel(
        GumbelSearchConfig{7, 3, 0.25, false},
        std::make_shared<FakeEvaluator>(
            PrimaryFamily::Take, 0.1F), max_game_plies, catalog);
    const SearchResult softer = softer_gumbel.run(observe_actor(root), 818, 0);
    ASSERT_NE(softer.policy_target, halving.policy_target);
    ASSERT_EQ(softer.completed_simulations, halving.completed_simulations);
    ASSERT_FALSE(validate_search_config(GumbelSearchConfig{7, 3, 0.0, false}));
    ASSERT_FALSE(validate_search_config(GumbelSearchConfig{7, 3, -1.0, false}));
    ASSERT_TRUE(halving.algorithm_contract == kGumbelContract) << "Gumbel result contract";
    ASSERT_TRUE(visit_sum(halving) == 7 && halving.completed_simulations == 7)
        << "Gumbel exact simulation budget";
    ASSERT_TRUE(std::abs(target_sum(halving) - 1.0) < 1e-6)
        << "Gumbel target normalization";
    ASSERT_TRUE(std::all_of(
        halving.policy_target.begin(), halving.policy_target.end(),
        [](const double value) { return std::isfinite(value) && value > 0.0; }))
        << "Gumbel improved target retains candidate-complete mass";
    ASSERT_TRUE(std::all_of(
        halving.noise_visit_counts.begin(),
        halving.noise_visit_counts.end(),
        [](const std::uint64_t value) { return value == 0; }))
        << "Gumbel results have no noise-attributed visits";
    ASSERT_TRUE(std::isfinite(halving.root_value)
                && halving.root_value >= -1.0F
                && halving.root_value <= 1.0F)
        << "Gumbel returns a bounded post-search root value";

    auto sole_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.1F);
    SearchSession sole(
        GumbelSearchConfig{5, 1, 1.0, false},
        sole_evaluator,
        max_game_plies,
        catalog);
    const SearchResult sole_result = sole.run(observe_actor(root), 819, 0);
    ASSERT_TRUE(visit_sum(sole_result) == 5) << "single-candidate Gumbel budget";
    ASSERT_TRUE(std::count_if(
        sole_result.visit_counts.begin(), sole_result.visit_counts.end(),
        [](const std::uint64_t value) { return value != 0; }) == 1)
        << "single considered Gumbel action";

    for (const std::uint32_t budget : {3U, 4U}) {
        auto edge_evaluator = std::make_shared<FakeEvaluator>(
            PrimaryFamily::Take, 0.1F);
        SearchSession edge_case(
            GumbelSearchConfig{budget, 3, 1.0, false},
            edge_evaluator,
            max_game_plies,
            catalog);
        const SearchResult edge_result = edge_case.run(observe_actor(root), 820 + budget, 0);
        ASSERT_TRUE(visit_sum(edge_result) == budget)
            << "Gumbel phase-boundary and partial-phase accounting";
    }

    constexpr std::uint32_t terminal_max_game_plies = 1;
    State terminal_start = initial_state(
        catalog, cppsml::kPlayerCount, terminal_max_game_plies, 7);
    terminal_start.players[0].prestige = 1;
    auto terminal_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.9F);
    SearchSession terminal_search(
        PuctSearchConfig{3, 1.0, 0.0, std::nullopt, PuctMoveSelection{1.0, {}}, false},
        terminal_evaluator,
        terminal_max_game_plies,
        catalog);
    const SearchResult terminal = terminal_search.run(observe_actor(main_of(terminal_start)), 2, 0);
    for (const auto value : terminal.mean_action_values) {
        if (value) ASSERT_TRUE(*value == 0.0) << "max-ply terminal draw value";
    }
    ASSERT_TRUE(terminal_evaluator->seen.size() == 1)
        << "PUCT does not evaluate beyond max-ply terminal";

    auto terminal_gumbel_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.9F);
    SearchSession terminal_gumbel(
        GumbelSearchConfig{3, 2, 1.0, false},
        terminal_gumbel_evaluator,
        terminal_max_game_plies,
        catalog);
    const SearchResult gumbel_terminal = terminal_gumbel.run(observe_actor(main_of(terminal_start)), 3, 0);
    for (const auto value : gumbel_terminal.mean_action_values) {
        if (value) ASSERT_TRUE(*value == 0.0) << "Gumbel max-ply terminal draw value";
    }
    ASSERT_TRUE(terminal_gumbel_evaluator->seen.size() == 1)
        << "Gumbel does not evaluate beyond max-ply terminal";
}

TEST(SearchTest, ReusesTheObservedDescendantAcrossAnOpponentPly) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 12;
    const Decision root = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210));
    const PuctSearchConfig config{
        64, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    const auto first_take = [&](const Decision& decision) {
        const std::vector<TurnChoice> choices =
            decision_choices(decision, max_game_plies, catalog);
        return *std::find_if(choices.begin(), choices.end(), [](const TurnChoice& choice) {
            return choice.family() == PrimaryFamily::Take;
        });
    };

    auto evaluator = std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.2F);
    SearchSession seat(config, evaluator, max_game_plies, catalog);
    const SearchResult first = seat.run(observe_actor(root), 4242, 0);

    Decision answered = root;
    ASSERT_FALSE(play(answered, first.selected_choice, 1, max_game_plies, catalog));
    ASSERT_EQ(answered.phase, DecisionPhase::Main) << "a take completes its turn";
    // Equal within-family priors leave PUCT's candidate-order tie break.
    ASSERT_FALSE(play(answered, first_take(answered), 2, max_game_plies, catalog));
    ASSERT_EQ(answered.phase, DecisionPhase::Main);

    const SearchResult reused = seat.run(observe_actor(answered), 4243, 1);
    ASSERT_TRUE(reused.reused_tree) << "one seat re-roots across the opponent's ply";
    const std::uint64_t inherited = visit_sum(reused) - reused.completed_simulations;
    ASSERT_TRUE(inherited > 0) << "reused aggregate visits are retained";
    ASSERT_EQ(visit_sum(reused), std::max<std::uint64_t>(64, inherited))
        << "inherited visits count toward the budget";
    const std::vector<TurnChoice> observed = decision_choices(answered, max_game_plies, catalog);
    ASSERT_EQ(reused.candidate_keys.size(), observed.size())
        << "the reused root is the observed decision, not another node at its ply";
    for (std::size_t row = 0; row < observed.size(); ++row) {
        ASSERT_EQ(reused.candidate_keys[row], splendor::choice_key(observed[row]))
            << "the reused root is the observed decision, not another node at its ply";
    }

    const std::vector<TurnChoice> own = decision_choices(root, max_game_plies, catalog);
    std::size_t other = own.size();
    for (std::size_t row = 0; row < own.size(); ++row) {
        if (own[row].family() != PrimaryFamily::Take
            || row == selected_index(first)) continue;
        if (other == own.size() || first.visit_counts[row] > first.visit_counts[other]) {
            other = row;
        }
    }
    ASSERT_TRUE(other != own.size()) << "a second root take candidate exists";
    // Two visits materialize the unplayed action's subtree.
    ASSERT_TRUE(first.visit_counts[other] >= 2)
        << "the unplayed root action's subtree is materialized";
    Decision diverged = root;
    ASSERT_FALSE(play(diverged, own[other], 1, max_game_plies, catalog));
    ASSERT_FALSE(play(diverged, first_take(diverged), 2, max_game_plies, catalog));

    auto unrelated_evaluator = std::make_shared<FakeEvaluator>(
        PrimaryFamily::Take, 0.2F);
    SearchSession unrelated(config, unrelated_evaluator, max_game_plies, catalog);
    unrelated.run(observe_actor(root), 4242, 0);
    const SearchResult fresh = unrelated.run(observe_actor(diverged), 4244, 1);
    ASSERT_TRUE(!fresh.reused_tree && visit_sum(fresh) == 64)
        << "a descendant of an unplayed root action starts a fresh tree";
}

TEST(SearchTest, FastInvocationsShareTheWorkersTreeAndCredit) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 12;
    const Decision root = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210));
    const PuctSearchConfig full{
        64, 1.5, 0.25, PuctRootNoise{0.3, 0.25}, PuctMoveSelection{0.0, {}}, true};
    PuctSearchConfig fast = full;
    fast.simulation_budget = 8;
    fast.root_noise.reset();
    PuctSearchConfig wider = fast;
    wider.c_puct = 2.0;
    EXPECT_THROW(
        SearchWorker(
            full, max_game_plies, catalog, SearchUse::FullResult,
            {.fast_search = wider}),
        std::invalid_argument);
    auto evaluator = std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.2F);
    SearchWorker worker(
        full, max_game_plies, catalog, SearchUse::FullResult, {.fast_search = fast});
    const auto drive = [&] {
        SearchEvaluationBatch batch(1);
        while (true) {
            batch.add_pending(worker);
            if (batch.empty()) break;
            batch.evaluate(*evaluator);
        }
        return worker.take_result();
    };
    worker.begin(observe_actor(root), 4242, 0);
    const SearchResult first = drive();
    ASSERT_EQ(first.completed_simulations, 64U);

    Decision answered = root;
    ASSERT_FALSE(play(answered, first.selected_choice, 1, max_game_plies, catalog));
    const std::vector<TurnChoice> replies = decision_choices(answered, max_game_plies, catalog);
    ASSERT_FALSE(play(
        answered,
        *std::find_if(replies.begin(), replies.end(), [](const TurnChoice& choice) {
            return choice.family() == PrimaryFamily::Take;
        }),
        2, max_game_plies, catalog));
    ASSERT_EQ(answered.phase, DecisionPhase::Main);

    worker.begin_fast(observe_actor(answered), 4243, 1);
    const SearchResult quick = drive();
    ASSERT_TRUE(quick.reused_tree) << "a fast search inherits the full search's subtree";
    const std::uint64_t inherited = visit_sum(quick) - quick.completed_simulations;
    ASSERT_GT(inherited, 0U);
    EXPECT_EQ(quick.completed_simulations, inherited >= 8 ? 0U : 8U - inherited)
        << "inherited visits count toward the fast budget";
    EXPECT_EQ(
        std::accumulate(
            quick.noise_visit_counts.begin(), quick.noise_visit_counts.end(), std::uint64_t{0}),
        0U)
        << "a fast search has no root noise";

    worker.begin(observe_actor(answered), 4244, 1);
    EXPECT_EQ(visit_sum(drive()), 64U) << "the next full search tops the tree up to its budget";
}

TEST(SearchTest, OpenEndedInvocationsStopResumeAndReRootAnywhere) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const Decision root = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210));
    const PuctSearchConfig config{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    SearchSession session(
        config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.2F),
        max_game_plies, catalog);

    SearchStop stopped;
    stopped.request();
    const SearchResult first = session.run_open_ended(observe_actor(root), 11, 0, stopped, 1000);
    EXPECT_EQ(first.completed_simulations, 1U) << "a MAIN root needs one visit";
    EXPECT_FALSE(first.reused_tree);

    const SearchStop running;
    const SearchResult resumed = session.run_open_ended(observe_actor(root), 11, 0, running, 200);
    EXPECT_TRUE(resumed.reused_tree) << "the same decision resumes its tree";
    EXPECT_EQ(visit_sum(resumed), 200U) << "the root-visit limit counts inherited visits";
    EXPECT_EQ(resumed.completed_simulations, 199U);

    const std::vector<TurnChoice> choices = decision_choices(root, max_game_plies, catalog);
    std::size_t other = choices.size();
    for (std::size_t row = 0; row < choices.size(); ++row) {
        if (row != selected_index(resumed) && resumed.visit_counts[row] != 0
            && choices[row].family() == PrimaryFamily::Take) {
            other = row;
            break;
        }
    }
    ASSERT_NE(other, choices.size()) << "a visited take was not selected";
    Decision answered = root;
    ASSERT_FALSE(play(answered, choices[other], 1, max_game_plies, catalog));
    const SearchResult reply = session.run_open_ended(observe_actor(answered), 12, 1, stopped, 1000);
    EXPECT_TRUE(reply.reused_tree) << "a pondered tree re-roots through an unselected choice";
    EXPECT_EQ(visit_sum(reply), resumed.visit_counts[other] - 1 + reply.completed_simulations)
        << "the observed node keeps the visits below its edge";
}

TEST(SearchTest, OpenEndedFreshTreeIgnoresEarlierInvocations) {
    using namespace cppsml;
    class MarketEvaluator final : public SearchEvaluator {
    public:
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            std::vector<SearchEvaluation> result;
            for (const SearchEvaluationInput& input : inputs) {
                std::uint32_t market = 0;
                for (const auto& card : input.view.state().market_card_ids) {
                    market = market * 31 + (card ? *card + 1U : 0U);
                }
                SearchEvaluation evaluation;
                evaluation.utility = zero_sum_utility(
                    input.view.state().current_player,
                    static_cast<float>(market % 9) * 0.1F - 0.4F);
                evaluation.policy_logits.assign(input.choices.size(), 0.0F);
                result.push_back(std::move(evaluation));
            }
            return result;
        }
        std::string identity() const override { return "market-evaluator-v1"; }
    };
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const Decision earlier = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210));
    const Decision fixed = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 4711));
    const PuctSearchConfig config{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    const SearchStop running;
    SearchSession retained(config, std::make_shared<MarketEvaluator>(), max_game_plies, catalog);
    retained.run_open_ended(observe_actor(earlier), 11, 0, running, 400);
    const SearchResult after = retained.run_open_ended(observe_actor(fixed), 12, 0, running, 400);
    ASSERT_FALSE(after.reused_tree) << "the fixed root is not in the earlier tree";
    SearchSession fresh(config, std::make_shared<MarketEvaluator>(), max_game_plies, catalog);
    const SearchResult alone = fresh.run_open_ended(observe_actor(fixed), 12, 0, running, 400);
    EXPECT_EQ(after.visit_counts, alone.visit_counts);
    EXPECT_EQ(after.root_value, alone.root_value);
}

TEST(SearchTest, OpenEndedCleanupRootStopsOnceItCanSelect) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    const auto cleanup_of = [&](const std::uint32_t max_game_plies) {
        State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5);
        PlayerState& actor = state.players[state.current_player];
        for (std::size_t color = 0; color < kGemColorCount; ++color) {
            actor.tokens[color] = 2;
            state.bank_tokens[color] = 2;
        }
        Decision decision = main_of(state);
        const std::vector<TurnChoice> mains =
            decision_choices(decision, max_game_plies, catalog);
        const auto reserve = std::find_if(
            mains.begin(), mains.end(), [](const TurnChoice& choice) {
                return choice.family() == PrimaryFamily::ReserveVisible;
            });
        EXPECT_FALSE(play(decision, *reserve, 7, max_game_plies, catalog));
        EXPECT_EQ(decision.phase, DecisionPhase::Cleanup);
        return decision;
    };
    PuctSearchConfig config{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    config.cleanup = PuctCleanupAllocation{4, 0};
    SearchStop stopped;
    stopped.request();

    const Decision decision = cleanup_of(160);
    const std::size_t count = decision_choices(decision, 160, catalog).size();
    ASSERT_GT(count, 1U);
    SearchSession session(
        config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.4F), 160, catalog);
    const SearchResult first = session.run_open_ended(observe_actor(decision), 21, 0, stopped, 100000);
    EXPECT_EQ(first.completed_simulations, count);
    for (const std::uint64_t visits : first.visit_counts) EXPECT_EQ(visits, 1U);
    const SearchResult resumed = session.run_open_ended(observe_actor(
        decision), 21, 0, SearchStop{}, static_cast<std::uint32_t>(3 * count));
    EXPECT_TRUE(resumed.reused_tree);
    for (const std::uint64_t visits : resumed.visit_counts) EXPECT_EQ(visits, 3U);

    SearchSession capped(
        config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.4F), 1, catalog);
    const SearchResult resolved = capped.run_open_ended(observe_actor(cleanup_of(1)), 21, 0, stopped, 100000);
    EXPECT_EQ(resolved.completed_simulations, 0U);
}

TEST(SearchTest, FixedInvocationCreditsExactlyTheInheritedVisits) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const auto concealing = [&](State state) {
        PlayerState& actor = state.players[state.current_player];
        const std::uint16_t card = state.unknown_card_ids.front();
        actor.reserves[0] = Reserve{catalog.card(card).tier, card, true};
        state.unknown_card_ids.erase(card);
        return state;
    };
    SearchStop stopped;
    stopped.request();

    State overfull = concealing(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5));
    PlayerState& actor = overfull.players[overfull.current_player];
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        actor.tokens[color] = 2;
        overfull.bank_tokens[color] = 2;
    }
    Decision cleanup = main_of(overfull);
    const std::vector<TurnChoice> mains = decision_choices(cleanup, max_game_plies, catalog);
    ASSERT_FALSE(play(
        cleanup,
        *std::find_if(mains.begin(), mains.end(), [](const TurnChoice& choice) {
            return choice.family() == PrimaryFamily::ReserveVisible;
        }),
        7, max_game_plies, catalog));
    ASSERT_EQ(cleanup.phase, DecisionPhase::Cleanup);
    PuctSearchConfig allocation{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    allocation.cleanup = PuctCleanupAllocation{4, 0};
    allocation.model_simulations = 6;
    SearchSession allocating(
        allocation, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.4F),
        max_game_plies, catalog);
    const SearchResult seeded =
        allocating.run_open_ended(observe_actor(cleanup), 21, 0, stopped, 100000);
    const std::size_t count = seeded.visit_counts.size();
    ASSERT_EQ(visit_sum(seeded), count) << "a pre-stopped CLEANUP root visits each choice once";
    const SearchResult topped = allocating.run(observe_actor(cleanup), 22, 0);
    EXPECT_TRUE(topped.reused_tree);
    EXPECT_EQ(topped.completed_simulations, 3 * count);
    for (const std::uint64_t visits : topped.visit_counts) EXPECT_EQ(visits, 4U);
    EXPECT_EQ(topped.model_simulations, 6U);

    const Decision main = main_of(concealing(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210)));
    PuctSearchConfig puct{64, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    puct.model_simulations = 16;
    SearchSession pondering(
        puct, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.2F), max_game_plies,
        catalog);
    pondering.run_open_ended(observe_actor(main), 11, 0, SearchStop{}, 200);
    const SearchResult spent = pondering.run(observe_actor(main), 12, 0);
    EXPECT_TRUE(spent.reused_tree);
    EXPECT_EQ(spent.completed_simulations, 0U);
    EXPECT_EQ(visit_sum(spent), 200U);
    EXPECT_EQ(spent.model_simulations, 16U);
}

TEST(SearchTest, OpenEndedInvocationsRequireNoiseFreeReusingPuct) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const Decision root = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 3));
    const SearchStop stop;
    const auto rejects = [&](const SearchConfig& config) {
        SearchSession session(
            config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.0F),
            max_game_plies, catalog);
        EXPECT_THROW(session.run_open_ended(observe_actor(root), 1, 0, stop, 10), std::invalid_argument);
    };
    rejects(PuctSearchConfig{8, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, false});
    rejects(PuctSearchConfig{
        8, 1.5, 0.0, PuctRootNoise{0.3, 0.25}, PuctMoveSelection{0.0, {}}, true});
    rejects(GumbelSearchConfig{8, 4, 1.0, true});
}

TEST(SearchTest, DecisiveRootTakesTheImmediateWin) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const std::vector<State> states{
        closer_can_score(catalog, max_game_plies).first,
        closer_can_score(catalog, max_game_plies, 6).first,
    };
    const std::vector<SearchConfig> configs{
        PuctSearchConfig{16, 1.5, 0.25, PuctRootNoise{0.3, 0.25},
                         PuctMoveSelection{1.0, {}}, false},
        GumbelSearchConfig{16, 4, 1.0, false},
    };
    for (const State& state : states) {
        for (const SearchConfig& config : configs) {
            SearchSession session(
                config,
                std::make_shared<FakeEvaluator>(PrimaryFamily::Take, -0.5F, true, -1000.0F),
                max_game_plies,
                catalog);
            const SearchResult result = session.run(observe_actor(main_of(state)), 77, 0);
            const std::string label = result.algorithm_contract
                + (state.endgame_triggered ? " tie-break" : " prestige");
            EXPECT_EQ(main_value(main_of(state), result.selected_choice, max_game_plies, catalog),
                      std::optional<double>(1.0))
                << label << " selects the immediate win";
            const std::size_t selected = selected_index(result);
            EXPECT_EQ(result.policy_target[selected], 1.0) << label;
            EXPECT_EQ(result.visit_counts[selected], 16U) << label;
            EXPECT_EQ(visit_sum(result), 16U) << label;
            EXPECT_EQ(result.root_value, 1.0F) << label;
            EXPECT_EQ(result.root_evaluator_value, -0.5F) << label << " keeps the raw value";
            for (const std::uint64_t count : result.noise_visit_counts) {
                EXPECT_EQ(count, 0U) << label << " visits are never noise-attributed";
            }
        }
    }
}

TEST(SearchTest, ResolvedRootTargetsEveryOptimalCandidate) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    // `tier`: choices attaining the value; 0 means all.
    struct Case {
        std::string label;
        State state;
        std::uint32_t max_game_plies;
        double value;
        std::size_t tier;
    };
    const std::vector<Case> cases{
        {"several wins", closer_can_score_twice(catalog, 160), 160, 1.0, 2},
        {"lost final", closer_can_score(catalog, 160, 0).first, 160, -1.0, 0},
        {"cap draw", starter_can_close(catalog, 3).first, 3, 0.0, 0},
        {"win at cap", closer_can_score(catalog, 2).first, 2, 1.0, 1},
    };
    const std::vector<SearchConfig> configs{
        PuctSearchConfig{16, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false},
        GumbelSearchConfig{16, 4, 1.0, false},
    };
    for (const Case& fixture : cases) {
        const Decision root = main_of(fixture.state);
        const std::vector<TurnChoice> choices =
            decision_choices(root, fixture.max_game_plies, catalog);
        std::vector<bool> optimal;
        for (const TurnChoice& choice : choices) {
            optimal.push_back(
                main_value(root, choice, fixture.max_game_plies, catalog)
                == std::optional<double>(fixture.value));
        }
        const auto tier = static_cast<std::size_t>(std::count(optimal.begin(), optimal.end(), true));
        ASSERT_EQ(tier, fixture.tier ? fixture.tier : optimal.size()) << fixture.label;
        for (const SearchConfig& config : configs) {
            SearchSession session(
                config,
                std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.9F),
                fixture.max_game_plies,
                catalog);
            const SearchResult result = session.run(observe_actor(root), 83, 0);
            const std::string label = fixture.label + " " + result.algorithm_contract;
            EXPECT_EQ(result.root_value, static_cast<float>(fixture.value)) << label;
            EXPECT_TRUE(optimal[selected_index(result)]) << label;
            for (std::size_t row = 0; row < optimal.size(); ++row) {
                EXPECT_DOUBLE_EQ(result.policy_target[row], optimal[row] ? 1.0 / tier : 0.0)
                    << label << " row " << row;
            }
        }
    }
}

TEST(SearchTest, FinalReplyIsExactBelowTheRoot) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const auto [state, card] = starter_can_close(catalog, max_game_plies);
    const std::vector<SearchConfig> configs{
        PuctSearchConfig{32, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false},
        GumbelSearchConfig{32, 16, 1.0, false},
    };
    for (const SearchConfig& config : configs) {
        SearchSession session(
            config,
            std::make_shared<FakeEvaluator>(PrimaryFamily::BuyVisible, 0.9F),
            max_game_plies,
            catalog);
        const SearchResult result = session.run(observe_actor(main_of(state)), 81, 0);
        const std::vector<TurnChoice> choices =
            decision_choices(main_of(state), max_game_plies, catalog);
        bool visited = false;
        for (std::size_t row = 0; row < choices.size(); ++row) {
            if (choices[row].family() != PrimaryFamily::BuyVisible
                || choices[row].target_card_id() != card) continue;
            ASSERT_TRUE(result.mean_action_values[row]) << result.algorithm_contract;
            EXPECT_EQ(*result.mean_action_values[row], 1.0) << result.algorithm_contract;
            visited = true;
        }
        EXPECT_TRUE(visited) << result.algorithm_contract << " visits the closing buy";
        EXPECT_EQ(result.selected_choice.target_card_id(), card)
            << result.algorithm_contract;
    }
}

TEST(SearchTest, OpponentImmediateWinIsExactBelowTheRoot) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const State state = closer_threatens_win(catalog, max_game_plies);
    for (const PrimaryFamily preferred :
         {PrimaryFamily::Take, PrimaryFamily::ReserveVisible}) {
        auto evaluator = std::make_shared<FakeEvaluator>(preferred, -0.9F);
        SearchSession session(
            PuctSearchConfig{32, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false},
            evaluator,
            max_game_plies,
            catalog);
        for (const char* expansion : {"evaluated", "memoized"}) {
            const std::size_t evaluations = evaluator->seen.size();
            const SearchResult result = session.run(observe_actor(main_of(state)), 78, 0);
            ASSERT_TRUE(result.selected_choice.family() == preferred)
                << "the preferred family is visited";
            for (const auto& value : result.mean_action_values) {
                if (value) {
                    EXPECT_EQ(*value, -1.0) << expansion << " reply meets the winning buy";
                }
            }
            EXPECT_EQ(result.root_value, -1.0F) << expansion;
            if (std::string_view(expansion) == "memoized") {
                EXPECT_EQ(evaluator->seen.size(), evaluations)
                    << "every node comes from the memo";
            }
        }
        for (const Decision& seen : evaluator->seen) {
            EXPECT_EQ(seen.state.current_player, state.current_player)
                << "the closer's decisive replies need no evaluation";
        }
    }
}

TEST(SearchTest, ReusedResolvedRootIsEvaluatedBeforeItsSearch) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const State state = closer_threatens_win(catalog, max_game_plies);
    for (const bool clocked : {false, true}) {
        auto evaluator = std::make_shared<FakeEvaluator>(PrimaryFamily::Take, -0.9F);
        SearchSession session(
            PuctSearchConfig{32, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, true},
            evaluator,
            max_game_plies,
            catalog);
        Decision decision = main_of(state);
        const SearchResult first = session.run(observe_actor(decision), 78, 0);
        ASSERT_EQ(first.selected_choice.family(), PrimaryFamily::Take);
        ASSERT_FALSE(play(decision, first.selected_choice, 78, max_game_plies, catalog));
        ASSERT_NE(decision.state.current_player, state.current_player) << "the closer replies";
        const std::size_t evaluations = evaluator->seen.size();
        GameClock clock({ClockKind::Bank, {3'000, 3'000}});
        clock.run(decision.state.current_player, decision.state.game_ply, 0.0);
        TurnTimer timer(TimeAllocation{}, clock, 0.0, SimulatedTime{1.0, 2.0, 3.0});
        const SearchStop running;
        const SearchResult reply = clocked
            ? session.run_open_ended(observe_actor(decision), 79, 1, running, 64, &timer)
            : session.run(observe_actor(decision), 79, 1);
        if (clocked) {
            EXPECT_EQ(timer.end(), TurnTimerEnd::Resolved);
            EXPECT_EQ(reply.completed_simulations, 0U);
            EXPECT_DOUBLE_EQ(timer.elapsed_ms(), 5.0);
        }
        EXPECT_TRUE(reply.reused_tree);
        ASSERT_EQ(evaluator->seen.size(), evaluations + 1) << "only the inherited root is evaluated";
        EXPECT_EQ(evaluator->seen.back(), observe_actor(decision).decision());
        ASSERT_EQ(reply.root_priors.size(), reply.candidate_keys.size());
        EXPECT_NEAR(std::accumulate(reply.root_priors.begin(), reply.root_priors.end(), 0.0), 1.0, 1e-6);
        EXPECT_EQ(reply.root_evaluator_value, -0.9F);
        EXPECT_EQ(reply.root_value, 1.0F);
        EXPECT_EQ(reply.selected_choice.family(), PrimaryFamily::BuyReserved);
    }
}

TEST(SearchTest, ExternallyDrivenSearchEqualsTheSynchronousSession) {
    using namespace cppsml;
    constexpr std::uint32_t max_game_plies = 160;
    const SearchConfig config = PuctSearchConfig{
        8, 0.75, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true,
        PuctCleanupAllocation{4, 0}};
    const auto logits = [](const std::span<const float> candidate_tokens) {
        std::vector<float> out;
        for (std::size_t row = 0; row < candidate_tokens.size() / kEatCandidateWidth; ++row) {
            float score = 0.0F;
            for (std::size_t column = 0; column < kEatCandidateWidth; ++column) {
                score += candidate_tokens[row * kEatCandidateWidth + column]
                    * static_cast<float>(column % 4) * 0.3F;
            }
            out.push_back(score);
        }
        return out;
    };
    const auto wdl = [](const std::span<const float> entity_tokens) {
        const float total = std::accumulate(entity_tokens.begin(), entity_tokens.end(), 0.0F);
        return std::array<float, 3>{0.0F, 0.0F, std::fmod(total, 3.0F) - 1.5F};
    };

    class SyncEvaluator final : public SearchEvaluator {
    public:
        SyncEvaluator(Catalog catalog, decltype(logits) l, decltype(wdl) w)
            : catalog_(std::move(catalog)), logits_(l), wdl_(w) {}
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            std::vector<SearchEvaluation> out;
            for (const SearchEvaluationInput& input : inputs) {
                extract_eat_features(input.view, input.choices, max_game_plies, catalog_, row_);
                std::vector<float> candidates;
                for (const auto& tokens : row_.candidate_action_tokens) {
                    candidates.insert(candidates.end(), tokens.begin(), tokens.end());
                }
                std::vector<float> entities;
                for (const auto& tokens : row_.entity_tokens) {
                    entities.insert(entities.end(), tokens.begin(), tokens.end());
                }
                out.push_back({
                    logits_(candidates),
                    zero_sum_utility(
                        input.view.state().current_player, wdl_scalar(wdl_(entities)))});
            }
            return out;
        }
        std::string identity() const override { return "sync-evaluator-v1"; }

    private:
        Catalog catalog_;
        decltype(logits) logits_;
        decltype(wdl) wdl_;
        EatFeatureRow row_;
    };

    for (const std::uint32_t leaf_batch : {1U, 8U}) {
        SCOPED_TRACE(leaf_batch);
        SearchSession session(
            config, std::make_shared<SyncEvaluator>(load_catalog(), logits, wdl), max_game_plies,
            load_catalog(), leaf_batch);
        TurnSearchDriver driver(load_catalog(), max_game_plies, 0, config, std::nullopt, leaf_batch);
        EatExternalBatch batch;
        const Catalog catalog = load_catalog();
        TurnEpisode episode(catalog, kPlayerCount, max_game_plies, 21, 22);
        for (int decision = 0; decision < 6 && !episode.is_terminal(); ++decision) {
            const TurnSearchRoot root = turn_search_root(episode);
            for (const std::uint32_t limit : {48U, 64U}) {
                const SearchStop never;
                const SearchResult expected = session.run_open_ended(
                    observe_actor(root.decision), root.decision_seed, root.turn_ordinal, never,
                    limit);
                driver.begin(root, limit);
                while (driver.running()) {
                    batch.pack(driver.pending(), catalog);
                    ASSERT_LE(batch.batch_size, leaf_batch);
                    const std::size_t width = batch.candidate_width;
                    const std::span<const float> candidates(batch.candidate_action_tokens);
                    const std::span<const float> entities(batch.entity_tokens);
                    std::vector<float> policy;
                    std::vector<float> values;
                    for (std::size_t row = 0; row < batch.batch_size; ++row) {
                        const std::vector<float> scores = logits(candidates.subspan(
                            row * width * kEatCandidateWidth, width * kEatCandidateWidth));
                        for (std::size_t action = 0; action < width; ++action) {
                            // Padded candidates are never read: a NaN there would fail.
                            policy.push_back(batch.action_masks[row * width + action]
                                ? scores[action] : std::numeric_limits<float>::quiet_NaN());
                        }
                        const std::array<float, 3> value = wdl(entities.subspan(
                            row * kEatEntityCount * kEatEntityWidth,
                            kEatEntityCount * kEatEntityWidth));
                        values.insert(values.end(), value.begin(), value.end());
                    }
                    driver.supply(batch.decode(driver.pending(), PolicyLaw::Leaf, policy, values));
                }
                const TurnSearchReport actual = driver.report();
                EXPECT_EQ(root.choices[actual.selected_index], expected.selected_choice);
                ASSERT_EQ(root.choices.size(), expected.candidate_keys.size());
                for (std::size_t index = 0; index < root.choices.size(); ++index) {
                    EXPECT_EQ(splendor::choice_key(root.choices[index]), expected.candidate_keys[index]);
                }
                EXPECT_EQ(actual.visit_counts, expected.visit_counts);
                EXPECT_EQ(actual.mean_action_values, expected.mean_action_values);
                EXPECT_EQ(actual.root_value, expected.root_value);
                EXPECT_EQ(actual.completed_simulations, expected.completed_simulations);
                EXPECT_EQ(actual.reused_tree, expected.reused_tree);
            }
            episode.select(driver.report().selected_index);
        }
    }
}

TEST(SearchTest, DeferredPriorsPromoteTheSelectedLeafToRoot) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    State state = initial_state(catalog, kPlayerCount, max_game_plies, 2468);
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        const auto held = static_cast<std::uint8_t>(color == 0 ? 3 : 2);
        state.players[state.current_player].tokens[color] = held;
        state.bank_tokens[color] -= held;
    }
    const Decision cleanup{state, DecisionPhase::Cleanup};
    for (const SearchConfig& config : {
             SearchConfig{PuctSearchConfig{1, 1.25, 0.2, std::nullopt, {0.0, {}}, true}},
             SearchConfig{GumbelSearchConfig{1, 1, 1.0, true}}}) {
        SCOPED_TRACE(std::holds_alternative<PuctSearchConfig>(config) ? "puct" : "gumbel");
        auto eager = std::make_shared<SplitEvaluator>(false);
        auto deferred = std::make_shared<SplitEvaluator>(true);
        SearchSession joint(config, eager, max_game_plies, catalog);
        SearchSession split(config, deferred, max_game_plies, catalog);
        const SearchResult first = joint.run(observe_actor(cleanup), 31, 0);
        expect_same_search(split.run(observe_actor(cleanup), 31, 0), first);
        ASSERT_EQ(deferred->utility_rows, 2U);  // root and selected leaf
        ASSERT_EQ(deferred->policy_rows, 1U);   // root only
        Decision next = cleanup;
        ASSERT_FALSE(play(next, first.selected_choice, 77, max_game_plies, catalog));
        const SearchResult expected = joint.run(observe_actor(next), 32, 1);
        const SearchResult actual = split.run(observe_actor(next), 32, 1);
        EXPECT_TRUE(expected.reused_tree);
        expect_same_search(actual, expected);
        EXPECT_EQ(deferred->utility_rows, 3U);  // new leaf, not the inherited root
        EXPECT_EQ(deferred->policy_rows, 2U);
    }
}

TEST(SearchTest, DeferredPriorsLeaveTheSearchUnchanged) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;

    State initial = initial_state(catalog, kPlayerCount, max_game_plies, 2468);
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        const std::uint16_t card = initial.unknown_card_ids[seat];
        initial.players[seat].reserves[0] = Reserve{catalog.card(card).tier, card, true};
    }
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        initial.unknown_card_ids.erase(*initial.players[seat].reserves[0]->card_id);
    }
    PuctSearchConfig puct{
        48, 1.25, 0.2, PuctRootNoise{0.3, 0.25}, PuctMoveSelection{0.0, {}}, true,
        PuctCleanupAllocation{2, 8}, 16};
    puct.prior_temperature = 1.4;
    PuctSearchConfig open_ended{48, 1.25, 0.2, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    open_ended.model_simulations = 16;
    GumbelSearchConfig gumbel{48, 8, 1.0, true};
    gumbel.model_simulations = 16;
    struct Case {
        SearchConfig config;
        std::uint32_t leaf_batch;
    };
    for (const auto& [config, leaf_batch] :
         {Case{puct, 1}, Case{puct, 8}, Case{open_ended, 1}, Case{open_ended, 8}, Case{gumbel, 1}}) {
        const bool open = std::holds_alternative<PuctSearchConfig>(config)
            && !std::get<PuctSearchConfig>(config).root_noise;
        SCOPED_TRACE(std::holds_alternative<PuctSearchConfig>(config) ? (open ? "open" : "puct") : "gumbel");
        SCOPED_TRACE(leaf_batch);
        auto joint = std::make_shared<SplitEvaluator>(false);
        auto deferring = std::make_shared<SplitEvaluator>(true);
        std::vector<SearchSession> joint_sessions, deferring_sessions;
        for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
            joint_sessions.emplace_back(config, joint, max_game_plies, catalog, leaf_batch);
            deferring_sessions.emplace_back(config, deferring, max_game_plies, catalog, leaf_batch);
        }
        const auto search = [&](SearchSession& session, const PlayerView& root,
                                const std::uint64_t seed, const std::uint32_t turn) {
            const SearchStop never;
            return open ? session.run_open_ended(root, seed, turn, never, 64)
                        : session.run(root, seed, turn);
        };
        Decision decision{initial, DecisionPhase::Main};
        std::size_t searched = 0, modelled = 0;
        for (std::uint32_t step = 0; step < 40; ++step) {
            const std::vector<TurnChoice> choices = decision_choices(decision, max_game_plies, catalog);
            TurnChoice choice = choices.front();
            if (choices.size() > 1) {
                SCOPED_TRACE(step);
                const PlayerView root = observe_actor(decision);
                const std::uint8_t seat = decision.state.current_player;
                const std::uint32_t turn = decision.state.game_ply;
                const SearchResult expected = search(joint_sessions[seat], root, 31 + step, turn);
                const SearchResult actual = search(deferring_sessions[seat], root, 31 + step, turn);
                expect_same_search(actual, expected);
                choice = expected.selected_choice;
                ++searched;
                modelled += expected.model_simulations != 0 ? 1 : 0;
            }
            if (play(decision, choice, 77 + step, max_game_plies, catalog)) break;
        }
        EXPECT_GE(searched, 20U);
        EXPECT_GE(modelled, 10U);
        EXPECT_EQ(joint->policy_rows, joint->utility_rows);
        EXPECT_LT(2 * deferring->policy_rows, deferring->utility_rows)
            << "most expanded entries are never descended through";
    }
}

TEST(SearchTest, SearchDependsOnTheRootViewAlone) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    State left = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 777);
    const std::uint8_t actor = left.current_player;
    const std::uint8_t other = static_cast<std::uint8_t>(1 - actor);
    const std::uint16_t first = left.unknown_card_ids[0];
    const std::uint16_t second = *std::find_if(
        std::next(left.unknown_card_ids.begin()), left.unknown_card_ids.end(),
        [&](const std::uint16_t card) { return catalog.card(card).tier == catalog.card(first).tier; });
    State right = left;
    left.players[other].reserves[0] = Reserve{catalog.card(first).tier, first, true};
    left.unknown_card_ids.erase(first);
    right.players[other].reserves[0] = Reserve{catalog.card(second).tier, second, true};
    right.unknown_card_ids.erase(second);
    PuctSearchConfig config{96, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false};
    config.model_simulations = 48;

    const auto search = [&](const State& world, const std::uint8_t seat) {
        SearchSession session(
            config, std::make_shared<FeatureEvaluator>(max_game_plies, catalog), max_game_plies,
            catalog);
        return session.run(observe(Decision{world, DecisionPhase::Main}, seat), 4242, 0);
    };
    const SearchResult from_left = search(left, actor);
    const SearchResult from_right = search(right, actor);
    EXPECT_EQ(from_left.candidate_keys, from_right.candidate_keys);
    EXPECT_EQ(from_left.visit_counts, from_right.visit_counts);
    EXPECT_EQ(from_left.mean_action_values, from_right.mean_action_values);
    EXPECT_EQ(from_left.root_priors, from_right.root_priors);
    EXPECT_EQ(from_left.root_value, from_right.root_value);
    EXPECT_EQ(from_left.selected_choice, from_right.selected_choice);
    EXPECT_EQ(from_left.model_simulations, 0U) << "the root seat conceals nothing";

    State alt = left;
    alt.players[other].reserves[0] = Reserve{catalog.card(second).tier, second, true};
    alt.unknown_card_ids.erase(second);
    alt.unknown_card_ids.insert(first);
    State turn_left = left;
    State turn_alt = alt;
    for (State* turn : {&turn_left, &turn_alt}) {
        turn->current_player = other;
        turn->game_ply = 1;
    }
    EXPECT_NE(observe(turn_left, other), observe(turn_alt, other));
    EXPECT_EQ(observe(turn_left, actor), observe(turn_alt, actor));
    const SearchResult own_left = search(turn_left, other);
    EXPECT_EQ(own_left.completed_simulations, 96U);
    EXPECT_EQ(own_left.model_simulations, 48U);
}

TEST(SearchTest, OtherSeatsNeverActOnTheRootsConcealedCard) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const State initial = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 4321);
    const std::uint8_t root = initial.current_player;
    const std::uint8_t other = next_seat(initial, root);
    // Opposite id parity, so the leaked term differs.
    std::vector<std::uint16_t> tier_three;
    for (const std::uint16_t id : initial.unknown_card_ids) {
        if (catalog.card(id).tier == 3) tier_three.push_back(id);
    }
    const std::uint16_t odd = *std::find_if(
        tier_three.begin(), tier_three.end(), [](const std::uint16_t id) { return id % 2 == 1; });
    const std::uint16_t even = *std::find_if(
        tier_three.begin(), tier_three.end(), [](const std::uint16_t id) { return id % 2 == 0; });
    const auto holding = [&](const std::uint16_t card) {
        State state = initial;
        state.players[root].reserves[0] = Reserve{3, card, true};
        state.unknown_card_ids.erase(card);
        return Decision{state, DecisionPhase::Main};
    };

    class CardLeakEvaluator final : public SearchEvaluator {
    public:
        explicit CardLeakEvaluator(const std::uint8_t root) : root_(root) {}
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            std::vector<SearchEvaluation> out;
            for (const SearchEvaluationInput& input : inputs) {
                const State& state = input.view.state();
                const auto& own = state.players[root_].tokens;
                const auto& theirs = state.players[next_seat(state, root_)].tokens;
                SearchEvaluation evaluation;
                evaluation.utility[root_] = 0.05F * (own[0] + own[3] - own[1] - own[4]);
                evaluation.utility[next_seat(state, root_)] =
                    0.05F * (theirs[2] + theirs[4] - theirs[0] - theirs[1]);
                if (state.current_player == root_) {
                    for (const auto& reserve : state.players[root_].reserves) {
                        if (reserve && reserve->concealed && reserve->card_id) {
                            evaluation.utility[next_seat(state, root_)] +=
                                *reserve->card_id % 2 == 1 ? 0.5F : -0.5F;
                        }
                    }
                }
                for (const TurnChoice& choice : input.choices) {
                    evaluation.policy_logits.push_back(
                        choice.is_cleanup()
                                || choice.family() == PrimaryFamily::Take
                            ? 0.0F
                            : -30.0F);
                }
                out.push_back(std::move(evaluation));
            }
            return out;
        }
        std::string identity() const override { return "card-leak-evaluator-v1"; }

    private:
        std::uint8_t root_;
    };

    const auto expect_same = [](const SearchResult& left, const SearchResult& right) {
        EXPECT_EQ(left.candidate_keys, right.candidate_keys);
        EXPECT_EQ(left.visit_counts, right.visit_counts);
        EXPECT_EQ(left.mean_action_values, right.mean_action_values);
        EXPECT_EQ(left.root_value, right.root_value);
        EXPECT_EQ(left.selected_choice, right.selected_choice);
    };
    PuctSearchConfig puct{96, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    PuctSearchConfig modelled_puct = puct;
    modelled_puct.model_simulations = 96;
    GumbelSearchConfig gumbel{64, 8, 1.0, true};
    gumbel.model_simulations = 64;
    for (const std::uint32_t leaf_batch : {1U, 8U}) {
        for (const SearchConfig& config : {SearchConfig{puct}, SearchConfig{modelled_puct},
                                           SearchConfig{gumbel}}) {
            const std::uint32_t model_simulations =
                std::visit([](const auto& value) { return value.model_simulations; }, config);
            SCOPED_TRACE(model_simulations);
            SCOPED_TRACE(leaf_batch);
            const auto search = [&](const Decision& decision) {
                SearchSession session(
                    config, std::make_shared<CardLeakEvaluator>(root), max_game_plies, catalog,
                    leaf_batch);
                const SearchResult own = session.run(observe(decision, root), 9090, 0);
                TurnStep reply = resolve_main(
                    apply_main(decision, own.selected_choice, max_game_plies, catalog),
                    std::nullopt, max_game_plies, catalog);
                return std::pair{own, session.run(observe_actor(reply.decision), 9191, 1)};
            };
            const Decision with_odd = holding(odd);
            const Decision with_even = holding(even);
            ASSERT_EQ(observe(with_odd, other), observe(with_even, other));
            const auto [own_odd, reply_odd] = search(with_odd);
            const auto [own_even, reply_even] = search(with_even);
            EXPECT_EQ(own_odd.model_simulations, model_simulations);
            expect_same(own_odd, own_even);
            expect_same(reply_odd, reply_even);
        }
    }
}

TEST(SearchTest, WorldValuedLeavesShowTheRootsCardToValuesNeverToPriors) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const State initial = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 4321);
    const std::uint8_t root = initial.current_player;
    std::vector<std::uint16_t> tier_three;
    for (const std::uint16_t id : initial.unknown_card_ids) {
        if (catalog.card(id).tier == 3) tier_three.push_back(id);
    }
    const std::uint16_t odd = *std::find_if(
        tier_three.begin(), tier_three.end(), [](const std::uint16_t id) { return id % 2 == 1; });
    const std::uint16_t even = *std::find_if(
        tier_three.begin(), tier_three.end(), [](const std::uint16_t id) { return id % 2 == 0; });
    const auto holding = [&](const std::uint16_t card) {
        State state = initial;
        state.players[root].reserves[0] = Reserve{3, card, true};
        state.unknown_card_ids.erase(card);
        return Decision{state, DecisionPhase::Main};
    };

    class WorldEvaluator final : public SearchEvaluator {
    public:
        WorldEvaluator(const std::uint8_t root, bool state_only) : root_(root), state_only_(state_only) {}
        bool state_only_value() const noexcept override { return state_only_; }
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            std::vector<SearchEvaluation> out;
            for (const SearchEvaluationInput& input : inputs) {
                const State& state = input.view.state();
                const auto& reserve = state.players[root_].reserves[0];
                const bool named = reserve && reserve->concealed && reserve->card_id;
                SearchEvaluation evaluation;
                if (named) evaluation.utility[root_] = *reserve->card_id % 2 == 1 ? 0.5F : -0.5F;
                evaluation.utility[next_seat(state, root_)] = -evaluation.utility[root_];
                if (state.current_player != root_) {
                    if (input.need == EvaluationNeed::Policy) {
                        ++other_priors;
                        other_priors_named += named;
                    } else if (named) {
                        ++other_values_named;
                        paired += std::any_of(inputs.begin(), inputs.end(), [&](const auto& row) {
                            return &row.choices == &input.choices
                                && !row.view.state().players[root_].reserves[0]->card_id;
                        });
                    }
                }
                if (!state_only_ || input.need != EvaluationNeed::Utility) {
                    for (const TurnChoice& choice : input.choices) {
                        // World logits deliberately disagree with actor logits.
                        const bool take = choice.is_cleanup()
                            || choice.family() == PrimaryFamily::Take;
                        evaluation.policy_logits.push_back(take != (named && state.current_player != root_)
                            ? 0.0F : -30.0F);
                    }
                }
                out.push_back(std::move(evaluation));
            }
            return out;
        }
        std::string identity() const override { return "world-evaluator-v1"; }

        std::size_t other_values_named{};
        std::size_t other_priors{};
        std::size_t other_priors_named{};
        std::size_t paired{};

    private:
        std::uint8_t root_;
        bool state_only_;
    };

    PuctSearchConfig plain{96, 1.5, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    PuctSearchConfig world = plain;
    world.world_leaves = WorldLeaves::Own;
    const auto play = [&](const Decision& decision, auto run, auto evaluator) {
        const SearchResult own = run(observe(decision, root), 9090, 0);
        TurnStep reply = resolve_main(
            apply_main(decision, own.selected_choice, max_game_plies, catalog),
            std::nullopt, max_game_plies, catalog);
        return std::tuple{own, run(observe_actor(reply.decision), 9191, 1), evaluator};
    };
    const auto search = [&](const PuctSearchConfig& config, const Decision& decision,
                            const std::uint32_t batch = 1, const bool state_only = false) {
        auto evaluator = std::make_shared<WorldEvaluator>(root, state_only);
        SearchSession session(config, evaluator, max_game_plies, catalog, batch);
        return play(decision, [&](const PlayerView& view, auto seed, auto turn) {
            return session.run(view, seed, turn);
        }, evaluator);
    };
    const auto [plain_own, plain_reply, plain_evaluator] = search(plain, holding(odd));
    EXPECT_EQ(plain_evaluator->other_values_named, 0U);
    EXPECT_EQ(plain_evaluator->other_priors, 0U) << "an eager evaluator's logits serve as the priors";

    const auto [odd_own, odd_reply, odd_evaluator] = search(world, holding(odd));
    const auto [even_own, even_reply, even_evaluator] = search(world, holding(even));
    EXPECT_GT(odd_evaluator->other_values_named, 0U);
    EXPECT_GT(odd_evaluator->paired, 0U) << "world value and actor policy travel in the same call";
    EXPECT_EQ(odd_evaluator->other_priors, 0U) << "a revisit consumes the cached actor policy";
    EXPECT_EQ(odd_evaluator->other_priors_named, 0U);
    EXPECT_FLOAT_EQ(odd_own.root_value, 0.5F);
    EXPECT_FLOAT_EQ(even_own.root_value, -0.5F);
    EXPECT_LT(plain_own.root_value, 0.5F) << "the other seat's leaves forget the card without it";
    EXPECT_EQ(odd_reply.visit_counts, even_reply.visit_counts);
    EXPECT_EQ(odd_reply.mean_action_values, even_reply.mean_action_values);
    EXPECT_EQ(odd_reply.root_value, even_reply.root_value);
    EXPECT_EQ(odd_reply.selected_choice, even_reply.selected_choice);

    world.model_simulations = 0;
    const auto [joint, joint_reply, eager] = search(world, holding(odd), 16);
    const auto [lazy, lazy_reply, deferred] = search(world, holding(odd), 16, true);
    expect_same_search(joint, lazy);
    expect_same_search(joint_reply, lazy_reply);
    EXPECT_GT(eager->paired, 0U);
    EXPECT_EQ(deferred->paired, 0U);

    // A joint evaluator can also batch only demanded actor rows. Neither its tempting world
    // logits nor an extra suspend on first revisit may change the search or its evidence.
    auto demand = std::make_shared<WorldEvaluator>(root, false);
    SearchWorker worker(world, max_game_plies, catalog, SearchUse::FullResult,
                        {.leaf_batch = 16, .defer_world_policy = true});
    const auto [own, reply, measured] = play(holding(odd), [&](const PlayerView& view, auto seed, auto turn) {
        worker.begin(view, seed, turn);
        while (!worker.pending().empty()) {
            auto values = demand->evaluate(worker.pending());
            worker.supply(values);
        }
        return worker.take_result();
    }, demand);
    expect_same_search(own, joint);
    expect_same_search(reply, joint_reply);
    EXPECT_EQ(measured->paired, 0U);
    EXPECT_GT(measured->other_priors, 0U);
    EXPECT_EQ(measured->other_priors_named, 0U);
}

TEST(SearchTest, WorldCalibrationChangesOnlyTheWorldLeafBackup) {
    using namespace cppsml;
    constexpr unsigned cap = 160;
    const auto catalog = load_catalog();
    const State initial = initial_state(catalog, kPlayerCount, cap, 4321);
    State hiding = initial;
    const auto card = hiding.unknown_card_ids.front();
    hiding.players[hiding.current_player].reserves[0] = Reserve{catalog.card(card).tier, card, true};
    hiding.unknown_card_ids.erase(card);
    PuctSearchConfig config{1, 1.5, 0, {}, {0, {}}, false};
    config.world_leaves = WorldLeaves::Own;
    const auto run = [&](const State& state, float actor_value) {
        auto evaluator = std::make_shared<FakeEvaluator>(PrimaryFamily::Take, actor_value);
        SearchSession session(config, evaluator, cap, catalog);
        const auto root = observe_actor(main_of(state));
        const auto fresh = session.run(root, 9090, 0);
        // No tree reuse: the same backed-up values must also follow from raw memo hits.
        const auto rows = evaluator->seen.size();
        expect_same_search(fresh, session.run(root, 9090, 0));
        EXPECT_EQ(evaluator->seen.size(), rows);
        return fresh;
    };
    config.simulation_budget = 16;
    const auto uncalibrated = run(hiding, 1.0F);
    config.world_leaf_calibration = WorldLeafCalibration{};
    expect_same_search(uncalibrated, run(hiding, 1.0F));

    // One TAKE: the sole backed-up utility is the negative of the other seat's value.
    config.simulation_budget = 1;
    config.world_leaf_calibration = WorldLeafCalibration{1.0, -0.5};
    for (const float u : {-1.0F, -0.5F, 0.0F, 0.5F, 1.0F}) {
        const auto world = run(hiding, u);
        const double s = std::clamp((1.0 + u) / 2.0, 1e-6, 1.0 - 1e-6);
        const double expected = 1.0 - 2.0 / (1.0 + std::exp(0.5) * (1.0 - s) / s);
        ASSERT_EQ(visit_sum(world), 1U);
        EXPECT_NEAR(*world.mean_action_values[selected_index(world)], expected, 1e-12);
        EXPECT_FLOAT_EQ(world.root_value, static_cast<float>(expected));
        EXPECT_FLOAT_EQ(world.root_evaluator_value, u);
        EXPECT_FLOAT_EQ(run(initial, u).root_value, -u);
    }
}

TEST(SearchTest, CachedPriorResumesBeforeFirstLeafRequest) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr unsigned cap = 160;
    State state = initial_state(catalog, kPlayerCount, cap, 2468);
    auto& player = state.players[state.current_player];
    const auto card = state.unknown_card_ids.front();
    player.reserves[0] = Reserve{catalog.card(card).tier, card, true};
    state.unknown_card_ids.erase(card);
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        player.tokens[color] = 2;
        state.bank_tokens[color] -= 2;
    }
    const auto root = [&](const std::size_t extra) {
        Decision cleanup{state, DecisionPhase::Cleanup};
        ++cleanup.state.players[state.current_player].tokens[extra];
        --cleanup.state.bank_tokens[extra];
        return observe_actor(cleanup);
    };
    PuctSearchConfig config{4, 1.5, 0, {}, {0, {}}, true};
    config.world_leaves = WorldLeaves::Own;
    config.model_simulations = 0;
    auto warmup = config;
    warmup.simulation_budget = 1;
    SearchWorker worker(
        config, cap, catalog, SearchUse::FullResult, {.fast_search = warmup, .leaf_batch = 2});
    const auto supply = [&] {
        std::vector<SearchEvaluation> rows;
        for (const auto& input : worker.pending()) {
            auto& row = rows.emplace_back();
            const auto& tokens = input.view.state().players[input.view.actor()].tokens;
            for (const auto& choice : input.choices) {
                bool extra = false;
                for (std::size_t c = 0; c < kGemColorCount; ++c) {
                    if (choice.returned(c) && tokens[c] == 3) extra = true;
                }
                row.policy_logits.push_back(extra ? 20.0F : 0.0F);
            }
        }
        worker.supply(rows);
    };
    worker.begin_fast(root(0), 100, 0);
    while (!worker.pending().empty()) supply();
    ASSERT_EQ(worker.completed_simulations(), 1U);

    worker.begin(root(1), 100, 0);
    ASSERT_EQ(worker.pending().size(), 1U);
    supply();
    // Broken worker exposes one row here and spins retiring the waiter.
    ASSERT_EQ(worker.pending().size(), 2U);
    while (!worker.pending().empty()) supply();
    ASSERT_TRUE(worker.complete());
    const auto result = worker.take_result();
    EXPECT_EQ(result.completed_simulations, 4U);
    EXPECT_EQ(result.visit_counts, (std::vector<std::uint64_t>{0, 0, 0, 4, 0}));
}

// Using cached logits immediately instead of resuming the wave in order moves a visit from
// choice 3 to 4.
TEST(SearchTest, PrefetchedWorldPolicyPreservesLeafBatchVisitOrder) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr unsigned seed = 46, cap = 160;
    Decision decision{initial_state(catalog, kPlayerCount, cap, seed), DecisionPhase::Main};
    detail::EpisodeSeeds draws(seed);
    std::mt19937 random(seed);
    for (int i = 0; i < 30; ++i) {
        const auto choices = decision_choices(decision, cap, catalog);
        ASSERT_FALSE(detail::play_choice(decision, choices[random() % choices.size()], draws, cap, catalog));
    }
    PuctSearchConfig config{96, 1.5, 0.0, {}, PuctMoveSelection{0.0, {}}, false};
    config.world_leaves = WorldLeaves::Own;
    config.model_simulations = 0;
    SearchSession session(config, std::make_shared<SplitEvaluator>(false), cap, catalog, 16);
    const auto result = session.run(observe_actor(decision), seed, 0);
    EXPECT_EQ(result.visit_counts, (std::vector<std::uint64_t>{1, 13, 3, 21, 58}));
}

TEST(SearchTest, ProofResolvesTheStartersClosingTurn) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const auto [state, card] = starter_can_close(catalog, max_game_plies);
    const SearchProofConfig proof{2, 20'000, 0};
    for (const bool proving : {false, true}) {
        PuctSearchConfig puct{16, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false};
        GumbelSearchConfig gumbel{16, 4, 1.0, false};
        if (proving) {
            puct.proof = proof;
            gumbel.proof = proof;
        }
        for (const SearchConfig& config : {SearchConfig{puct}, SearchConfig{gumbel}}) {
            SearchSession session(
                config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, -0.5F),
                max_game_plies, catalog);
            const SearchResult result = session.run(observe_actor(main_of(state)), 81, 0);
            const std::string label = result.algorithm_contract + (proving ? " proving" : "");
            EXPECT_EQ(result.resolved, proving) << label;
            if (!proving) continue;
            EXPECT_EQ(result.selected_choice.target_card_id(), card) << label;
            const std::size_t selected = selected_index(result);
            EXPECT_EQ(result.policy_target[selected], 1.0) << label;
            EXPECT_EQ(result.visit_counts[selected], visit_sum(result)) << label;
            EXPECT_EQ(*result.mean_action_values[selected], 1.0) << label;
            EXPECT_EQ(result.root_value, 1.0F) << label;
        }
    }
}

TEST(SearchTest, ProvenLosingChoicesLeavePlay) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    state.game_ply = 2;
    state.current_player = state.starting_player;
    const std::uint8_t closer = next_seat(state, state.current_player);
    std::vector<std::uint16_t> market;
    for (const auto& id : state.market_card_ids) {
        if (id) market.push_back(*id);
    }
    const std::uint16_t card = fixtures::scoring_card(catalog, state, market);
    state.players[closer].prestige =
        static_cast<std::uint16_t>(kTargetPrestige - catalog.card(card).prestige);
    fixtures::hand_cost_to(catalog, state, closer, card);
    ASSERT_TRUE(validate_state(state, max_game_plies, catalog));
    const std::vector<TurnChoice> choices =
        decision_choices(main_of(state), max_game_plies, catalog);

    // Every non-losing prior underflows.
    for (const std::uint32_t entry_budget : {20'000U, 0U}) {
        const SearchProofConfig proof{2, 200'000, entry_budget};
        PuctSearchConfig puct{32, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false};
        puct.proof = proof;
        GumbelSearchConfig gumbel{32, 16, 1.0, false};
        gumbel.proof = proof;
        for (const SearchConfig& config : {SearchConfig{puct}, SearchConfig{gumbel}}) {
            SearchSession session(
                config,
                std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.9F, true, -1000.0F),
                max_game_plies, catalog);
            const SearchResult result = session.run(observe_actor(main_of(state)), 82, 0);
            const std::string label =
                result.algorithm_contract + " entry budget " + std::to_string(entry_budget);
            ASSERT_EQ(result.proven_losing.size(), choices.size()) << label;
            std::size_t losing = 0;
            for (std::size_t row = 0; row < choices.size(); ++row) {
                const bool takes_card = choices[row].target_card_id() == card;
                if (entry_budget != 0) {
                    EXPECT_EQ(result.proven_losing[row], !takes_card)
                        << label << " " << result.candidate_keys[row];
                    if (!takes_card) EXPECT_EQ(result.visit_counts[row], 0U) << label;
                }
                if (!result.proven_losing[row]) continue;
                ++losing;
                EXPECT_FALSE(takes_card) << label;
                EXPECT_EQ(result.policy_target[row], 0.0) << label;
            }
            EXPECT_GT(losing, 0U) << label;
            EXPECT_EQ(result.selected_choice.target_card_id(), card) << label;
            if (entry_budget != 0) {
                EXPECT_EQ(visit_sum(result), 32U) << label << " searches the choices in play";
            }
            EXPECT_FALSE(result.resolved) << label;
        }
    }
}

// A visit lock certifies the count leader, not that it survives verification.
TEST(SearchTest, LockedLeaderCannotBypassTheLossProof) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t cap = 160;
    auto [threatened, card] = closer_can_score(catalog, cap);
    threatened.current_player = threatened.starting_player;
    threatened.game_ply = 2;
    const Decision opening = main_of(initial_state(catalog, kPlayerCount, cap, 2911));
    const Decision defense = main_of(threatened);
    // A backed-up -1 cannot outweigh the single take's exploration bonus.
    PuctSearchConfig config{128, 1024.0, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, false};
    config.proof = SearchProofConfig{2, 200'000, 0};
    for (const auto batch : {1U, 16U}) {
        SearchWorker selected(config, cap, catalog, SearchUse::SelectedAction, {.leaf_batch = batch});
        SearchWorker full(config, cap, catalog, SearchUse::FullResult, {.leaf_batch = batch});
        PeakedEvaluator evaluator(PrimaryFamily::Take);
        for (const auto* decision : {&opening, &defense}) {
            for (auto* worker : {&selected, &full}) {
                worker->begin(observe_actor(*decision), 2911, 0);
                while (!worker->complete()) {
                    auto results = evaluator.evaluate(worker->pending());
                    worker->supply(results);
                }
            }
            EXPECT_EQ(selected.selected_choice(), full.selected_choice());
            if (decision == &opening) {
                EXPECT_LT(selected.completed_simulations(), full.completed_simulations());
            } else {
                const auto result = full.take_result();
                ASSERT_TRUE(std::ranges::any_of(result.proven_losing, [](bool lost) { return lost; }));
                EXPECT_EQ(selected.completed_simulations(), config.simulation_budget);
                EXPECT_EQ(selected.selected_choice().target_card_id(), card);
            }
        }
    }
}

TEST(SearchTest, ResumedPonderingKeepsProvenLossesUntilTheRootChanges) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    auto [state, card] = closer_can_score(catalog, max_game_plies);
    state.current_player = state.starting_player;
    state.game_ply = 2;
    const Decision threatened = main_of(state);
    PuctSearchConfig config{32, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    config.proof = SearchProofConfig{2, 200'000, 0};
    for (const std::uint32_t leaf_batch : {1U, 16U}) {
        SCOPED_TRACE(leaf_batch);
        SearchSession session(
            config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.9F, true, -1000.0F),
            max_game_plies, catalog, leaf_batch);
        const SearchStop running;
        const SearchResult first = session.run_open_ended(
            observe_actor(threatened), 82, 0, running, 32);
        ASSERT_TRUE(std::any_of(first.proven_losing.begin(), first.proven_losing.end(),
                               [](const bool losing) { return losing; }));
        ASSERT_FALSE(first.resolved);
        const SearchResult resumed = session.run_open_ended(
            observe_actor(threatened), 82, 0, running, 64);
        ASSERT_TRUE(resumed.reused_tree);
        EXPECT_EQ(visit_sum(resumed), 64U);
        EXPECT_EQ(resumed.selected_choice.target_card_id(), card);
        for (std::size_t action = 0; action < first.proven_losing.size(); ++action) {
            if (!first.proven_losing[action]) continue;
            EXPECT_TRUE(resumed.proven_losing[action]);
            EXPECT_EQ(resumed.visit_counts[action], first.visit_counts[action])
                << first.candidate_keys[action];
        }

        state.players[next_seat(state, state.current_player)].prestige = 0;
        const SearchResult changed = session.run_open_ended(
            observe_actor(main_of(state)), 83, 0, running, 32);
        EXPECT_FALSE(changed.reused_tree);
        EXPECT_TRUE(std::none_of(changed.proven_losing.begin(), changed.proven_losing.end(),
                                [](const bool losing) { return losing; }));
    }
}

TEST(SearchTest, ResumedPonderingStillSearchesWhenEveryChoiceIsProvenLosing) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const Decision root = main_of(closer_threatens_win(catalog, max_game_plies));
    PuctSearchConfig config{32, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, true};
    config.proof = SearchProofConfig{2, 200'000, 0};
    SearchSession session(
        config, std::make_shared<FakeEvaluator>(PrimaryFamily::Take, 0.9F),
        max_game_plies, catalog, 16);
    const SearchStop running;
    const SearchResult first = session.run_open_ended(observe_actor(root), 84, 0, running, 32);
    ASSERT_TRUE(std::all_of(first.proven_losing.begin(), first.proven_losing.end(),
                           [](const bool losing) { return losing; }));
    const SearchResult resumed = session.run_open_ended(observe_actor(root), 84, 0, running, 64);
    EXPECT_EQ(resumed.completed_simulations, 32U);
    EXPECT_EQ(visit_sum(resumed), 64U);
    EXPECT_EQ(resumed.proven_losing, first.proven_losing);
}

TEST(SearchTest, ProofsDependOnTheRootViewAlone) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const State threatened = closer_threatens_win(catalog, max_game_plies);
    const std::uint8_t root = threatened.current_player;
    const std::uint8_t closer = next_seat(threatened, root);
    const Reserve threat = *threatened.players[closer].reserves[0];
    const std::uint16_t other = *std::find_if(
        threatened.unknown_card_ids.begin(), threatened.unknown_card_ids.end(),
        [&](const std::uint16_t id) { return catalog.card(id).tier == threat.tier; });
    const auto holding = [&](const std::uint16_t card) {
        State state = threatened;
        state.unknown_card_ids.insert(*threat.card_id);
        state.unknown_card_ids.erase(card);
        state.players[closer].reserves[0] = Reserve{threat.tier, card, true};
        return Decision{state, DecisionPhase::Main};
    };
    const Decision winning = holding(*threat.card_id);
    const Decision harmless = holding(other);
    ASSERT_EQ(observe(winning, root), observe(harmless, root));
    PuctSearchConfig config{64, 1.5, 0.25, std::nullopt, PuctMoveSelection{0.0, {}}, false};
    config.proof = SearchProofConfig{3, 20'000, 2'000};
    const auto search = [&](const Decision& decision) {
        SearchSession session(
            config, std::make_shared<FeatureEvaluator>(max_game_plies, catalog), max_game_plies,
            catalog);
        return session.run(observe(decision, root), 4343, 0);
    };
    const SearchResult left = search(winning);
    const SearchResult right = search(harmless);
    EXPECT_EQ(left.candidate_keys, right.candidate_keys);
    EXPECT_EQ(left.visit_counts, right.visit_counts);
    EXPECT_EQ(left.mean_action_values, right.mean_action_values);
    EXPECT_EQ(left.root_value, right.root_value);
    EXPECT_EQ(left.selected_choice, right.selected_choice);
    EXPECT_EQ(left.proven_losing, right.proven_losing);
    EXPECT_EQ(left.resolved, right.resolved);
}

TEST(SearchTest, SearchDrawsAreRandom123Philox4x32) {
    using cppsml::internal::addressed_draw;
    using cppsml::internal::philox4x32_10;
    // Random123 kat_vectors, philox4x32 10.
    using Block = std::array<std::uint32_t, 4>;
    EXPECT_EQ(philox4x32_10({0, 0, 0, 0}, {0, 0}),
              (Block{0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U}));
    EXPECT_EQ(philox4x32_10({0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU},
                            {0xffffffffU, 0xffffffffU}),
              (Block{0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU}));
    EXPECT_EQ(philox4x32_10({0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U},
                            {0xa4093822U, 0x299f31d0U}),
              (Block{0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U}));
    // Words low first; draw joins the block's first two words.
    EXPECT_EQ(addressed_draw(0x299f31d0a4093822ULL, 0x85a308d3243f6a88ULL, 0x0370734413198a2eULL),
              0xd16cfe0994fdccebULL);
}
