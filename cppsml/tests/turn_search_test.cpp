#include "cppsml/play/turn.hpp"
#include "cppsml/eat/features.hpp"
#include "cppsml/search/belief_tracker.hpp"
#include "cppsml/search/worker.hpp"
#include "cppsml/common/game.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

namespace {

using namespace cppsml;

constexpr std::uint32_t kPlies = 160;
constexpr std::uint8_t kSeat = 1;

const Catalog& catalog() {
    static const Catalog value = Catalog::load(CPPSML_CATALOG);
    return value;
}

// Row-local, so a policy borrowed from the memo equals one evaluated again. Logits read the
// whole view, so a concealed card's hypotheses explain a choice differently.
class FeatureEvaluator final : public SearchEvaluator {
public:
    std::vector<SearchEvaluation> evaluate(const std::span<const SearchEvaluationInput> inputs) override {
        std::vector<SearchEvaluation> out;
        for (const SearchEvaluationInput& input : inputs) {
            extract_eat_features(input.view, input.choices, kPlies, catalog(), row_);
            float entities = 0.0F;
            for (const auto& tokens : row_.entity_tokens) {
                entities = std::accumulate(tokens.begin(), tokens.end(), entities);
            }
            SearchEvaluation evaluation;
            for (std::size_t choice = 0; choice < input.choices.size(); ++choice) {
                const auto& tokens = row_.candidate_action_tokens[choice];
                float score = 0.0F;
                for (std::size_t column = 0; column < tokens.size(); ++column) {
                    score += tokens[column] * static_cast<float>(column % 4) * 0.3F;
                }
                evaluation.policy_logits.push_back(
                    score + 0.05F * std::fmod(entities, 7.0F) * static_cast<float>(choice % 3));
            }
            evaluation.utility = zero_sum_utility(
                input.view.actor(), std::tanh(std::fmod(entities, 3.0F) - 1.5F));
            out.push_back(std::move(evaluation));
        }
        return out;
    }
    std::string identity() const override { return "feature-evaluator-v1"; }

private:
    EatFeatureRow row_;
};

// Seat 0 blind-reserves once, then everyone takes: seat 0 keeps one concealed card.
TurnChoice scripted(const TurnEpisode& episode) {
    const auto& choices = episode.legal_choices();
    const bool reserves = episode.current_player() == 0
        && std::none_of(episode.world().state.players[0].reserves.begin(),
                        episode.world().state.players[0].reserves.end(),
                        [](const auto& reserve) { return reserve.has_value(); });
    const PrimaryFamily family = reserves ? PrimaryFamily::ReserveBlind : PrimaryFamily::Take;
    const auto preferred = std::find_if(choices.begin(), choices.end(), [&](const TurnChoice& choice) {
        return choice.is_main() && choice.family() == family;
    });
    return preferred == choices.end() ? choices.front() : *preferred;
}

// Seat 1's next decision after at least `turns` of seat 0's decisions with its concealed card.
TurnSearchRoot next_root(TurnEpisode& episode, const int turns) {
    int observed = 0;
    for (;;) {
        const bool concealing = std::any_of(
            episode.world().state.players[0].reserves.begin(),
            episode.world().state.players[0].reserves.end(),
            [](const auto& reserve) { return reserve && reserve->concealed; });
        if (episode.current_player() == kSeat && observed >= turns) return turn_search_root(episode);
        if (episode.current_player() == 0 && concealing) ++observed;
        episode.select(choice_key(scripted(episode)));
        EXPECT_FALSE(episode.is_terminal());
    }
}

const SearchConfig kSearch = PuctSearchConfig{
    16, 0.75, 0.0, std::nullopt, PuctMoveSelection{0.0, {}}, true, PuctCleanupAllocation{4, 0}};
constexpr SearchBeliefConfig kBelief{1.0, 0.01};
constexpr std::uint32_t kVisits = 48;

TurnSearchReport drive(TurnSearchDriver& driver, const TurnSearchRoot& root, SearchEvaluator& evaluator) {
    driver.begin(root, kVisits);
    while (driver.running()) {
        std::vector<SearchEvaluation> evaluations = evaluator.evaluate(driver.pending());
        driver.supply(evaluations);
    }
    return driver.report();
}

// The posterior folded by hand from every row, then the worker's own search.
class Reference {
public:
    Reference() : worker_(kSearch, kPlies, catalog(), SearchUse::FullResult), tracker_(catalog(), kPlies, 1.0) {}

    SearchResult search(const TurnSearchRoot& root, SearchEvaluator& evaluator) {
        for (; folded_ < root.history.size(); ++folded_) {
            const PublicChoice& step = root.history[folded_];
            if (step.decision.state.current_player == kSeat) continue;
            tracker_.update(evaluator.evaluate(tracker_.observe(step.decision, step.choice)));
        }
        belief_ = tracker_.belief(root.decision, kSeat, kBelief.floor);
        worker_.set_belief(belief_);
        const SearchStop never;
        worker_.begin_open_ended(
            observe_actor(root.decision), root.decision_seed, root.turn_ordinal, never, kVisits);
        while (!worker_.pending().empty()) {
            std::vector<SearchEvaluation> evaluations = evaluator.evaluate(worker_.pending());
            worker_.supply(evaluations);
        }
        return worker_.take_result();
    }

    const std::vector<ConcealedBelief>& belief() const { return belief_; }

private:
    SearchWorker worker_;
    BeliefTracker tracker_;
    std::size_t folded_{};
    std::vector<ConcealedBelief> belief_;
};

void expect_same(const TurnSearchReport& actual, const TurnSearchRoot& root, const SearchResult& expected) {
    EXPECT_EQ(root.choices[actual.selected_index], expected.selected_choice);
    EXPECT_EQ(actual.visit_counts, expected.visit_counts);
    EXPECT_EQ(actual.mean_action_values, expected.mean_action_values);
    EXPECT_EQ(actual.root_value, expected.root_value);
    EXPECT_EQ(actual.reused_tree, expected.reused_tree);
}

TEST(TurnSearchDriverTest, SearchesUnderTheBeliefFoldedFromOtherSeatsHistory) {
    TurnEpisode episode(catalog(), kPlayerCount, kPlies, 31, 32);
    const TurnSearchRoot first = next_root(episode, 2);
    const TurnSearchRoot second = next_root(episode, 4);
    ASSERT_GT(second.history.size(), first.history.size());
    ASSERT_TRUE(std::equal(first.history.begin(), first.history.end(), second.history.begin()));
    for (const PublicChoice& step : second.history) {
        for (const auto& player : seated(step.decision.state)) {
            for (const auto& reserve : player.reserves) ASSERT_FALSE(reserve && reserve->concealed && reserve->card_id);
        }
    }

    FeatureEvaluator evaluator;
    TurnSearchDriver driver(catalog(), kPlies, kSeat, kSearch, kBelief, 1);
    Reference reference;
    // The second search reuses the first's tree and may borrow its memoized policies.
    for (const TurnSearchRoot* root : {&first, &second}) {
        const TurnSearchReport actual = drive(driver, *root, evaluator);
        expect_same(actual, *root, reference.search(*root, evaluator));
    }
    ASSERT_EQ(reference.belief().size(), 1U);
    std::vector<float> weights;
    for (const float weight : reference.belief().front().weight) {
        if (weight > 0.0F) weights.push_back(weight);
    }
    const auto [low, high] = std::minmax_element(weights.begin(), weights.end());
    EXPECT_GT(*high - *low, 1e-3F) << "the history must move the posterior";

    // An earlier position does not extend the folded history: the posterior starts again.
    TurnSearchDriver fresh(catalog(), kPlies, kSeat, kSearch, kBelief, 1);
    const TurnSearchReport rewound = drive(driver, first, evaluator);
    const TurnSearchReport expected = drive(fresh, first, evaluator);
    EXPECT_EQ(rewound.selected_index, expected.selected_index);
    EXPECT_EQ(rewound.visit_counts, expected.visit_counts);
    EXPECT_EQ(rewound.mean_action_values, expected.mean_action_values);
}

}  // namespace
