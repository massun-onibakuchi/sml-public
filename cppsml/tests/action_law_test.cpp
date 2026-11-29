#include "cppsml/policy/action_law.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

// The declared reference: uniform over the families present, over a family's intents and
// over an intent's parameters, so its product measure sums to one; a null share moves the
// null's mass within the take family and nowhere else.
TEST(ActionLaw, StageReferenceIsUniformPerStageWithADeclaredNullShare) {
    using splendor::ActionFamily;
    using splendor::ActionNode;
    // Take: the null (intent 0), a gain of two returns (1), a gain of one (2); a purchase
    // of two payments (3); a reservation (4).
    const std::vector<ActionNode> nodes{
        {ActionFamily::Take, 0, true}, {ActionFamily::Take, 1, false},
        {ActionFamily::Take, 1, false}, {ActionFamily::Take, 2, false},
        {ActionFamily::Buy, 3, false}, {ActionFamily::Buy, 3, false},
        {ActionFamily::Reserve, 4, false}};
    const std::vector<double> uniform = cppsml::exploration_law(nodes, {});
    const std::vector<double> expected{
        1.0 / 9, 1.0 / 18, 1.0 / 18, 1.0 / 9, 1.0 / 6, 1.0 / 6, 1.0 / 3};
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        EXPECT_NEAR(uniform[index], expected[index], 1e-12) << index;
    }
    const std::vector<double> shared = cppsml::exploration_law(nodes, {1.0 / 32});
    EXPECT_NEAR(shared[0], 1.0 / 3 / 32, 1e-12);
    EXPECT_NEAR(shared[1], 1.0 / 3 * (31.0 / 32) / 2 / 2, 1e-12);
    EXPECT_NEAR(shared[3], 1.0 / 3 * (31.0 / 32) / 2, 1e-12);
    for (std::size_t index = 4; index < nodes.size(); ++index) {
        EXPECT_NEAR(shared[index], uniform[index], 1e-12);
    }
    // A null alone in its family holds all of it.
    const std::vector<ActionNode> lone{{ActionFamily::Take, 0, true}, {ActionFamily::Buy, 1, false}};
    EXPECT_NEAR(cppsml::exploration_law(lone, {0.25})[0], 0.5, 1e-12);
    EXPECT_FALSE(cppsml::validate_stage_reference({1.0}));
    EXPECT_FALSE(cppsml::validate_stage_reference({0.0}));
}

// The staged law is the tree's nested softmax with each group scored by its best member:
// a member no better than its intent's best changes no other leaf's probability and not its
// group's mass, and a decision of singleton intents in one family (CLEANUP) keeps the leaf
// law.
TEST(ActionLaw, StagedLawScoresEachGroupByItsBestMember) {
    using splendor::ActionFamily;
    using splendor::ActionNode;
    using cppsml::PolicyLaw;
    const auto softmax = [](const std::vector<float>& logits) {
        const float best = *std::max_element(logits.begin(), logits.end());
        std::vector<double> law;
        double total = 0.0;
        for (const float logit : logits) total += law.emplace_back(std::exp(logit - best));
        for (double& mass : law) mass /= total;
        return law;
    };
    const auto staged = [&](const std::vector<ActionNode>& nodes, std::vector<float> scores) {
        cppsml::write_law_logits(PolicyLaw::Staged, nodes, scores);
        return softmax(scores);
    };
    // Take: gain 0 with returns scored 1 and 0, gain 1 scored .5; buy: card 2 with payments
    // scored 2 and -1; reserve: card 3 scored -.5.
    std::vector<ActionNode> nodes{
        {ActionFamily::Take, 0, false}, {ActionFamily::Take, 0, false},
        {ActionFamily::Take, 1, false}, {ActionFamily::Buy, 2, false},
        {ActionFamily::Buy, 2, false}, {ActionFamily::Reserve, 3, false}};
    std::vector<float> scores{1.0F, 0.0F, 0.5F, 2.0F, -1.0F, -0.5F};
    const std::vector<double> law = staged(nodes, scores);
    const double families = std::exp(1.0) + std::exp(2.0) + std::exp(-0.5);
    const auto nested = [](const double family, const double intent, const double leaf) {
        return family * intent * leaf;
    };
    const double take = std::exp(1.0) / families;
    const double gains = std::exp(1.0) + std::exp(0.5);
    const double returns = std::exp(1.0) + std::exp(0.0);
    const double payments = std::exp(2.0) + std::exp(-1.0);
    const std::vector<double> expected{
        nested(take, std::exp(1.0) / gains, std::exp(1.0) / returns),
        nested(take, std::exp(1.0) / gains, std::exp(0.0) / returns),
        nested(take, std::exp(0.5) / gains, 1.0),
        nested(std::exp(2.0) / families, 1.0, std::exp(2.0) / payments),
        nested(std::exp(2.0) / families, 1.0, std::exp(-1.0) / payments),
        std::exp(-0.5) / families};
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        EXPECT_NEAR(law[index], expected[index], 1e-6) << index;
    }
    // A third return no better than the gain's best: the other leaves keep their masses and
    // the gain keeps its total.
    nodes.insert(nodes.begin() + 2, {ActionFamily::Take, 0, false});
    scores.insert(scores.begin() + 2, 1.0F);
    const std::vector<double> refined = staged(nodes, scores);
    EXPECT_NEAR(refined[0] + refined[1] + refined[2], law[0] + law[1], 1e-6);
    for (std::size_t index = 3; index < nodes.size(); ++index) {
        EXPECT_NEAR(refined[index], law[index - 1], 1e-6) << index;
    }
    // CLEANUP: one family of singleton intents; the leaf law leaves scores untouched.
    const std::vector<ActionNode> cleanup{
        {ActionFamily::Cleanup, 0, false}, {ActionFamily::Cleanup, 1, false},
        {ActionFamily::Cleanup, 2, false}};
    const std::vector<float> cleanup_scores{0.3F, -1.2F, 2.0F};
    const std::vector<double> leaf = softmax(cleanup_scores);
    const std::vector<double> cleanup_law = staged(cleanup, cleanup_scores);
    for (std::size_t index = 0; index < cleanup.size(); ++index) {
        EXPECT_NEAR(cleanup_law[index], leaf[index], 1e-6) << index;
    }
    std::vector<float> untouched = cleanup_scores;
    cppsml::write_law_logits(PolicyLaw::Leaf, cleanup, untouched);
    EXPECT_EQ(untouched, cleanup_scores);
    std::vector<float> infinite{0.0F, -std::numeric_limits<float>::infinity(), 0.0F};
    EXPECT_THROW(
        cppsml::write_law_logits(PolicyLaw::Staged, cleanup, infinite), std::invalid_argument);
}

}  // namespace
