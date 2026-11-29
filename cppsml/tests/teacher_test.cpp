#include "cppsml/rule/rule_policy.hpp"
#include "cppsml/common/game.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace {

splendor::Catalog load_catalog() { return splendor::Catalog::load(CPPSML_CATALOG); }

std::vector<splendor::TurnChoice> main_choices(
    const splendor::State& state, const std::uint32_t max_game_plies, const splendor::Catalog& catalog) {
    return splendor::decision_choices(
        splendor::Decision{state, splendor::DecisionPhase::Main}, max_game_plies, catalog);
}

void expect_distribution(const std::vector<float>& target, const std::size_t size) {
    ASSERT_EQ(target.size(), size);
    EXPECT_NEAR(std::accumulate(target.begin(), target.end(), 0.0), 1.0, 1e-6);
    EXPECT_TRUE(std::all_of(target.begin(), target.end(), [](const float value) {
        return std::isfinite(value) && value >= 0.0F;
    }));
}

// A turn start whose actor can buy a scoring card or take tokens, the opponent one point
// behind that card's prestige.
splendor::State mixed_prestige_truncation_state(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies) {
    using namespace cppsml;
    for (std::uint64_t seed = 0; seed < 100; ++seed) {
        const State base = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, seed);
        for (const auto card_id : base.market_card_ids) {
            if (!card_id) continue;
            const Card& card = catalog.card(*card_id);
            std::size_t token_total = 0;
            bool affordable = card.prestige > 1;
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                token_total += card.cost[color];
                affordable = affordable
                    && card.cost[color] <= base.bank_tokens[color];
            }
            if (!affordable || token_total > 10) continue;

            State state = base;
            state.players[1].prestige = static_cast<std::uint16_t>(card.prestige - 1);
            PlayerState& actor = state.players[state.current_player];
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                actor.tokens[color] = card.cost[color];
                state.bank_tokens[color] -= card.cost[color];
            }
            if (!validate_state(state, max_game_plies, catalog)) continue;

            const std::vector<TurnChoice> choices = main_choices(state, max_game_plies, catalog);
            const bool has_scoring_buy = std::any_of(
                choices.begin(), choices.end(), [&](const TurnChoice& choice) {
                    return choice.primary.family == PrimaryFamily::BuyVisible
                        && choice.primary.target_card_id == card_id;
                });
            const bool has_take = std::any_of(
                choices.begin(), choices.end(), [](const TurnChoice& choice) {
                    return choice.primary.family == PrimaryFamily::Take;
                });
            if (has_scoring_buy && has_take) return state;
        }
    }
    throw std::logic_error("failed to construct max-ply teacher fixture");
}

// The terminal step of a turn that ends the game whatever its draw and cleanup.
splendor::TurnStep ending_turn(
    const splendor::Decision& decision,
    const splendor::TurnChoice& choice,
    const std::uint32_t max_game_plies,
    const splendor::Catalog& catalog) {
    using namespace splendor;
    const MainOutcome outcome = apply_main(decision, choice, max_game_plies, catalog);
    const std::optional<std::uint16_t> card = outcome.awaiting_draw()
        ? std::optional<std::uint16_t>(outcome.outcome_card_ids.front())
        : std::nullopt;
    TurnStep step = resolve_main(outcome, card, max_game_plies, catalog);
    if (step.decision.phase == DecisionPhase::Cleanup) {
        step = apply_cleanup(
            step.decision, decision_choices(step.decision, max_game_plies, catalog).front(),
            max_game_plies, catalog);
    }
    return step;
}

}  // namespace

TEST(TeacherTest, ProducesValidPolicyTargets) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 40;
    const Decision main{
        initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 9123), DecisionPhase::Main};
    const std::vector<TurnChoice> choices = main_choices(main.state, max_game_plies, catalog);
    const std::vector<float> target =
        rule_policy_law(TeacherConfig{}, observe_actor(main), max_game_plies, catalog, choices);
    expect_distribution(target, choices.size());
    EXPECT_EQ(
        target,
        rule_policy_law(TeacherConfig{}, observe_actor(main), max_game_plies, catalog, choices));
    for (std::size_t index = 0; index < choices.size(); ++index) {
        if (is_blind_reservation(choices[index])) EXPECT_EQ(target[index], 0.0F);
    }
    ASSERT_TRUE(sample_rule_choice(std::vector<float>{0.0F, 1.0F}, 4) == 1)
        << "teacher addressed selection";
    TeacherConfig invalid;
    invalid.max_depth_plies = 1;
    ASSERT_TRUE(!validate_rule_policy(invalid)) << "invalid teacher depth";

    // Ten held tokens: a visible reservation's gold overflows into a CLEANUP of returns.
    State overflowing = main.state;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        overflowing.players[overflowing.current_player].tokens[color] = 2;
        overflowing.bank_tokens[color] = 2;
    }
    const Decision root{overflowing, DecisionPhase::Main};
    const std::vector<TurnChoice> mains = main_choices(overflowing, max_game_plies, catalog);
    const auto reserve = std::find_if(mains.begin(), mains.end(), [](const TurnChoice& choice) {
        return choice.primary.family == PrimaryFamily::ReserveVisible;
    });
    ASSERT_NE(reserve, mains.end());
    const MainOutcome outcome = apply_main(root, *reserve, max_game_plies, catalog);
    const TurnStep step =
        resolve_main(outcome, outcome.outcome_card_ids.front(), max_game_plies, catalog);
    ASSERT_EQ(step.decision.phase, DecisionPhase::Cleanup);
    const std::vector<TurnChoice> cleanups =
        decision_choices(step.decision, max_game_plies, catalog);
    expect_distribution(
        rule_policy_law(
            TeacherConfig{}, observe_actor(step.decision), max_game_plies, catalog, cleanups),
        cleanups.size());

    constexpr std::uint32_t truncation_max_game_plies = 1;
    const Decision truncation{
        mixed_prestige_truncation_state(catalog, truncation_max_game_plies), DecisionPhase::Main};
    const std::vector<TurnChoice> truncation_choices =
        main_choices(truncation.state, truncation_max_game_plies, catalog);
    bool saw_leading_prestige = false;
    bool saw_trailing_prestige = false;
    const std::uint8_t actor = truncation.state.current_player;
    for (const TurnChoice& choice : truncation_choices) {
        const TurnStep ended = ending_turn(truncation, choice, truncation_max_game_plies, catalog);
        ASSERT_TRUE(ended.terminal.has_value());
        ASSERT_TRUE(ended.terminal->reason == TerminalReason::MaxGamePlies);
        ASSERT_EQ(ended.terminal->winners, 0);
        const State& final_state = ended.decision.state;
        saw_leading_prestige = saw_leading_prestige
            || final_state.players[actor].prestige > final_state.players[1 - actor].prestige;
        saw_trailing_prestige = saw_trailing_prestige
            || final_state.players[actor].prestige < final_state.players[1 - actor].prestige;
    }
    ASSERT_TRUE(saw_leading_prestige && saw_trailing_prestige)
        << "fixture spans outcomes that old max-ply adjudication distinguished";

    // Every successor here is a winnerless max-ply terminal, so search refinement has
    // no value to add and every refinement width MUST agree.
    TeacherConfig wide_teacher;
    wide_teacher.root_top_k = static_cast<std::uint32_t>(truncation_choices.size());
    TeacherConfig narrow_teacher;
    narrow_teacher.root_top_k = 1;
    narrow_teacher.max_depth_plies = 2;
    narrow_teacher.depth3_self_weight = 1.0;
    const std::vector<float> wide_target = rule_policy_law(
        wide_teacher, observe_actor(truncation), truncation_max_game_plies, catalog,
        truncation_choices);
    const std::vector<float> narrow_target = rule_policy_law(
        narrow_teacher, observe_actor(truncation), truncation_max_game_plies, catalog,
        truncation_choices);
    ASSERT_EQ(wide_target.size(), truncation_choices.size());
    for (std::size_t index = 0; index < wide_target.size(); ++index) {
        EXPECT_NEAR(wide_target[index], narrow_target[index], 1e-6F)
            << "neutral max-ply leaves preserve prior-only ranking";
    }
}

TEST(TeacherTest, RejectsATerminalDecision) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 40;
    State terminal_state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 9123);
    const std::vector<TurnChoice> choices = main_choices(terminal_state, max_game_plies, catalog);
    terminal_state.game_ply = max_game_plies;
    EXPECT_THROW(
        rule_policy_law(
            TeacherConfig{}, observe_actor(Decision{terminal_state, DecisionPhase::Main}),
            max_game_plies, catalog, choices),
        std::invalid_argument);
}
