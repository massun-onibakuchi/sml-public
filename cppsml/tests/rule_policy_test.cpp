#include "splendor/seed.hpp"
#include "splendor/state.hpp"
#include "splendor/turn.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/turn_outcome.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kMaxGamePlies = 200;

using Policy = std::function<std::vector<float>(
    const splendor::Decision&, const splendor::Catalog&, const std::vector<splendor::TurnChoice>&)>;

struct RuleCase {
    std::string name;
    Policy policy;
    // A policy that trades tokens without converting them shows up as a long run of own
    // turns that never increments purchased_cards.
    int max_own_turns_without_purchase{};
};

void PrintTo(const RuleCase& rule, std::ostream* output) { *output << rule.name; }

Policy law_of(cppsml::RulePolicy rule) {
    return [rule = std::move(rule)](const auto& decision, const auto& catalog, const auto& choices) {
        return cppsml::rule_policy_law(
            rule, splendor::observe_actor(decision), kMaxGamePlies, catalog, choices);
    };
}

RuleCase point_rush() { return {"point_rush", law_of(cppsml::PointRushConfig{}), 10}; }

// The anchor deficit is at most ten tokens, and one reservation creates the anchor.
RuleCase reserve_anchor() { return {"reserve_anchor", law_of(cppsml::ReserveAnchorConfig{}), 11}; }

RuleCase opponent_denial(const cppsml::DenialOpponentProfile profile, std::string name) {
    return {std::move(name), law_of(cppsml::OpponentDenialConfig{profile, 1.0}), 11};
}

splendor::Catalog catalog() { return splendor::Catalog::load(CPPSML_CATALOG); }

bool is_buy(const splendor::TurnChoice& choice) {
    return choice.phase == splendor::DecisionPhase::Main
        && (choice.primary.family == splendor::PrimaryFamily::BuyVisible
            || choice.primary.family == splendor::PrimaryFamily::BuyReserved);
}

struct GameOutcome {
    splendor::TerminalFacts terminal;
    std::array<int, cppsml::kPlayerCount> longest_dry_streak{};
};

// A game through staged decisions: seat zero plays `seat_zero`, seat one `seat_one` or,
// without one, a uniform choice at every decision.
GameOutcome play(
    const splendor::Catalog& catalog_ref,
    const std::uint64_t setup_seed,
    const Policy& seat_zero,
    const Policy* seat_one) {
    using namespace cppsml;
    Decision decision{
        initial_state(catalog_ref, cppsml::kPlayerCount, kMaxGamePlies, setup_seed),
        DecisionPhase::Main};
    const detail::EpisodeSeeds seeds(setup_seed);
    GameOutcome outcome;
    std::array<int, kPlayerCount> dry{};
    while (true) {
        const std::vector<TurnChoice> choices =
            decision_choices(decision, kMaxGamePlies, catalog_ref);
        const std::uint8_t seat = decision.state.current_player;
        std::size_t selected = 0;
        if (choices.size() > 1) {
            std::vector<double> weights;
            if (seat == 1 && seat_one == nullptr) {
                weights.assign(choices.size(), 1.0);
            } else {
                const std::vector<float> policy =
                    (seat == 0 ? seat_zero : *seat_one)(decision, catalog_ref, choices);
                weights.assign(policy.begin(), policy.end());
            }
            selected = sample_categorical(weights, seeds.decision(decision));
        }
        if (decision.phase == DecisionPhase::Main) {
            dry[seat] = is_buy(choices[selected]) ? 0 : dry[seat] + 1;
            outcome.longest_dry_streak[seat] =
                std::max(outcome.longest_dry_streak[seat], dry[seat]);
        }
        if (const std::optional<TerminalFacts> terminal =
                detail::play_choice(decision, choices[selected], seeds, kMaxGamePlies, catalog_ref)) {
            outcome.terminal = *terminal;
            return outcome;
        }
    }
}

// Ten held tokens and gold in the bank: a visible reservation's gold overflows, so its
// CLEANUP chooses a return after the refill.
splendor::Decision overflowing_cleanup(const splendor::Catalog& loaded) {
    using namespace cppsml;
    State state = initial_state(loaded, cppsml::kPlayerCount, kMaxGamePlies, 991);
    PlayerState& actor = state.players[state.current_player];
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        actor.tokens[color] = 2;
        state.bank_tokens[color] = 2;
    }
    const Decision main{state, DecisionPhase::Main};
    const std::vector<TurnChoice> mains = decision_choices(main, kMaxGamePlies, loaded);
    const auto reserve = std::find_if(mains.begin(), mains.end(), [](const TurnChoice& choice) {
        return choice.primary.family == PrimaryFamily::ReserveVisible;
    });
    const MainOutcome outcome = apply_main(main, *reserve, kMaxGamePlies, loaded);
    const TurnStep step =
        resolve_main(outcome, outcome.outcome_card_ids.front(), kMaxGamePlies, loaded);
    if (step.decision.phase != DecisionPhase::Cleanup) {
        throw std::logic_error("the overflowing reservation exposes no cleanup");
    }
    return step.decision;
}

void expect_distribution(const std::vector<float>& probabilities, const std::size_t size) {
    ASSERT_EQ(probabilities.size(), size);
    for (const float value : probabilities) {
        EXPECT_TRUE(std::isfinite(value));
        EXPECT_GE(value, 0.0F);
    }
    EXPECT_NEAR(std::accumulate(probabilities.begin(), probabilities.end(), 0.0), 1.0, 1e-6);
}

class RulePolicyTest : public testing::TestWithParam<RuleCase> {};

TEST_P(RulePolicyTest, ConvertsTokensIntoPrestigeInEveryGame) {
    const splendor::Catalog loaded = catalog();
    const RuleCase& rule = GetParam();
    const RuleCase other = rule.name == "point_rush" ? reserve_anchor() : point_rush();
    for (std::uint64_t seed = 0; seed < 8; ++seed) {
        // Against itself, the other rule policy, and a uniform random opponent.
        const std::array<const Policy*, 3> opponents{&rule.policy, &other.policy, nullptr};
        for (std::size_t index = 0; index < opponents.size(); ++index) {
            const GameOutcome outcome = play(loaded, 4096 + seed, rule.policy, opponents[index]);
            EXPECT_EQ(outcome.terminal.reason, splendor::TerminalReason::TargetScoreEqualTurns)
                << "seed " << seed << " opponent " << index;
            EXPECT_LE(outcome.longest_dry_streak[0], rule.max_own_turns_without_purchase)
                << "seed " << seed << " opponent " << index;
            if (opponents[index] == nullptr) {
                EXPECT_GE(outcome.terminal.final_prestige[0], splendor::kTargetPrestige)
                    << "seed " << seed;
                EXPECT_EQ(splendor::sole_winner(outcome.terminal.winners), std::optional<std::uint8_t>{0})
                    << "seed " << seed;
            }
        }
    }
}

// MAIN and CLEANUP alike: one probability per legal choice, normalized, deterministic,
// and none on a blind reservation.
TEST_P(RulePolicyTest, ReturnsAnAlignedNormalizedDistributionAtEveryPhase) {
    using namespace cppsml;
    const Catalog loaded = catalog();
    const Policy& policy = GetParam().policy;
    const Decision main{
        initial_state(loaded, cppsml::kPlayerCount, kMaxGamePlies, 991), DecisionPhase::Main};
    const std::vector<TurnChoice> mains = decision_choices(main, kMaxGamePlies, loaded);
    const std::vector<float> probabilities = policy(main, loaded, mains);
    expect_distribution(probabilities, mains.size());
    EXPECT_EQ(probabilities, policy(main, loaded, mains));
    bool saw_blind = false;
    for (std::size_t index = 0; index < mains.size(); ++index) {
        if (!is_blind_reservation(mains[index])) continue;
        saw_blind = true;
        EXPECT_EQ(probabilities[index], 0.0F);
    }
    EXPECT_TRUE(saw_blind);
    EXPECT_THROW(policy(main, loaded, {}), std::invalid_argument);

    const Decision cleanup = overflowing_cleanup(loaded);
    const std::vector<TurnChoice> cleanups = decision_choices(cleanup, kMaxGamePlies, loaded);
    ASSERT_GT(cleanups.size(), 1U);
    expect_distribution(policy(cleanup, loaded, cleanups), cleanups.size());
}

INSTANTIATE_TEST_SUITE_P(
    RulePolicies,
    RulePolicyTest,
    testing::Values(
        point_rush(), reserve_anchor(),
        opponent_denial(cppsml::DenialOpponentProfile::EngineBuilder, "denial_engine"),
        opponent_denial(cppsml::DenialOpponentProfile::ReserveAnchor, "denial_anchor"),
        opponent_denial(cppsml::DenialOpponentProfile::PointRush, "denial_rush")),
    [](const testing::TestParamInfo<RuleCase>& info) { return info.param.name; });

TEST(RulePolicyConfigTest, RejectsNonPositiveTemperature) {
    using namespace cppsml;
    EXPECT_FALSE(validate_rule_policy(PointRushConfig{0.0}));
    EXPECT_FALSE(validate_rule_policy(ReserveAnchorConfig{-1.0}));
    EXPECT_FALSE(validate_rule_policy(OpponentDenialConfig{DenialOpponentProfile::PointRush, 0.0}));
    const Catalog loaded = catalog();
    const Decision main{
        initial_state(loaded, cppsml::kPlayerCount, kMaxGamePlies, 991), DecisionPhase::Main};
    const std::vector<TurnChoice> choices = decision_choices(main, kMaxGamePlies, loaded);
    EXPECT_THROW(
        rule_policy_law(PointRushConfig{-1.0}, observe_actor(main), kMaxGamePlies, loaded, choices),
        std::invalid_argument);
    EXPECT_THROW(
        rule_policy_law(
            ReserveAnchorConfig{0.0}, observe_actor(main), kMaxGamePlies, loaded, choices),
        std::invalid_argument);
}

// The uniform policy draws from equal weights by the decision's `teacher-selection` event.
TEST(RuleSelectionTest, PinsUniformChoiceSelection) {
    EXPECT_EQ(cppsml::sample_uniform_choice(7, 123456), 2U);
    EXPECT_THROW(cppsml::sample_uniform_choice(0, 123456), std::invalid_argument);
}

// A structurally valid decision with both a two-point-or-better purchase and token
// actions. Tokens are transferred from the bank, never conjured for the fixture.
splendor::State scoring_purchase_state(const splendor::Catalog& loaded) {
    using namespace cppsml;
    for (std::uint64_t seed = 0; seed < 100; ++seed) {
        const State base = initial_state(loaded, cppsml::kPlayerCount, kMaxGamePlies, seed);
        for (const auto id : base.market_card_ids) {
            if (!id) continue;
            const Card& card = loaded.card(*id);
            if (card.prestige < 2
                || std::accumulate(card.cost.begin(), card.cost.end(), 0) > 10) continue;
            State state = base;
            bool payable = true;
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                if (card.cost[color] > state.bank_tokens[color]) {
                    payable = false;
                    break;
                }
                state.players[0].tokens[color] = card.cost[color];
                state.bank_tokens[color] -= card.cost[color];
            }
            if (payable) return state;
        }
    }
    throw std::logic_error("no scoring purchase fixture");
}

TEST(OpponentDenialTest, HighTemperatureCannotTradeInsteadOfAnAvailablePurchase) {
    using namespace cppsml;
    const Catalog loaded = catalog();
    const Decision main{scoring_purchase_state(loaded), DecisionPhase::Main};
    const std::vector<TurnChoice> choices = decision_choices(main, kMaxGamePlies, loaded);
    ASSERT_TRUE(std::any_of(choices.begin(), choices.end(), [](const TurnChoice& choice) {
        return choice.primary.family == PrimaryFamily::Take;
    }));
    for (const auto profile : {DenialOpponentProfile::EngineBuilder,
                              DenialOpponentProfile::ReserveAnchor,
                              DenialOpponentProfile::PointRush}) {
        const auto probabilities = rule_policy_law(
            OpponentDenialConfig{profile, 1.0e6}, observe_actor(main), kMaxGamePlies, loaded,
            choices);
        double buy_mass = 0.0;
        for (std::size_t i = 0; i < choices.size(); ++i) {
            if (is_buy(choices[i])) {
                buy_mass += probabilities[i];
            } else {
                EXPECT_EQ(probabilities[i], 0.0F);
            }
        }
        EXPECT_NEAR(buy_mass, 1.0, 1e-6);
    }
}

TEST(OpponentDenialTest, ClosingWinOverridesDenialEvenAtHighTemperature) {
    using namespace cppsml;
    const Catalog loaded = catalog();
    State state = scoring_purchase_state(loaded);
    std::swap(state.players[0], state.players[1]);
    state.current_player = 1;
    state.game_ply = 1;
    state.endgame_triggered = true;
    state.endgame_trigger_player = 0;
    state.players[0].prestige = 15;
    state.players[1].prestige = 14;
    const Decision main{state, DecisionPhase::Main};
    const std::vector<TurnChoice> choices = decision_choices(main, kMaxGamePlies, loaded);
    for (const auto profile : {DenialOpponentProfile::EngineBuilder,
                              DenialOpponentProfile::ReserveAnchor,
                              DenialOpponentProfile::PointRush}) {
        const auto probabilities = rule_policy_law(
            OpponentDenialConfig{profile, 1.0e6}, observe_actor(main), kMaxGamePlies, loaded,
            choices);
        double winning_mass = 0.0;
        bool saw_losing_alternative = false;
        for (std::size_t i = 0; i < choices.size(); ++i) {
            const auto utility =
                internal::exact_turn_outcome(main, choices[i], kMaxGamePlies, loaded);
            ASSERT_TRUE(utility.has_value());
            if ((*utility)[1] == 1.0) {
                winning_mass += probabilities[i];
            } else {
                saw_losing_alternative = true;
                EXPECT_EQ(probabilities[i], 0.0F);
            }
        }
        EXPECT_TRUE(saw_losing_alternative);
        EXPECT_NEAR(winning_mass, 1.0, 1e-6);
    }
}

}  // namespace
