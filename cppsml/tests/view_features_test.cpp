#include "splendor/catalog.hpp"
#include "splendor/state.hpp"
#include "splendor/turn.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/eat/features.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Features of a decision are a function of its observer's view alone.
namespace {

using splendor::PrimaryFamily;
using splendor::Catalog;
using splendor::Decision;
using splendor::DecisionPhase;
using splendor::State;
using splendor::TurnChoice;

constexpr std::uint32_t kMaxGamePlies = 400;

Catalog load_catalog() { return Catalog::load(CPPSML_CATALOG); }

std::vector<TurnChoice> choices_of(const Decision& decision, const Catalog& catalog) {
    return splendor::decision_choices(decision, kMaxGamePlies, catalog);
}

// The turn start at `plies` completed turns of a game that prefers `preferred` at every
// MAIN and takes the first cleanup, its draws made by the episode law.
State advanced_state(
    const Catalog& catalog,
    const std::uint64_t setup_seed,
    const std::uint32_t plies,
    const PrimaryFamily preferred) {
    Decision decision{
        splendor::initial_state(catalog, cppsml::kPlayerCount, kMaxGamePlies, setup_seed),
        DecisionPhase::Main};
    const splendor::detail::EpisodeSeeds seeds(900 + setup_seed);
    while (decision.state.game_ply < plies) {
        const std::vector<TurnChoice> choices = choices_of(decision, catalog);
        auto chosen = std::find_if(choices.begin(), choices.end(), [&](const TurnChoice& choice) {
            return choice.phase == DecisionPhase::Main && choice.primary.family == preferred;
        });
        if (chosen == choices.end()) chosen = choices.begin();
        if (splendor::detail::play_choice(decision, *chosen, seeds, kMaxGamePlies, catalog)) {
            throw std::logic_error("the fixture game ended early");
        }
    }
    return decision.state;
}

// Two worlds differing only in a card another seat conceals are one and the same to the
// seat that cannot see it: its features agree.
TEST(ViewFeatures, HiddenWorldSwapLeavesTheOtherSeatsDecisionUnchanged) {
    const Catalog catalog = load_catalog();
    State left = advanced_state(catalog, 23, 6, PrimaryFamily::Take);
    const std::uint8_t actor = left.current_player;
    const std::uint8_t other = static_cast<std::uint8_t>(1 - actor);
    // Same tier, two identities: the only difference between the worlds.
    const std::uint16_t first = left.unknown_card_ids[0];
    const auto same_tier = std::find_if(
        std::next(left.unknown_card_ids.begin()), left.unknown_card_ids.end(),
        [&](const std::uint16_t card) { return catalog.card(card).tier == catalog.card(first).tier; });
    ASSERT_NE(same_tier, left.unknown_card_ids.end());
    const std::uint16_t second = *same_tier;
    State right = left;
    left.players[other].reserves[0] = splendor::Reserve{catalog.card(first).tier, first, true};
    left.unknown_card_ids.erase(first);
    right.players[other].reserves[0] = splendor::Reserve{catalog.card(second).tier, second, true};
    right.unknown_card_ids.erase(second);
    ASSERT_NE(left, right);

    const Decision left_decision{left, DecisionPhase::Main};
    const Decision right_decision{right, DecisionPhase::Main};
    const splendor::PlayerView left_view = splendor::observe(left_decision, actor);
    const splendor::PlayerView right_view = splendor::observe(right_decision, actor);
    const std::vector<TurnChoice> left_choices = choices_of(left_view.decision(), catalog);
    const std::vector<TurnChoice> right_choices = choices_of(right_view.decision(), catalog);
    ASSERT_EQ(left_choices.size(), right_choices.size());
    for (std::size_t row = 0; row < left_choices.size(); ++row) {
        EXPECT_EQ(left_choices[row], right_choices[row]);
    }
    cppsml::EatFeatureRow left_row;
    cppsml::EatFeatureRow right_row;
    cppsml::extract_eat_features(left_view, left_choices, kMaxGamePlies, catalog, left_row);
    cppsml::extract_eat_features(right_view, right_choices, kMaxGamePlies, catalog, right_row);
    EXPECT_EQ(left_row.entity_tokens, right_row.entity_tokens);
    EXPECT_EQ(left_row.entity_masks, right_row.entity_masks);
    EXPECT_EQ(left_row.candidate_action_tokens, right_row.candidate_action_tokens);
    EXPECT_EQ(left_row.entity_reference_indices, right_row.entity_reference_indices);
}

// `reveal` keeps the other seat's concealed identity: the revealed features of two worlds
// that the actor cannot tell apart differ by exactly that card's row and pool membership,
// while the actor's choices and candidate tensors are the actor view's. A view of a
// decision whose knowledge is not omniscient cannot be revealed.
TEST(ViewFeatures, RevealKeepsConcealedIdentitiesForACriticOnly) {
    const Catalog catalog = load_catalog();
    State left = advanced_state(catalog, 23, 6, PrimaryFamily::Take);
    const std::uint8_t actor = left.current_player;
    const std::uint8_t other = static_cast<std::uint8_t>(1 - actor);
    const std::uint16_t first = left.unknown_card_ids[0];
    const auto same_tier = std::find_if(
        std::next(left.unknown_card_ids.begin()), left.unknown_card_ids.end(),
        [&](const std::uint16_t card) { return catalog.card(card).tier == catalog.card(first).tier; });
    ASSERT_NE(same_tier, left.unknown_card_ids.end());
    const std::uint16_t second = *same_tier;
    State right = left;
    left.players[other].reserves[0] = splendor::Reserve{catalog.card(first).tier, first, true};
    left.unknown_card_ids.erase(first);
    right.players[other].reserves[0] = splendor::Reserve{catalog.card(second).tier, second, true};
    right.unknown_card_ids.erase(second);
    const Decision left_decision{left, DecisionPhase::Main};
    const Decision right_decision{right, DecisionPhase::Main};

    const splendor::PlayerView revealed = splendor::reveal(left_decision);
    EXPECT_TRUE(revealed.acting());
    EXPECT_EQ(revealed.state(), left) << "no projection: the world is the view";
    const std::vector<TurnChoice> choices = choices_of(left_decision, catalog);
    cppsml::EatFeatureRow privileged;
    cppsml::extract_eat_features(revealed, choices, kMaxGamePlies, catalog, privileged);
    cppsml::EatFeatureRow seen;
    cppsml::extract_eat_features(
        splendor::observe(left_decision, actor), choices, kMaxGamePlies, catalog, seen);
    cppsml::EatFeatureRow other_world;
    cppsml::extract_eat_features(
        splendor::reveal(right_decision), choices_of(right_decision, catalog), kMaxGamePlies,
        catalog, other_world);

    // The other seat's reserve row is the card itself, flagged concealed and owned by
    // relative seat 1; the actor's own view carries only its tier.
    const std::size_t row = cppsml::eat_reserve_row_base(1);
    const auto& card_row = privileged.entity_tokens[row];
    EXPECT_TRUE(privileged.entity_masks[row]);
    EXPECT_EQ(card_row[cppsml::kEatConcealedColumn], 1.0F);
    EXPECT_EQ(card_row[cppsml::kEatSeatColumnBase + 1], 1.0F);
    EXPECT_EQ(card_row[cppsml::kEatPrestigeColumn], static_cast<float>(catalog.card(first).prestige) / 15.0F);
    EXPECT_EQ(seen.entity_tokens[row][cppsml::kEatPrestigeColumn], 0.0F);
    EXPECT_EQ(seen.entity_tokens[row][cppsml::kEatTierColumnBase + catalog.card(first).tier - 1], 1.0F);
    EXPECT_NE(privileged.entity_tokens, seen.entity_tokens);
    EXPECT_NE(privileged.entity_tokens, other_world.entity_tokens);
    // Its identity leaves the actor's unknown pool, whose tier summary now counts only
    // the physical deck (U == D).
    EXPECT_TRUE(seen.unknown_cards[first]);
    EXPECT_FALSE(privileged.unknown_cards[first]);
    EXPECT_TRUE(privileged.unknown_cards[second]);
    EXPECT_FALSE(other_world.unknown_cards[second]);
    const std::size_t tier_row = cppsml::kEatTierRowBase + catalog.card(first).tier - 1;
    EXPECT_EQ(
        privileged.entity_tokens[tier_row][cppsml::kEatPoolSizeColumn],
        privileged.entity_tokens[tier_row][cppsml::kEatDeckCountColumn]);
    EXPECT_NE(
        seen.entity_tokens[tier_row][cppsml::kEatPoolSizeColumn],
        seen.entity_tokens[tier_row][cppsml::kEatDeckCountColumn]);
    // The decision is still the actor's: same legal choices, same candidate tensors.
    EXPECT_EQ(privileged.candidate_action_tokens, seen.candidate_action_tokens);
    EXPECT_EQ(privileged.entity_reference_indices, seen.entity_reference_indices);
    EXPECT_EQ(privileged.eligible_nobles, seen.eligible_nobles);

    // A projected decision has lost knowledge that `reveal` cannot manufacture.
    const Decision projected{splendor::observe(left, actor), DecisionPhase::Main};
    EXPECT_THROW(splendor::reveal(projected), std::invalid_argument);
    EXPECT_THROW(splendor::reveal(Decision{projected}), std::invalid_argument);
}

}  // namespace

namespace {

// The engine plays any seat count; cppsml's two-seat feature contract refuses the rest at
// its boundary instead of encoding a wider table into two-seat rows.
TEST(ViewFeatures, OtherSeatCountsAreRejectedAtTheBoundary) {
    const Catalog catalog = load_catalog();
    const Decision decision{splendor::initial_state(catalog, 3, kMaxGamePlies, 5), DecisionPhase::Main};
    const std::vector<TurnChoice> choices = choices_of(decision, catalog);
    cppsml::EatFeatureRow row;
    EXPECT_THROW(
        cppsml::extract_eat_features(
            splendor::observe_actor(decision), choices, kMaxGamePlies, catalog, row),
        std::invalid_argument);
}

}  // namespace
