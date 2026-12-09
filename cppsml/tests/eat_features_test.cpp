#include "cppsml/eat/features.hpp"
#include "eat/features_internal.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/common/game.hpp"

#include <gtest/gtest.h>

#include <bit>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// Independent restatement of the two-seat layout.
constexpr std::size_t kSeatColumnBase = 5;
constexpr std::size_t kZoneColumnBase = 7;
constexpr std::size_t kTokenColumnBase = 10;
constexpr std::size_t kBonusColumnBase = 16;
constexpr std::size_t kPrestigeColumn = 21;
constexpr std::size_t kReserveCountColumn = 22;
constexpr std::size_t kTierColumnBase = 23;
constexpr std::size_t kBonusColorColumnBase = 26;
constexpr std::size_t kCostColumnBase = 31;
constexpr std::size_t kRequirementColumnBase = 36;
constexpr std::size_t kStartingPlayerColumn = 41;
constexpr std::size_t kConcealedColumn = 42;
constexpr std::size_t kPoolSizeColumn = 43;
constexpr std::size_t kDeckCountColumn = 44;
constexpr std::size_t kActorReserveRowBase = 18;
constexpr std::size_t kOtherReserveRowBase = 21;
constexpr std::size_t kTierRowBase = 24;
constexpr std::size_t kEntityCount = 27;
constexpr std::array<float, splendor::kTokenColorCount> kSupply{4, 4, 4, 4, 4, 5};
static_assert(kEntityCount == cppsml::kEatEntityCount && kTierRowBase == cppsml::kEatTierRowBase);
static_assert(kDeckCountColumn + 1 == cppsml::kEatEntityWidth);
static_assert(kSeatColumnBase == cppsml::kEatSeatColumnBase && kZoneColumnBase == cppsml::kEatZoneColumnBase);
static_assert(kTierColumnBase == cppsml::kEatTierColumnBase && kStartingPlayerColumn == cppsml::kEatStartingPlayerColumn);
static_assert(kConcealedColumn == cppsml::kEatConcealedColumn && kPoolSizeColumn == cppsml::kEatPoolSizeColumn);

splendor::Catalog load_catalog() {
    return splendor::Catalog::load(
        CPPSML_CATALOG);
}

splendor::Decision main_decision(const splendor::State& state) {
    return splendor::Decision{state, splendor::DecisionPhase::Main};
}

std::vector<splendor::TurnChoice> main_choices(
    const splendor::State& state,
    const std::uint32_t max_game_plies,
    const splendor::Catalog& catalog) {
    return splendor::decision_choices(main_decision(state), max_game_plies, catalog);
}

cppsml::EatFeatureRow extract(
    const splendor::Decision& decision,
    const std::vector<splendor::TurnChoice>& choices,
    const std::uint32_t max_game_plies,
    const splendor::Catalog& catalog) {
    cppsml::EatFeatureRow row;
    cppsml::extract_eat_features(
        splendor::observe_actor(decision), choices, max_game_plies, catalog, row);
    return row;
}

cppsml::EatFeatureRow extract_generated(
    const splendor::State& state,
    const std::uint32_t max_game_plies,
    const splendor::Catalog& catalog) {
    return extract(
        main_decision(state), main_choices(state, max_game_plies, catalog), max_game_plies,
        catalog);
}

splendor::State reserve_for_each_player(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint32_t turns = 2) {
    splendor::Decision decision{
        splendor::initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 2468),
        splendor::DecisionPhase::Main};
    const splendor::detail::EpisodeSeeds seeds(3000);
    while (decision.state.game_ply < turns) {
        const std::vector<splendor::TurnChoice> choices =
            splendor::decision_choices(decision, max_game_plies, catalog);
        auto chosen = choices.begin();
        if (decision.phase == splendor::DecisionPhase::Main) {
            chosen = std::find_if(choices.begin(), choices.end(), [](const auto& choice) {
                return choice.family() == splendor::PrimaryFamily::ReserveVisible;
            });
            EXPECT_NE(chosen, choices.end());
        }
        EXPECT_FALSE(
            splendor::detail::play_choice(decision, *chosen, seeds, max_game_plies, catalog));
    }
    return decision.state;
}

splendor::State purchasing_actor_state(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies) {
    splendor::State state = reserve_for_each_player(
        catalog, max_game_plies, 4);
    splendor::PlayerState& actor = state.players[state.current_player];
    actor.bonuses.fill(5);
    actor.purchased_cards = 25;
    for (std::size_t i = 0; i < 25; ++i) state.unknown_card_ids.erase(state.unknown_card_ids.front());
    return state;
}

struct EngineeredPurchase {
    splendor::State state;
    std::uint16_t card_id{};
    std::array<std::uint8_t, splendor::kTokenColorCount> payment{};
};

// Actor lacks one bonus per colour of the card and holds exactly the gap, so payment is known.
EngineeredPurchase engineered_purchase(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies) {
    EngineeredPurchase engineered;
    engineered.state = splendor::initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 7);
    splendor::State& state = engineered.state;
    engineered.card_id =
        *state.market_card_ids[splendor::kMarketSlotCount - 1];
    const splendor::Card& card = catalog.card(engineered.card_id);
    splendor::PlayerState& actor = state.players[state.current_player];
    std::size_t purchased = 0;
    for (std::size_t color = 0; color < splendor::kGemColorCount; ++color) {
        if (card.cost[color] == 0) continue;
        actor.bonuses[color] = static_cast<std::uint8_t>(card.cost[color] - 1);
        purchased += actor.bonuses[color];
        actor.tokens[color] = 1;
        engineered.payment[color] = 1;
    }
    actor.purchased_cards = static_cast<std::uint8_t>(purchased);
    for (std::size_t i = 0; i < purchased; ++i) state.unknown_card_ids.erase(state.unknown_card_ids.front());
    for (std::size_t color = 0; color < splendor::kTokenColorCount; ++color) {
        state.bank_tokens[color] = static_cast<std::uint8_t>(
            kSupply[color] - static_cast<float>(actor.tokens[color]));
    }
    return engineered;
}

using CandidateEntry = std::tuple<
    std::array<float, cppsml::kEatCandidateWidth>,
    std::array<std::int64_t, cppsml::kEatReferenceWidth>,
    std::array<bool, cppsml::kVisibleNobleCount>>;

// Order-insensitive: collection order may permute candidates.
std::vector<CandidateEntry> sorted_candidates(const cppsml::EatFeatureRow& features) {
    std::vector<CandidateEntry> entries;
    entries.reserve(features.candidate_action_tokens.size());
    for (std::size_t index = 0; index < features.candidate_action_tokens.size(); ++index) {
        entries.emplace_back(
            features.candidate_action_tokens[index],
            features.entity_reference_indices[index],
            features.eligible_nobles[index]);
    }
    std::sort(entries.begin(), entries.end());
    return entries;
}

struct ReferenceCoverage {
    std::size_t market_targets{};
    std::size_t reserve_targets{};
    std::size_t tier_targets{};
    std::size_t null_targets{};
    std::size_t nobles{};
    std::size_t null_nobles{};
};

ReferenceCoverage check_references(
    const splendor::State& state,
    const splendor::Catalog& catalog,
    const std::vector<splendor::TurnChoice>& choices,
    const cppsml::EatFeatureRow& features) {
    using namespace cppsml;
    ReferenceCoverage coverage;
    EXPECT_EQ(features.entity_reference_indices.size(), choices.size());
    EXPECT_EQ(features.candidate_action_tokens.size(), choices.size());
    EXPECT_EQ(features.eligible_nobles.size(), choices.size());
    EXPECT_EQ(features.decision_context, (std::array<float, kEatDecisionContextWidth>{1.0F, 0.0F}));
    const PlayerState& actor = state.players[state.current_player];
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const Primary candidate = choices[index].primary();
        const auto& reference = features.entity_reference_indices[index];

        const bool blind = candidate.family == PrimaryFamily::ReserveBlind;
        EXPECT_EQ(
            reference[0] != kEatNullReference, candidate.target_card_id.has_value() || blind)
            << "target reference presence for candidate " << index;
        if (blind) {
            const auto row_index = static_cast<std::size_t>(reference[0]);
            EXPECT_EQ(row_index, kTierRowBase + *candidate.source_tier - 1);
            EXPECT_FLOAT_EQ(
                features.entity_tokens[row_index]
                    [kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Tier)],
                1.0F);
            ++coverage.tier_targets;
        } else if (!candidate.target_card_id) {
            ++coverage.null_targets;
        } else {
            const std::size_t row_index = static_cast<std::size_t>(reference[0]);
            const bool market_block = row_index >= kEatMarketRowBase
                && row_index < kEatMarketRowBase + kMarketSlotCount;
            const bool reserve_block = row_index >= kActorReserveRowBase
                && row_index < kActorReserveRowBase + kReserveSlotsPerPlayer;
            EXPECT_TRUE(market_block || reserve_block)
                << "target row " << row_index << " for candidate " << index;
            if (market_block || reserve_block) {
                const std::uint16_t card_id = *candidate.target_card_id;
                const bool in_market = std::find(
                    state.market_card_ids.begin(),
                    state.market_card_ids.end(),
                    std::optional<std::uint16_t>{card_id})
                    != state.market_card_ids.end();
                const bool in_reserve = std::any_of(
                    actor.reserves.begin(), actor.reserves.end(),
                    [&](const auto& reserve) { return reserve && reserve->card_id == card_id; });
                EXPECT_EQ(market_block, in_market) << "candidate " << index;
                EXPECT_EQ(reserve_block, in_reserve) << "candidate " << index;
                EXPECT_TRUE(features.entity_masks[row_index]) << "candidate " << index;
                const auto& row = features.entity_tokens[row_index];
                const Card& card = catalog.card(card_id);
                EXPECT_FLOAT_EQ(
                    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Card)],
                    1.0F);
                const CardZone zone = in_market ? CardZone::Market : CardZone::Reserve;
                EXPECT_FLOAT_EQ(
                    row[kEatZoneColumnBase + static_cast<std::size_t>(zone)], 1.0F);
                EXPECT_FLOAT_EQ(row[kSeatColumnBase], in_reserve ? 1.0F : 0.0F);
                EXPECT_FLOAT_EQ(row[kSeatColumnBase + 1], 0.0F);
                for (std::size_t tier = 0; tier < kTierCount; ++tier) {
                    EXPECT_FLOAT_EQ(
                        row[kEatTierColumnBase + tier],
                        tier + 1 == static_cast<std::size_t>(card.tier) ? 1.0F : 0.0F);
                }
                for (std::size_t color = 0; color < kGemColorCount; ++color) {
                    EXPECT_FLOAT_EQ(
                        row[kBonusColorColumnBase + color],
                        color == static_cast<std::size_t>(card.bonus) ? 1.0F : 0.0F);
                    EXPECT_FLOAT_EQ(
                        row[kCostColumnBase + color], card.cost[color] / 7.0F);
                }
                EXPECT_FLOAT_EQ(row[kPrestigeColumn], card.prestige / 15.0F);
                if (market_block) ++coverage.market_targets;
                if (reserve_block) ++coverage.reserve_targets;
            }
        }

        EXPECT_EQ(reference[1], kEatNullReference) << "MAIN row " << index << " names a noble";
        const auto& eligible = features.eligible_nobles[index];
        const std::size_t count = static_cast<std::size_t>(
            std::count(eligible.begin(), eligible.end(), true));
        EXPECT_EQ(count, static_cast<std::size_t>(std::popcount(choices[index].eligible_nobles())));
        if (count == 0) ++coverage.null_nobles;
        for (std::uint8_t slot = 0; slot < kVisibleNobleCount; ++slot) {
            if (!contains(choices[index].eligible_nobles(), slot)) continue;
            const Noble& noble = catalog.noble(*state.noble_ids[slot]);
            std::size_t matches = 0;
            for (std::size_t row = 0; row < kVisibleNobleCount; ++row) {
                if (!eligible[row]) continue;
                EXPECT_TRUE(features.entity_masks[kEatNobleRowBase + row]);
                const auto& tokens = features.entity_tokens[kEatNobleRowBase + row];
                bool same = true;
                for (std::size_t color = 0; color < kGemColorCount; ++color) {
                    same = same
                        && tokens[kRequirementColumnBase + color]
                            == noble.requirements[color] / 7.0F;
                }
                matches += same;
            }
            EXPECT_EQ(matches, 1U);
            ++coverage.nobles;
        }
    }
    return coverage;
}

}

TEST(EatFeaturesTest, EncodesInitialStateEntityLayout) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 42);
    const EatFeatureRow features = extract_generated(
        state, max_game_plies, catalog);

    EXPECT_FLOAT_EQ(
        features.entity_tokens[kEatPlayerRowBase][kEatStartingPlayerColumn], 1.0F);
    EXPECT_FLOAT_EQ(
        features.entity_tokens[kEatPlayerRowBase + 1][kEatStartingPlayerColumn], 0.0F);
    for (std::size_t seat = 0; seat < kPlayerCount; ++seat) {
        const auto& row = features.entity_tokens[kEatPlayerRowBase + seat];
        EXPECT_FLOAT_EQ(row[kReserveCountColumn], 0.0F);
        EXPECT_FLOAT_EQ(row[kSeatColumnBase + seat], 1.0F);
        EXPECT_FLOAT_EQ(row[kSeatColumnBase + 1 - seat], 0.0F);
        for (std::size_t column = kEatTierColumnBase;
             column < kEatStartingPlayerColumn;
             ++column) {
            EXPECT_FLOAT_EQ(row[column], 0.0F)
                << "player row writes card/noble column " << column;
        }
    }

    const std::size_t noble_kind_column =
        kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Noble);
    for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
        const auto& row = features.entity_tokens[kEatNobleRowBase + slot];
        ASSERT_TRUE(features.entity_masks[kEatNobleRowBase + slot]);
        EXPECT_FLOAT_EQ(row[noble_kind_column], 1.0F);
        for (std::size_t column = 0; column < kRequirementColumnBase; ++column) {
            if (column == noble_kind_column) continue;
            EXPECT_FLOAT_EQ(row[column], 0.0F)
                << "noble row writes column " << column;
        }
        EXPECT_GT(
            std::count_if(
                row.begin() + static_cast<std::ptrdiff_t>(kRequirementColumnBase),
                row.begin()
                    + static_cast<std::ptrdiff_t>(
                        kRequirementColumnBase + kGemColorCount),
                [](const float value) { return value > 0.0F; }),
            0);
    }

    // 78 unknown cards are pool members, not rows.
    EXPECT_EQ(
        std::count(features.entity_masks.begin(), features.entity_masks.end(), true),
        21);
    for (std::size_t tier = 0; tier < kTierCount; ++tier) {
        const auto& row = features.entity_tokens[kTierRowBase + tier];
        ASSERT_TRUE(features.entity_masks[kTierRowBase + tier]);
        EXPECT_FLOAT_EQ(row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Tier)], 1.0F);
        EXPECT_FLOAT_EQ(row[kTierColumnBase + tier], 1.0F);
        const float size = tier == 0 ? 40.0F : tier == 1 ? 30.0F : 20.0F;
        EXPECT_FLOAT_EQ(row[kPoolSizeColumn], (size - 4.0F) / size);
        EXPECT_FLOAT_EQ(row[kDeckCountColumn], (size - 4.0F) / size);
    }
    const EatPoolCardTokens& pool = eat_pool_card_tokens(catalog);
    std::array<std::size_t, kTierCount> deck_tiers{};
    for (std::size_t card = 0; card < kCardCount; ++card) {
        const bool unknown = std::binary_search(
            state.unknown_card_ids.begin(), state.unknown_card_ids.end(),
            static_cast<std::uint16_t>(card));
        EXPECT_EQ(features.unknown_cards[card], unknown) << "card " << card;
        const auto& row = pool[card];
        EXPECT_FLOAT_EQ(
            row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Card)], 1.0F);
        EXPECT_FLOAT_EQ(
            row[kEatZoneColumnBase + static_cast<std::size_t>(CardZone::Unknown)], 1.0F);
        EXPECT_FLOAT_EQ(row[kTierColumnBase + catalog.card(static_cast<std::uint16_t>(card)).tier - 1], 1.0F);
        if (unknown) ++deck_tiers[catalog.card(static_cast<std::uint16_t>(card)).tier - 1];
    }
    EXPECT_EQ(deck_tiers, (std::array<std::size_t, kTierCount>{36, 26, 16}));
}

TEST(EatFeaturesTest, ReconstructsBankFromSupplyMinusBothPlayers) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 11);
    state.players[0].tokens = {2, 1, 0, 0, 0, 1};
    state.players[1].tokens = {1, 0, 2, 0, 0, 1};
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        state.bank_tokens[color] = static_cast<std::uint8_t>(
            kSupply[color] - static_cast<float>(state.players[0].tokens[color])
            - static_cast<float>(state.players[1].tokens[color]));
    }
    const EatFeatureRow features = extract_generated(
        state, max_game_plies, catalog);

    const auto& bank = features.entity_tokens[kEatBankRow];
    const auto& actor = features.entity_tokens[kEatPlayerRowBase];
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        EXPECT_FLOAT_EQ(
            bank[kTokenColumnBase + color],
            static_cast<float>(state.bank_tokens[color]) / 7.0F);
        EXPECT_FLOAT_EQ(
            actor[kTokenColumnBase + color],
            static_cast<float>(state.players[state.current_player].tokens[color])
                / 7.0F);
    }
    EXPECT_FLOAT_EQ(bank[kBonusColumnBase], 0.0F);
}

TEST(EatFeaturesTest, EncodesNetTokenDeltaOnRawEngineValues) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const EngineeredPurchase engineered = engineered_purchase(catalog, max_game_plies);
    const State& state = engineered.state;
    const std::vector<TurnChoice> choices = main_choices(state, max_game_plies, catalog);
    const auto found = std::find_if(choices.begin(), choices.end(), [&](const auto& choice) {
        return choice.family() == PrimaryFamily::BuyVisible
            && choice.target_card_id() == engineered.card_id;
    });
    ASSERT_NE(found, choices.end());
    const Primary purchase = found->primary();
    EXPECT_EQ(purchase.payment, engineered.payment);
    EXPECT_NE(
        std::count(engineered.payment.begin(), engineered.payment.end(), 0),
        static_cast<std::ptrdiff_t>(kTokenColorCount));

    const std::size_t candidate_index =
        static_cast<std::size_t>(std::distance(choices.begin(), found));
    const EatFeatureRow features =
        extract(main_decision(state), choices, max_game_plies, catalog);
    const auto& row = features.candidate_action_tokens[candidate_index];

    EXPECT_FLOAT_EQ(
        row[kEatEffectColumnBase + static_cast<std::size_t>(CandidateEffect::Buy)], 1.0F);
    EXPECT_FLOAT_EQ(
        row[kEatEffectColumnBase + static_cast<std::size_t>(CandidateEffect::Reserve)],
        0.0F);
    EXPECT_FLOAT_EQ(
        row[kEatEffectColumnBase
            + static_cast<std::size_t>(CandidateEffect::ResourceOnly)],
        0.0F);
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        const float net = static_cast<float>(
            static_cast<int>(purchase.token_delta[color])
            - static_cast<int>(purchase.payment[color]));
        EXPECT_FLOAT_EQ(row[kEatNetTokenColumnBase + color], net / 7.0F)
            << "purchase net token delta for color " << color;
    }

    // Takes carry no payment, pinning the shared token scale.
    const auto take_choice = std::find_if(choices.begin(), choices.end(), [](const auto& choice) {
        return choice.family() == PrimaryFamily::Take;
    });
    ASSERT_NE(take_choice, choices.end());
    const Primary take = take_choice->primary();
    const auto& take_row = features.candidate_action_tokens[
        static_cast<std::size_t>(std::distance(choices.begin(), take_choice))];
    EXPECT_FLOAT_EQ(
        take_row[kEatEffectColumnBase
                 + static_cast<std::size_t>(CandidateEffect::ResourceOnly)],
        1.0F);
    std::size_t gained = 0;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        const int net = static_cast<int>(take.token_delta[color])
            - static_cast<int>(take.payment[color]);
        EXPECT_FLOAT_EQ(
            take_row[kEatNetTokenColumnBase + color], static_cast<float>(net) / 7.0F)
            << "take net token delta for color " << color;
        if (net != 0) ++gained;
    }
    EXPECT_GT(gained, 0U);
}

TEST(EatFeaturesTest, MapsCandidateFamiliesToEffectTypes) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const State state = purchasing_actor_state(catalog, max_game_plies);
    const std::vector<TurnChoice> choices = main_choices(state, max_game_plies, catalog);
    const EatFeatureRow features =
        extract(main_decision(state), choices, max_game_plies, catalog);

    std::size_t buy_visible = 0;
    std::size_t buy_reserved = 0;
    std::size_t reserves = 0;
    std::size_t blinds = 0;
    std::size_t resource_only = 0;
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const PrimaryFamily family = choices[index].family();
        const auto& row = features.candidate_action_tokens[index];
        const bool buy = family == PrimaryFamily::BuyVisible
            || family == PrimaryFamily::BuyReserved;
        const bool blind = family == PrimaryFamily::ReserveBlind;
        const bool reserve = family == PrimaryFamily::ReserveVisible || blind;
        EXPECT_FLOAT_EQ(
            row[kEatEffectColumnBase + static_cast<std::size_t>(CandidateEffect::Buy)],
            buy ? 1.0F : 0.0F) << "candidate " << index;
        EXPECT_FLOAT_EQ(
            row[kEatEffectColumnBase
                + static_cast<std::size_t>(CandidateEffect::Reserve)],
            reserve ? 1.0F : 0.0F) << "candidate " << index;
        EXPECT_FLOAT_EQ(
            row[kEatEffectColumnBase
                + static_cast<std::size_t>(CandidateEffect::ResourceOnly)],
            buy || reserve ? 0.0F : 1.0F) << "candidate " << index;
        const auto& references = features.entity_reference_indices[index];
        if (blind) {
            EXPECT_EQ(
                references[kEatTargetReference],
                static_cast<std::int64_t>(kTierRowBase + *choices[index].source_tier() - 1))
                << "candidate " << index;
        }
        if (family == PrimaryFamily::BuyVisible) ++buy_visible;
        if (family == PrimaryFamily::BuyReserved) ++buy_reserved;
        if (reserve) ++reserves;
        if (blind) ++blinds;
        if (!buy && !reserve && !blind) ++resource_only;
    }
    EXPECT_GT(buy_visible, 0U);
    EXPECT_GT(buy_reserved, 0U);
    EXPECT_GT(reserves, 0U);
    EXPECT_EQ(blinds, 3U);
    EXPECT_GT(resource_only, 0U);
}

TEST(EatFeaturesTest, ResolvesCandidateReferencesToMatchingEntityRows) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;

    const State initial = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 42);
    const std::vector<TurnChoice> initial_choices = main_choices(initial, max_game_plies, catalog);
    const ReferenceCoverage opening = check_references(
        initial,
        catalog,
        initial_choices,
        extract(main_decision(initial), initial_choices, max_game_plies, catalog));
    EXPECT_GT(opening.market_targets, 0U);
    EXPECT_EQ(opening.reserve_targets, 0U);
    EXPECT_EQ(opening.tier_targets, 3U);
    EXPECT_GT(opening.null_targets, 0U);
    EXPECT_EQ(opening.nobles, 0U);
    EXPECT_GT(opening.null_nobles, 0U);

    const State state = purchasing_actor_state(catalog, max_game_plies);
    const std::vector<TurnChoice> choices = main_choices(state, max_game_plies, catalog);
    const ReferenceCoverage rich = check_references(
        state,
        catalog,
        choices,
        extract(main_decision(state), choices, max_game_plies, catalog));
    EXPECT_GT(rich.market_targets, 0U);
    EXPECT_GT(rich.reserve_targets, 0U);
    EXPECT_GT(rich.null_targets, 0U);
    EXPECT_GT(rich.nobles, 0U);
}

TEST(EatFeaturesTest, RemapsReferencesUnderCollectionOrderAndSeatSwap) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const State state = purchasing_actor_state(catalog, max_game_plies);
    const EatFeatureRow original = extract_generated(
        state, max_game_plies, catalog);

    State permuted = state;
    for (std::size_t tier = 0; tier < kTierCount; ++tier) {
        const auto begin = permuted.market_card_ids.begin()
            + static_cast<std::ptrdiff_t>(tier * kMarketSlotsPerTier);
        std::rotate(begin, begin + 1, begin + kMarketSlotsPerTier);
    }
    std::rotate(
        permuted.noble_ids.begin(),
        permuted.noble_ids.begin() + 1,
        permuted.noble_ids.begin() + kVisibleNobleCount);
    for (auto& player : seated(permuted)) {
        std::swap(player.reserves[0], player.reserves[1]);
    }
    const EatFeatureRow reordered = extract_generated(
        permuted, max_game_plies, catalog);
    EXPECT_EQ(reordered.entity_masks, original.entity_masks);
    EXPECT_EQ(reordered.entity_tokens, original.entity_tokens);
    EXPECT_EQ(sorted_candidates(reordered), sorted_candidates(original));

    State seat_swapped = state;
    std::swap(seat_swapped.players[0], seat_swapped.players[1]);
    seat_swapped.current_player = static_cast<std::uint8_t>(1 - state.current_player);
    seat_swapped.starting_player = static_cast<std::uint8_t>(1 - state.starting_player);
    if (state.endgame_trigger_player) {
        seat_swapped.endgame_trigger_player =
            static_cast<std::uint8_t>(1 - *state.endgame_trigger_player);
    }
    const EatFeatureRow relative = extract_generated(
        seat_swapped, max_game_plies, catalog);
    EXPECT_EQ(relative.entity_masks, original.entity_masks);
    EXPECT_EQ(relative.entity_tokens, original.entity_tokens);
    EXPECT_EQ(relative.unknown_cards, original.unknown_cards);
    EXPECT_EQ(sorted_candidates(relative), sorted_candidates(original));
}

TEST(EatFeaturesTest, TrajectoryIdsNameTheActualFeatureRowsIncludingOtherVisibleReserves) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t plies = 60;
    State state = reserve_for_each_player(catalog, plies, 2 * cppsml::kPlayerCount);
    const auto other = next_seat(state, state.current_player);
    // Public and private reserve in one opponent block, slots out of order.
    state.players[other].reserves[0]->concealed = true;
    std::swap(state.players[other].reserves.front(), state.players[other].reserves.back());
    const auto decision = main_decision(state);
    const auto view = observe_actor(decision);
    const auto ids = eat_target_ids(view, catalog);
    const auto features = extract_generated(state, plies, catalog);
    const auto& cards = eat_pool_card_tokens(catalog);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto entity = i + kEatMarketRowBase;
        const auto& row = features.entity_tokens[entity];
        const bool hidden =
            entity >= internal::eat_reserve_row_base(1) && row[kEatConcealedColumn] != 0;
        if (!features.entity_masks[entity] || hidden) {
            EXPECT_EQ(ids[i], -1) << entity;
        } else if (entity >= kEatNobleRowBase && entity < kEatReserveRowBase) {
            ASSERT_GE(ids[i], 0);
            const auto& req = catalog.noble(ids[i]).requirements;
            for (std::size_t c = 0; c < req.size(); ++c) EXPECT_FLOAT_EQ(row[kEatRequirementColumnBase + c], req[c] / 7.0F);
        } else {
            ASSERT_GE(ids[i], 0);
            // Compare against the id-indexed pool table, independent of ranking.
            const auto& card = cards.at(ids[i]);
            EXPECT_EQ(row[kEatPrestigeColumn], card[kEatPrestigeColumn]);
            EXPECT_TRUE(std::equal(row.begin() + kEatTierColumnBase, row.begin() + kEatRequirementColumnBase,
                                   card.begin() + kEatTierColumnBase)) << entity;
        }
    }
}

TEST(EatFeaturesTest, DistinguishesEqualSizeDeckCompositions) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 99);
    State changed = state;
    const std::uint16_t market_id = *changed.market_card_ids[0];
    const std::uint8_t tier = catalog.card(market_id).tier;
    const auto deck = std::find_if(
        changed.unknown_card_ids.begin(),
        changed.unknown_card_ids.end(),
        [&](const std::uint16_t id) { return catalog.card(id).tier == tier; });
    ASSERT_NE(deck, changed.unknown_card_ids.end());
    changed.market_card_ids[0] = *deck;
    changed.unknown_card_ids.erase(*deck);
    changed.unknown_card_ids.insert(market_id);

    const EatFeatureRow original = extract_generated(
        state, max_game_plies, catalog);
    const EatFeatureRow replacement = extract_generated(
        changed, max_game_plies, catalog);
    EXPECT_EQ(replacement.entity_masks, original.entity_masks);
    EXPECT_NE(replacement.unknown_cards, original.unknown_cards);
}

TEST(EatFeaturesTest, OrdersEntityBlocksCanonicallyAndMasksOnlyOccupiedRows) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const State state = reserve_for_each_player(
        catalog, max_game_plies, 4);
    for (const PlayerState& player : seated(state)) {
        ASSERT_EQ(reserve_count(player), std::size_t{2});
    }

    const EatFeatureRow features = extract_generated(
        state, max_game_plies, catalog);
    const auto block_sorted = [&](const std::size_t offset, const std::size_t count) {
        const auto begin = features.entity_tokens.begin()
            + static_cast<std::ptrdiff_t>(offset);
        return std::is_sorted(begin, begin + static_cast<std::ptrdiff_t>(count));
    };
    EXPECT_TRUE(block_sorted(kActorReserveRowBase, 2));
    EXPECT_TRUE(block_sorted(kOtherReserveRowBase, 2));

    for (const std::size_t offset : {kActorReserveRowBase, kOtherReserveRowBase}) {
        for (std::size_t slot = 0; slot < kReserveSlotsPerPlayer; ++slot) {
            EXPECT_EQ(features.entity_masks[offset + slot], slot < 2)
                << "reserve row " << offset + slot;
            if (slot >= 2) {
                EXPECT_EQ(
                    features.entity_tokens[offset + slot],
                    (std::array<float, kEatEntityWidth>{}))
                    << "padding row " << offset + slot;
            }
        }
    }

    State permuted = state;
    for (PlayerState& player : permuted.players) {
        std::swap(player.reserves[0], player.reserves[1]);
    }
    const EatFeatureRow reordered = extract_generated(
        permuted, max_game_plies, catalog);
    EXPECT_EQ(reordered.entity_tokens, features.entity_tokens);
    EXPECT_EQ(reordered.entity_masks, features.entity_masks);
}

TEST(EatFeaturesTest, EncodesCleanupRowsWithTheirChosenNoble) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const State state = purchasing_actor_state(catalog, max_game_plies);
    const Decision root = main_decision(state);
    const std::vector<TurnChoice> mains = main_choices(state, max_game_plies, catalog);
    const auto reserve = std::find_if(mains.begin(), mains.end(), [](const auto& choice) {
        return choice.family() == PrimaryFamily::ReserveVisible;
    });
    ASSERT_NE(reserve, mains.end());
    const MainOutcome outcome = apply_main(root, *reserve, max_game_plies, catalog);
    ASSERT_TRUE(outcome.awaiting_draw());
    const TurnStep step = resolve_main(
        outcome, outcome.outcome_card_ids.front(), max_game_plies, catalog);
    ASSERT_EQ(step.decision.phase, DecisionPhase::Cleanup);
    const std::vector<TurnChoice> cleanups =
        decision_choices(step.decision, max_game_plies, catalog);
    ASSERT_GT(cleanups.size(), 1U);
    const EatFeatureRow features =
        extract(step.decision, cleanups, max_game_plies, catalog);
    EXPECT_EQ(features.decision_context, (std::array<float, kEatDecisionContextWidth>{0.0F, 1.0F}));
    std::set<std::int64_t> nobles;
    for (std::size_t index = 0; index < cleanups.size(); ++index) {
        const auto& row = features.candidate_action_tokens[index];
        EXPECT_FLOAT_EQ(
            row[kEatEffectColumnBase + static_cast<std::size_t>(CandidateEffect::ResourceOnly)],
            1.0F);
        for (std::size_t color = 0; color < kTokenColorCount; ++color) {
            EXPECT_FLOAT_EQ(
                row[kEatNetTokenColumnBase + color],
                -static_cast<float>(cleanups[index].returned(color)) / 7.0F);
        }
        EXPECT_EQ(features.entity_reference_indices[index][0], kEatNullReference);
        EXPECT_EQ(
            features.eligible_nobles[index], (std::array<bool, kVisibleNobleCount>{}));
        ASSERT_TRUE(cleanups[index].noble_slot().has_value());
        const std::int64_t noble = features.entity_reference_indices[index][1];
        ASSERT_GE(noble, static_cast<std::int64_t>(kEatNobleRowBase));
        nobles.insert(noble);
    }
    EXPECT_EQ(nobles.size(), cleanups.size());
    const EatFeatureRow before = extract_generated(state, max_game_plies, catalog);
    EXPECT_EQ(
        std::count(features.entity_masks.begin(), features.entity_masks.end(), true),
        std::count(before.entity_masks.begin(), before.entity_masks.end(), true) + 1);
    EXPECT_EQ(
        std::count(features.unknown_cards.begin(), features.unknown_cards.end(), true) + 1,
        std::count(before.unknown_cards.begin(), before.unknown_cards.end(), true));
}

// Reused rows must equal fresh extraction (no residue from wider MAIN, CLEANUP or poison).
TEST(EatFeaturesTest, ReusedRowMatchesFreshExtraction) {
    using namespace cppsml;
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 60;
    const State state = purchasing_actor_state(catalog, max_game_plies);
    const Decision root = main_decision(state);
    const std::vector<TurnChoice> mains = main_choices(state, max_game_plies, catalog);
    const auto reserve = std::find_if(mains.begin(), mains.end(), [](const auto& choice) {
        return choice.family() == PrimaryFamily::ReserveVisible;
    });
    ASSERT_NE(reserve, mains.end());
    const MainOutcome outcome = apply_main(root, *reserve, max_game_plies, catalog);
    const TurnStep step = resolve_main(
        outcome, outcome.outcome_card_ids.front(), max_game_plies, catalog);
    ASSERT_EQ(step.decision.phase, DecisionPhase::Cleanup);
    const std::vector<TurnChoice> cleanups =
        decision_choices(step.decision, max_game_plies, catalog);
    ASSERT_LT(cleanups.size(), mains.size());

    const auto expect_same = [](const EatFeatureRow& actual, const EatFeatureRow& expected) {
        for (std::size_t entity = 0; entity < kEatEntityCount; ++entity) {
            EXPECT_EQ(actual.entity_tokens[entity], expected.entity_tokens[entity])
                << "entity " << entity;
        }
        EXPECT_EQ(actual.entity_masks, expected.entity_masks);
        EXPECT_EQ(actual.unknown_cards, expected.unknown_cards);
        EXPECT_EQ(actual.decision_context, expected.decision_context);
        EXPECT_EQ(actual.candidate_action_tokens, expected.candidate_action_tokens);
        EXPECT_EQ(actual.entity_reference_indices, expected.entity_reference_indices);
        EXPECT_EQ(actual.eligible_nobles, expected.eligible_nobles);
    };
    EatFeatureRow reused;
    for (auto& entity : reused.entity_tokens) entity.fill(std::numeric_limits<float>::quiet_NaN());
    reused.entity_masks.fill(true);
    reused.unknown_cards.fill(true);
    reused.decision_context = {1.0F, 1.0F};
    extract_eat_features(observe_actor(root), mains, max_game_plies, catalog, reused);
    expect_same(reused, extract(root, mains, max_game_plies, catalog));
    extract_eat_features(observe_actor(step.decision), cleanups, max_game_plies, catalog, reused);
    expect_same(reused, extract(step.decision, cleanups, max_game_plies, catalog));
    extract_eat_features(observe_actor(root), mains, max_game_plies, catalog, reused);
    expect_same(reused, extract(root, mains, max_game_plies, catalog));
}
