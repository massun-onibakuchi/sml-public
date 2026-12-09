#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/rule/rule_policy.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cppsml::internal {

inline ValidationResult invalid(std::string message) {
    return ValidationResult{false, std::move(message)};
}

std::string_view rule_policy_contract(const RulePolicy& policy) noexcept;

// Preconditions: own-view valid MAIN/CLEANUP two-seat decision, nonempty `choices`, valid
// config.
std::vector<float> teacher_law(
    const Decision& decision, std::uint32_t max_game_plies, const Catalog& catalog,
    std::span<const TurnChoice> choices, const TeacherConfig& config);
std::vector<float> point_rush_law(
    const Decision& decision, std::uint32_t max_game_plies, const Catalog& catalog,
    std::span<const TurnChoice> choices, const PointRushConfig& config);
std::vector<float> reserve_anchor_law(
    const Decision& decision, std::uint32_t max_game_plies, const Catalog& catalog,
    std::span<const TurnChoice> choices, const ReserveAnchorConfig& config);
std::vector<float> opponent_denial_law(
    const Decision& decision, std::uint32_t max_game_plies, const Catalog& catalog,
    std::span<const TurnChoice> choices, const OpponentDenialConfig& config);

// Float32 softmax renormalized in float64; -infinity log-mass gives exactly zero.
inline constexpr double kOutsideSupport = -std::numeric_limits<double>::infinity();
std::vector<float> softmax_float(std::vector<double> logits, double temperature);

inline bool is_buy(const Primary& primary) noexcept {
    return primary.family == PrimaryFamily::BuyVisible
        || primary.family == PrimaryFamily::BuyReserved;
}

inline bool is_buy(const TurnChoice& choice) noexcept {
    if (!choice.is_main()) return false;
    const PrimaryFamily family = choice.family();
    return family == PrimaryFamily::BuyVisible || family == PrimaryFamily::BuyReserved;
}

struct CardCostSummary {
    std::array<std::uint8_t, kGemColorCount> need{};
    std::uint16_t discounted_cost{};
    std::uint16_t affordability_gap{};
    bool affordable{};
};

CardCostSummary card_cost_summary(const PlayerState& player, const Card& card) noexcept;

bool noble_claimable(
    const PlayerState& player,
    const Noble& noble,
    const Card& bought_card) noexcept;

// At most one per purchase.
std::uint16_t first_claimable_noble_prestige(
    const State& state,
    const Catalog& catalog,
    const PlayerState& player,
    const Card& bought_card,
    std::optional<std::uint8_t> excluded_slot = std::nullopt) noexcept;

std::vector<std::uint16_t> known_market_and_player_reserve_cards(
    const State& state,
    std::uint8_t seat);

inline std::uint16_t noble_prestige(
    const State& state,
    const Catalog& catalog,
    const std::optional<std::uint8_t> slot) {
    return slot ? catalog.noble(*state.noble_ids[*slot]).prestige : 0;
}

// One absent claim when none is eligible.
struct NobleOptions {
    std::array<std::optional<std::uint8_t>, kMaxVisibleNobles> slots{};
    std::size_t size{};

    explicit NobleOptions(const TurnChoice& choice) {
        const std::uint8_t eligible = choice.eligible_nobles();
        for (std::uint8_t slot = 0; slot < kMaxVisibleNobles; ++slot) {
            if (contains(eligible, slot)) slots[size++] = slot;
        }
        if (size == 0) size = 1;
    }
    const std::optional<std::uint8_t>* begin() const noexcept { return slots.data(); }
    const std::optional<std::uint8_t>* end() const noexcept { return slots.data() + size; }
};

std::uint16_t reachable_prestige(
    const State& state,
    const Catalog& catalog,
    const TurnChoice& choice);

using Bank = std::array<std::uint8_t, kTokenColorCount>;

struct Acquisition {
    bool reachable{};
    double turns{};
    int residual{};
};

// Turns to afford a card, per color: a mixed take gives one, a same-color take two while the
// bank holds four, an unsuppliable color one reserve turn per gold.
Acquisition acquisition(const Bank& bank, const PlayerState& player, const Card& card);

// State after a MAIN primary's deterministic effects plus `noble_slot`, or a CLEANUP; refills
// unknown.
struct Outlook {
    Bank bank{};
    PlayerState player;
    std::optional<std::uint16_t> bought;
    std::optional<std::uint16_t> secured;
    double realized{};
};

Outlook main_outlook(
    const State& state,
    const Catalog& catalog,
    const Primary& primary,
    std::optional<std::uint8_t> noble_slot);

Outlook cleanup_outlook(const State& state, const Catalog& catalog, const TurnChoice& cleanup);

bool denies_immediate_win(
    const State& state,
    const Catalog& catalog,
    const Primary& primary);

// +1/0/-1 when the turn closes the game; MAIN takes its best cleanup.
std::optional<int> closing_outcome(
    const Decision& decision,
    const TurnChoice& choice,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

}  // namespace cppsml::internal
