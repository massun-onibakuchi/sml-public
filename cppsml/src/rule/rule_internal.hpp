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

// The rule policies' shared depth-zero economics, scoring helpers and per-contract laws.
// `rule_policy.cpp` validates a policy and its decision once, then calls the law.
namespace cppsml::internal {

inline ValidationResult invalid(std::string message) {
    return ValidationResult{false, std::move(message)};
}

// The laws, over `decision`, the acting seat's own view of a valid MAIN or CLEANUP decision
// of a two-seat game, and its nonempty legal `choices`, under a valid configuration.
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

// A softmax at `temperature` as float32 renormalized in float64. A choice outside
// the support carries log-mass -infinity, so it contributes exactly zero throughout.
inline constexpr double kOutsideSupport = -std::numeric_limits<double>::infinity();
std::vector<float> softmax_float(std::vector<double> logits, double temperature);

inline bool is_buy(const Primary& primary) noexcept {
    return primary.family == PrimaryFamily::BuyVisible
        || primary.family == PrimaryFamily::BuyReserved;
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

// The prestige of the first visible noble, in slot order, that `player` could claim with
// `bought_card`'s bonus, skipping `excluded_slot`: at most one is claimed per purchase.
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

// The nobles a MAIN choice's turn may claim at its CLEANUP: each of its eligible nobles, or
// one absent claim when none is eligible. A rule policy values a MAIN choice by the best of
// these claims, the one its own CLEANUP would make.
struct NobleOptions {
    std::array<std::optional<std::uint8_t>, kMaxVisibleNobles> slots{};
    std::size_t size{};

    explicit NobleOptions(const TurnChoice& choice) {
        for (std::uint8_t slot = 0; slot < kMaxVisibleNobles; ++slot) {
            if (contains(choice.eligible_nobles, slot)) slots[size++] = slot;
        }
        if (size == 0) size = 1;
    }
    const std::optional<std::uint8_t>* begin() const noexcept { return slots.data(); }
    const std::optional<std::uint8_t>* end() const noexcept { return slots.data() + size; }
};

// The most prestige a MAIN choice's turn adds to its actor: its purchase's card and the
// best noble it may claim.
std::uint16_t reachable_prestige(
    const State& state,
    const Catalog& catalog,
    const TurnChoice& choice);

using Bank = std::array<std::uint8_t, kTokenColorCount>;

struct Acquisition {
    bool reachable{};
    double turns{};
    int residual{};  // colored tokens still to take from the bank
};

// Turns to afford one card. The binding constraint is per color, not the token total: a
// different-color take supplies one of a color, a same-color take two while the bank still
// holds four, and a color the bank cannot supply needs one reserve turn per gold.
Acquisition acquisition(const Bank& bank, const PlayerState& player, const Card& card);

// The actor and bank after a MAIN primary's deterministic token, reserve, and purchase
// effects, with the noble its turn claims (`noble_slot`), or after a CLEANUP's return and
// noble. A refill or blind draw is unknown and left out.
struct Outlook {
    Bank bank{};
    PlayerState player;
    std::optional<std::uint16_t> bought;
    std::optional<std::uint16_t> secured;
    double realized{};  // prestige the turn scores: a purchase's card and its noble
};

Outlook main_outlook(
    const State& state,
    const Catalog& catalog,
    const Primary& primary,
    std::optional<std::uint8_t> noble_slot);

Outlook cleanup_outlook(const State& state, const Catalog& catalog, const TurnChoice& cleanup);

// True when the opponent can afford the card `primary` targets and reach the target score
// with it on their next turn.
bool denies_immediate_win(
    const State& state,
    const Catalog& catalog,
    const Primary& primary);

// The seat that is not the starting player closes the game whenever the endgame is already
// triggered or its own turn (a purchase or a noble claim, which follows any action) reaches
// the target, so that turn has an exact outcome: +1 when the actor wins, 0 for a draw, -1
// for a loss. A MAIN choice is worth its best cleanup. Empty when the choice does not end
// the game.
std::optional<int> closing_outcome(
    const Decision& decision,
    const TurnChoice& choice,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

}  // namespace cppsml::internal
