#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cppsml {

// Seat-indexed utilities in `[-1, 1]`; zero beyond `player_count`.
using SeatUtilities = std::array<float, kMaxPlayers>;

// Logits align with `choices`; search reads the acting seat's utility and never negates. `need`
// selects required fields.
struct SearchEvaluation {
    std::vector<float> policy_logits;
    SeatUtilities utility{};
};

// `value` at `actor`, `-value` at the other seat; exact only for two seats.
inline SeatUtilities zero_sum_utility(const std::uint8_t actor, const float value) {
    if (actor >= 2) throw std::invalid_argument("acting seat is out of range");
    SeatUtilities utility{};
    utility[actor] = value;
    utility[1 - actor] = -value;
    return utility;
}

enum class EvaluationNeed : std::uint8_t {
    Full,
    // Logits may be left empty (deferred until search first selects among choices).
    Utility,
    Policy,
};

struct SearchEvaluationInput {
    // References valid only during SearchEvaluator::evaluate.
    const PlayerView& view;
    const std::vector<TurnChoice>& choices;
    EvaluationNeed need{EvaluationNeed::Full};
};

class SearchEvaluator {
public:
    virtual ~SearchEvaluator() = default;
    virtual std::vector<SearchEvaluation> evaluate(
        std::span<const SearchEvaluationInput> inputs) = 0;
    virtual std::string identity() const = 0;
    // Utility requests may omit the legal list and then return no logits.
    virtual bool state_only_value() const noexcept { return false; }
};

}  // namespace cppsml
