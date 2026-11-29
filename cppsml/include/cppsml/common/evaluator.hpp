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

// Physical-seat-indexed utilities in `[-1, 1]` in the engine's seat-array convention: one
// entry per seated seat, zero beyond the game's `player_count`.
using SeatUtilities = std::array<float, kMaxPlayers>;

// One input's evaluation: `policy_logits[i]` is the logit of `SearchEvaluationInput::choices[i]`
// under the evaluator's policy law (their softmax is the policy) and `utility[seat]` is each
// seat's expected utility. Search reads a node's acting seat's component and never negates
// a value. Which of the two an evaluation must hold is its input's `need`.
struct SearchEvaluation {
    std::vector<float> policy_logits;
    SeatUtilities utility{};
};

// The two-seat zero-sum utilities of `value`, the acting seat's expected utility: `value`
// at `actor`, `-value` at the other seat. An evaluator whose head is actor-relative maps its
// scalar through this; only two seats make that mapping exact, so an evaluator of a wider
// game writes every seat's utility itself.
inline SeatUtilities zero_sum_utility(const std::uint8_t actor, const float value) {
    if (actor >= 2) throw std::invalid_argument("acting seat is out of range");
    SeatUtilities utility{};
    utility[actor] = value;
    utility[1 - actor] = -value;
    return utility;
}

// What a search reads from one evaluation.
enum class EvaluationNeed : std::uint8_t {
    // Utilities and logits.
    Full,
    // Utilities. The logits may be left empty: an evaluator that computes them apart from
    // the utilities defers them, and search asks for them only when it first selects
    // among the decision's choices. One that computes both together returns both.
    Utility,
    // Logits; the utilities are not read.
    Policy,
};

// One staged decision awaiting evaluation: a turn-start MAIN or a same-actor CLEANUP,
// as its acting seat sees it.
struct SearchEvaluationInput {
    // References remain valid only for the duration of SearchEvaluator::evaluate.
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
    // Utility requests may omit the legal list; such requests return no logits.
    virtual bool state_only_value() const noexcept { return false; }
};

}  // namespace cppsml
