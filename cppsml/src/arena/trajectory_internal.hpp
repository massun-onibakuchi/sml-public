#pragma once

#include "cppsml/arena/arena.hpp"
#include "cppsml/eat/features.hpp"

#include "splendor/action_tree.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace cppsml {

// One recorded raw decision: the decision, the view its policy was evaluated on, the
// choices it sampled from with their `action_tree`, and the sampled choice with its
// behavior log-probability.
struct RecordedDecision {
    const Decision& decision;
    const PlayerView& view;
    const std::vector<TurnChoice>& choices;
    std::span<const ActionNode> tree;
    std::size_t chosen{};
    double log_probability{};
};

// Appends recorded decisions to their seat's `ArenaTrajectory`, owning the feature
// extraction scratch. One recorder per thread.
class TrajectoryRecorder {
public:
    explicit TrajectoryRecorder(const Catalog& catalog) : catalog_(catalog) {}

    // `privileged` adds the privileged view: the decision's state revealed.
    void append(const RecordedDecision& recorded, bool privileged, ArenaTrajectory& rows);

private:
    void append_game_facts(
        const State& state, const std::vector<TurnChoice>& choices, ArenaTrajectory& rows) const;

    const Catalog& catalog_;
    EatFeatureRow features_;
};

}  // namespace cppsml
