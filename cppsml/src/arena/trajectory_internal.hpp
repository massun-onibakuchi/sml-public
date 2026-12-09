#pragma once

#include "cppsml/arena/arena.hpp"
#include "cppsml/eat/features.hpp"

#include "splendor/action_tree.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace cppsml {

struct RecordedDecision {
    const Decision& decision;
    const PlayerView& view;
    const std::vector<TurnChoice>& choices;
    std::span<const ActionNode> tree;
    std::size_t chosen{};
    double log_probability{};
};

// Owns feature-extraction scratch; one per thread.
class TrajectoryRecorder {
public:
    explicit TrajectoryRecorder(const Catalog& catalog) : catalog_(catalog) {}

    void append(const RecordedDecision& recorded, ArenaTrajectory& rows);

private:
    void append_game_facts(
        const State& state, const std::vector<TurnChoice>& choices, ArenaTrajectory& rows) const;

    const Catalog& catalog_;
    EatFeatureRow features_;
};

}  // namespace cppsml
