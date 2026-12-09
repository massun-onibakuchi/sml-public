#pragma once

#include "cppsml/common/start.hpp"
#include "splendor/turn.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cppsml {

struct SupervisedTeacher {
    TeacherConfig config;
    std::uint16_t index{};
};

// Teacher `p` at seat `(p + orientation) % N`.
struct SupervisedMatchup {
    std::vector<SupervisedTeacher> teachers;
    std::uint64_t group_count{};
};

// Policy target over legal choices in key order. `observation` is the acting seat's view: no
// knowledge the chooser lacked.
template <typename Probability>
struct PolicyDecisionRecord {
    std::uint64_t group_id{};
    std::uint8_t orientation{};
    std::uint32_t decision_ordinal{};
    State observation;
    std::uint16_t candidate_count{};
    std::string selected_action_key;
    std::vector<Probability> policy_target;
    DecisionPhase phase{DecisionPhase::Main};
};

using DecisionRecord = PolicyDecisionRecord<float>;

struct SupervisedEpisodeRecord {
    std::uint64_t group_id{};
    std::uint8_t orientation{};
    std::uint64_t start_coordinate{};
    std::uint64_t episode_seed{};
    std::uint32_t decision_count{};
    TerminalFacts terminal;
    std::array<std::uint16_t, kPlayerCount> seat_teacher_indices{};
};

struct SupervisedBatch {
    std::vector<SupervisedEpisodeRecord> episodes;
    std::vector<DecisionRecord> decisions;
};

struct GroupWindow {
    std::uint64_t begin{};
    std::uint64_t count{};
};

SupervisedBatch generate_supervised_initial_setup(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t execution_root,
    const std::vector<SupervisedMatchup>& matchups,
    GroupWindow window);

SupervisedBatch generate_supervised_from_starts(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t execution_root,
    const std::vector<SupervisedMatchup>& matchups,
    const std::vector<EpisodeStart>& window_starts,
    std::uint64_t window_begin);

}  // namespace cppsml
