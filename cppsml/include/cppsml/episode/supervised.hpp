#pragma once

#include "cppsml/episode/start.hpp"
#include "splendor/turn.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cppsml {

// One player of a supervised matchup: its teacher and the teacher's index in the
// source's teacher list.
struct SupervisedTeacher {
    TeacherConfig config;
    std::uint16_t index{};
};

// `group_count` groups of `teachers`, one per seat: each group plays its start in every
// seat rotation, its orientations, teacher `p` at seat `(p + orientation) % N`.
struct SupervisedMatchup {
    std::vector<SupervisedTeacher> teachers;
    std::uint64_t group_count{};
};

// One staged decision with a policy target over its legal choices in key order: a
// turn-start MAIN or the same actor's CLEANUP. `observation` is the decision's state as
// its acting seat sees it (`observe_actor`): a record never carries knowledge the seat
// that chose lacked.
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
