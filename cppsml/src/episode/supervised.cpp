#include "cppsml/episode/supervised.hpp"

#include "splendor/seed.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/episode/start.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include "cppsml/common/game.hpp"

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace cppsml {
namespace {

// Each seat's teacher in one orientation: seat `s` holds teacher `(s - orientation) mod N`.
struct OrientationPolicies {
    std::array<RulePolicy, kPlayerCount> teachers;
    std::array<std::uint16_t, kPlayerCount> indices{};
};

OrientationPolicies orient(const SupervisedMatchup& matchup, const std::uint8_t orientation) {
    OrientationPolicies policies;
    for (std::size_t seat = 0; seat < kPlayerCount; ++seat) {
        const SupervisedTeacher& teacher =
            matchup.teachers[(seat + kPlayerCount - orientation) % kPlayerCount];
        policies.teachers[seat] = teacher.config;
        policies.indices[seat] = teacher.index;
    }
    return policies;
}

void validate_matchups(const std::vector<SupervisedMatchup>& matchups) {
    if (matchups.empty()) throw std::invalid_argument("supervised matchups are empty");
    std::uint64_t groups = 0;
    for (const SupervisedMatchup& matchup : matchups) {
        if (matchup.group_count == 0) {
            throw std::invalid_argument("supervised matchup group_count must be positive");
        }
        if (matchup.teachers.size() != kPlayerCount) {
            throw std::invalid_argument("a supervised matchup seats one teacher per seat");
        }
        for (std::size_t player = 0; player < kPlayerCount; ++player) {
            const ValidationResult result = validate_rule_policy(matchup.teachers[player].config);
            if (!result) {
                throw std::invalid_argument(
                    "invalid teacher of player " + std::to_string(player) + ": "
                    + result.message);
            }
        }
        if (groups > std::numeric_limits<std::uint64_t>::max() - matchup.group_count) {
            throw std::invalid_argument("supervised group count overflows uint64");
        }
        groups += matchup.group_count;
    }
    if (groups > std::numeric_limits<std::size_t>::max() / kPlayerCount) {
        throw std::invalid_argument("supervised episode count exceeds addressable memory");
    }
}

void play_orientation(
    SupervisedBatch& output,
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t execution_root,
    const std::uint64_t group_id,
    const EpisodeStart& start,
    const std::uint8_t orientation,
    const SupervisedMatchup& matchup) {
    const OrientationPolicies policies = orient(matchup, orientation);
    const detail::EpisodeSeeds seeds = internal::addressed_episode_seeds(
        execution_root, "episode", start.coordinate, group_id, orientation);

    // The teacher decides every exposed decision, MAIN and CLEANUP alike, from the view its
    // actor holds then: a CLEANUP after a draw knows the revealed card. Each is recorded with
    // the teacher's distribution as its target; forced decisions leave no record.
    Decision decision{start.state, DecisionPhase::Main};
    const std::size_t first_decision = output.decisions.size();
    std::optional<TerminalFacts> terminal;
    std::uint32_t decision_ordinal = 0;
    while (!terminal) {
        const std::vector<TurnChoice> choices =
            decision_choices(decision, max_game_plies, catalog);
        std::size_t selected = 0;
        if (choices.size() > 1) {
            if (choices.size() > std::numeric_limits<std::uint16_t>::max()) {
                throw std::logic_error("decision choice count is outside uint16 range");
            }
            const PlayerView view = observe_actor(decision);
            std::vector<float> target = rule_policy_law(
                policies.teachers[decision.state.current_player], view, max_game_plies,
                catalog, choices);
            selected = sample_rule_choice(target, seeds.decision(decision));
            output.decisions.push_back(DecisionRecord{
                group_id, orientation, decision_ordinal++, view.state(),
                static_cast<std::uint16_t>(choices.size()), choice_key(choices[selected]),
                std::move(target), decision.phase});
        }
        terminal =
            detail::play_choice(decision, choices[selected], seeds, max_game_plies, catalog);
    }

    // Zero when every decision of the episode was forced.
    const std::size_t decision_count = output.decisions.size() - first_decision;
    if (decision_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::logic_error("episode decision count is outside uint32 range");
    }
    output.episodes.push_back(SupervisedEpisodeRecord{
        group_id,
        orientation,
        start.coordinate,
        seeds.episode(),
        static_cast<std::uint32_t>(decision_count),
        *terminal,
        policies.indices,
    });
}

std::uint64_t plan_group_count(const std::vector<SupervisedMatchup>& matchups) {
    std::uint64_t total = 0;
    for (const SupervisedMatchup& matchup : matchups) total += matchup.group_count;
    return total;
}

}  // namespace

SupervisedBatch generate_supervised_initial_setup(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t execution_root,
    const std::vector<SupervisedMatchup>& matchups,
    const GroupWindow window) {
    validate_matchups(matchups);
    const std::uint64_t total = plan_group_count(matchups);
    if (window.begin > total || window.count > total - window.begin) {
        throw std::invalid_argument("supervised group window leaves the plan");
    }
    const std::vector<EpisodeStart> starts = internal::initial_setup_starts(
        catalog, max_game_plies, execution_root, window.begin, window.count);
    return generate_supervised_from_starts(
        catalog, max_game_plies, execution_root, matchups, starts, window.begin);
}

SupervisedBatch generate_supervised_from_starts(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t execution_root,
    const std::vector<SupervisedMatchup>& matchups,
    const std::vector<EpisodeStart>& window_starts,
    const std::uint64_t window_begin) {
    if (max_game_plies == 0) {
        throw std::invalid_argument("max_game_plies must be positive");
    }
    validate_matchups(matchups);
    const std::uint64_t total = plan_group_count(matchups);
    if (window_begin > total || window_starts.size() > total - window_begin) {
        throw std::invalid_argument("supervised group window leaves the plan");
    }
    SupervisedBatch output;
    std::size_t matchup_index = 0;
    std::uint64_t matchup_end = matchups.front().group_count;
    for (std::size_t offset = 0; offset < window_starts.size(); ++offset) {
        const std::uint64_t group_id = window_begin + offset;
        while (group_id >= matchup_end) {
            matchup_end += matchups[++matchup_index].group_count;
        }
        for (std::uint8_t orientation = 0; orientation < kPlayerCount; ++orientation) {
            play_orientation(
                output,
                catalog,
                max_game_plies,
                execution_root,
                group_id,
                window_starts[offset],
                orientation,
                matchups[matchup_index]);
        }
    }
    return output;
}

}  // namespace cppsml
