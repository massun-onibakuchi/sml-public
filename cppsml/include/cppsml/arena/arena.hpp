#pragma once

#include "cppsml/actor/actor.hpp"
#include "cppsml/common/start.hpp"
#include "splendor/match.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/search/turn_timer.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cppsml {

enum class ArenaResult : std::uint8_t { Loss = 0, Draw = 1, Win = 2 };

// Per-player work for one game; decision counts are exposed ones only. Clock fields are zero
// unless time-controlled; `belief_*` is tracker work, apart from the search's.
struct ArenaPlayerWork {
    std::uint32_t turns{};
    std::uint32_t main_decisions{};
    std::uint32_t cleanup_decisions{};
    std::uint64_t simulations{};
    std::uint64_t evaluations{};
    std::uint64_t evaluator_calls{};
    std::uint32_t blind_reservations{};
    std::uint32_t null_takes{};
    std::uint64_t clock_ms{};
    std::uint32_t settled_stops{};
    std::uint32_t resolved_stops{};
    std::uint32_t limit_stops{};
    std::uint32_t extensions{};
    std::uint32_t belief_updates{};
    std::uint64_t belief_evaluations{};
    std::uint64_t belief_calls{};
    bool operator==(const ArenaPlayerWork&) const = default;
};

// One seat's recorded exposed decisions in play order, seat view `sml-eat-semantic-v5`, with
// sampled candidate and behavior log-probability. `turn`: seat's completed own turns before the
// decision. `reward`: +1/-1/0 (draw or ply cap). Per-candidate rows are contiguous per
// decision. `finishing`: MAIN choice reaching target prestige and every other seat's.
struct ArenaTrajectory {
    std::uint8_t seat{};
    float reward{};
    std::vector<std::uint8_t> phase;  // 0 MAIN, 1 CLEANUP
    std::vector<std::uint32_t> turn;
    std::vector<std::uint32_t> candidate_count;
    std::vector<std::uint32_t> chosen;
    std::vector<double> behavior_log_probability;
    std::vector<float> entity_tokens;         // [decision, kEatEntityCount, kEatEntityWidth]
    std::vector<std::uint8_t> entity_masks;   // [decision, kEatEntityCount]
    std::vector<std::uint8_t> unknown_cards;  // [decision, kCardCount]
    std::vector<float> decision_context;      // [decision, kEatDecisionContextWidth]
    std::vector<float> candidate_action_tokens;           // [candidate, kEatCandidateWidth]
    std::vector<std::int64_t> entity_reference_indices;   // [candidate, kEatReferenceWidth]
    std::vector<std::uint8_t> eligible_nobles;            // [candidate, kVisibleNobleCount]
    std::vector<std::uint16_t> leader_prestige;           // [decision]
    std::vector<std::uint8_t> bonuses;                    // [decision]
    std::vector<std::uint8_t> blind;                      // [candidate]
    std::vector<std::uint8_t> finishing;                  // [candidate]
    std::vector<std::uint8_t> tree_family;                // [candidate]
    std::vector<std::uint16_t> tree_intent;               // [candidate]
    std::vector<std::uint8_t> null_take;                  // [candidate]
    bool operator==(const ArenaTrajectory&) const = default;
};

// Player `p` sits at seat `(p + rotation) % N`; `results`/`work` by player,
// `final_prestige`/`purchased_cards` by seat. Draw: shared win or no winner. `choices`:
// exposed-decision action keys when `record_choices`, so the game replays as
// `TurnEpisode(start_coordinate, episode_seed)`. `choice_log_probabilities` aligns with `choices`
// (none when greedy).
struct ArenaGameResult {
    std::uint64_t episode_seed{};
    MatchTermination terminal_reason{};
    std::vector<ArenaResult> results;
    std::vector<std::uint16_t> final_prestige;
    std::vector<std::uint8_t> purchased_cards;
    std::vector<ArenaPlayerWork> work;
    std::vector<std::string> choices;
    std::vector<std::optional<double>> choice_log_probabilities;
    std::vector<ArenaTrajectory> trajectories;
    bool operator==(const ArenaGameResult&) const = default;
};

// `games[rotation]`: one start in every seat rotation.
struct ArenaStartResult {
    std::uint64_t start_index{};
    std::uint64_t start_coordinate{};
    std::vector<ArenaGameResult> games;
    bool operator==(const ArenaStartResult&) const = default;
};

// Search player. With `belief`, it tracks opponents' concealed reserves under its own policy
// and samples them from that posterior (docs/specs/search.md#belief-tracking).
struct ModelSearchArenaPlayer {
    ActorSource actor;
    SearchConfig search;
    std::optional<SearchBeliefConfig> belief{};
    bool operator==(const ModelSearchArenaPlayer&) const = default;
};

// `StageGreedy`: best family, then intent, then first max logit; ties to the earlier.
// `Sampled`: (1 - exploration_floor) softmax + exploration_floor q, q from
// `exploration_reference`.
enum class RawSelection : std::uint8_t { Greedy, StageGreedy, Sampled };

// `proof` (greedy only; docs/specs/search.md#endgame-proofs): plays a certified own win,
// excludes choices proven losing while one is not, and verifies the played choice within a
// `root_node_budget` shared across reselections.
struct ModelRawArenaPlayer {
    ActorSource actor;
    RawSelection selection{};
    double exploration_floor{};
    StageReference exploration_reference{};
    std::optional<SearchProofConfig> proof{};
    bool operator==(const ModelRawArenaPlayer&) const = default;
};

using ArenaPlayerConfig = std::variant<RulePolicy, ModelSearchArenaPlayer, ModelRawArenaPlayer>;

// Checks configuration only; no model is opened.
ValidationResult validate_arena_player(const ArenaPlayerConfig& player);

// Valid, and its search (if any) can run open-ended.
ValidationResult validate_clocked_arena_player(const ArenaPlayerConfig& player);

// `leaf_batch` (docs/specs/search.md#leaf-batches): keep one unless a lone game must fill
// evaluator batches; above one it changes the search trajectory, so it is recorded. Only a
// sampled raw policy can be `recorded`. `allocation` read only on a clocked matchup.
struct ArenaEntrant {
    ArenaPlayerConfig player;
    std::uint32_t leaf_batch{1};
    bool recorded{};
    TimeAllocation allocation{};
    bool operator==(const ArenaEntrant&) const = default;
};

// docs/specs/experiment-system.md#time-controlled-arenas. Allowances indexed by player;
// optional simulated time source.
struct ArenaClock {
    TimeControl control;
    std::optional<SimulatedTime> simulated{};
};

// Each start played in every rotation, seeded under `arena_root`.
//
// Exposed decisions charge GameClock (including that player's tracker updates); forced ones are
// free. Open-ended search stops at TurnTimer; exhausting a bank loses. No rows recorded.
// Host time needs one live game per worker. Simulated time charges search work, each tracker
// batch's call and rows, one call per raw decision, nothing for rules.
struct ArenaMatchup {
    std::vector<ArenaEntrant> entrants;
    std::uint64_t arena_root{};
    std::vector<EpisodeStart> starts;
    std::optional<ArenaClock> clock{};
    bool record_choices{true};
};

// Results per matchup, in order. Matchups interact only via evaluator batch composition.
// Entrants sharing an ActorSource share an evaluator (per worker on CUDA).
std::vector<std::vector<ArenaStartResult>> run_arenas_from_starts(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    const std::string& runtime_library_path,
    const std::vector<ArenaMatchup>& matchups,
    std::uint16_t concurrent_games,
    std::uint16_t parallel_workers);

}  // namespace cppsml
