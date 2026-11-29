#pragma once

#include "cppsml/actor/actor.hpp"
#include "cppsml/episode/start.hpp"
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

// One player's share of a game. `turns` counts the player's completed turns, forced
// ones included. `main_decisions` and `cleanup_decisions` count the staged decisions the
// player was asked (more than one legal choice). `simulations` sums the
// completed simulations of the player's searches, a selected-action stop counting only
// those run, `evaluations` the evaluator rows those searches requested and
// `evaluator_calls` their rounds that requested any.
// `blind_reservations` and `null_takes` count the blind reservations and null moves (the
// take of the empty gain) among the player's exposed choices. The rest is a time-controlled
// matchup's, zero otherwise: `clock_ms` is the time charged to the player's clock, and
// `settled_stops`, `resolved_stops`, `limit_stops` and `extensions` count the searched
// decisions whose `TurnTimer` ended them settled or resolved, whose search reached its
// visit limit first, or which ran past their soft budget.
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
    bool operator==(const ArenaPlayerWork&) const = default;
};

// One seat's recorded decisions of one game, in play order: every exposed decision a
// recorded player took at that seat, as the seat saw it (`sml-eat-semantic-v5`), with the
// candidate its behavior law sampled and that law's log-probability. `turn` is the seat's
// completed own turns before the decision, so a MAIN and its CLEANUP share it and a forced
// turn advances it. `reward` is the seat's terminal utility: win +1, loss -1, and 0 for a
// draw or a ply-capped game. Per-decision columns hold one entry (row-major block) per
// decision; per-candidate columns hold one per candidate, a decision's candidates
// contiguous and in `candidate_count` order. The `privileged_*` view columns are filled
// only for a `privileged` matchup (`ArenaMatchup::privileged`): every other seat's concealed reserve identified, the
// unknown pool reduced to the deck -- a training-time critic's input, never a policy's.
// The game facts a learner's diagnostics and label schedules read come from the seat's
// view too: the leading seat's prestige and the deciding seat's bonus total per decision;
// per candidate, whether it reserves blind and whether it finishes -- a MAIN choice after
// which the seat holds at least the target prestige and at least every other seat's (its
// purchase's prestige and one eligible noble's added; who wins the finish is not decided)
// -- and its place in the decision's `action_tree`: the `ActionFamily` code, the intent and
// whether it is the null take.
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
    std::vector<float> privileged_entity_tokens;
    std::vector<std::uint8_t> privileged_entity_masks;
    std::vector<std::uint8_t> privileged_unknown_cards;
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

// One game of a matchup. Player `p` of the matchup sits at seat `(p + rotation) % N` of
// an N-seat game; `results` and `work` are indexed by player, `final_prestige` and
// `purchased_cards` by physical seat. A player's result is a win as the sole winner, a
// draw among seats sharing the win (every seat when the game has no winner, as a
// ply-capped one) and a loss otherwise. `choices` holds the action key of every exposed
// staged decision (more than one legal choice), in play order, whichever player chose
// it. Forced choices are not recorded.
// A game from an initial setup therefore replays exactly as
// `TurnEpisode(start_coordinate, episode_seed)` given these keys at its exposed decisions.
// `choice_log_probabilities` aligns with `choices`: a raw policy's behavior
// log-probability of its choice (0 when greedy), none for a searched or rule choice.
// `trajectories` holds the recorded seats' rows (`ArenaEntrant::recorded`) in seat order;
// a seat that took no exposed decision has none. The terminal facts are each seat's
// prestige and its purchased-card count, the tie-break, when the game ended; a game lost
// on time ends at the board it stopped at.
struct ArenaGameResult {
    std::uint64_t episode_seed{};
    MatchTermination terminal_reason{};
    std::vector<ArenaResult> results;
    std::array<std::uint16_t, kPlayerCount> final_prestige{};
    std::array<std::uint8_t, kPlayerCount> purchased_cards{};
    std::vector<ArenaPlayerWork> work;
    std::vector<std::string> choices;
    std::vector<std::optional<double>> choice_log_probabilities;
    std::vector<ArenaTrajectory> trajectories;
    bool operator==(const ArenaGameResult&) const = default;
};

// One start of a matchup played in every seat rotation: `games[rotation]`. With two
// players, the seat-swapped pair.
struct ArenaStartResult {
    std::uint64_t start_index{};
    std::uint64_t start_coordinate{};
    std::vector<ArenaGameResult> games;
    bool operator==(const ArenaStartResult&) const = default;
};

// A model's search player: its actor's evaluations, logits under the actor's policy law,
// guide `search`.
struct ModelSearchArenaPlayer {
    ActorSource actor;
    SearchConfig search;
    bool operator==(const ModelSearchArenaPlayer&) const = default;
};

// How a raw policy decodes its one evaluation, whose logits are under its actor's law.
// `Greedy` takes the first maximum logit in choice order. `StageGreedy` reads the action
// tree (`action_tree`): the family of greatest total probability, its intent of greatest
// total probability, then that intent's first maximum logit, the earlier family or intent
// in choice order on a tie. `Sampled` samples the legal softmax at temperature one, mixed
// with the exploration law of `exploration_reference`: (1 - exploration_floor) softmax +
// exploration_floor q. The arena records the exact behavior log-probability; greedy
// selection never explores.
enum class RawSelection : std::uint8_t { Greedy, StageGreedy, Sampled };

// `proof` (greedy selections only) runs the sure-win solver before the decoder, as the
// root rows of the search's endgame proofs (docs/specs/search.md#endgame-proofs) do: the
// seat's own win within `root_node_budget` plays the certified choice; otherwise, with a
// nonzero `entry_node_budget`, each choice another seat can force a win after is proven
// losing and left out of the decoder while some choice is not; and the choice about to be
// played is verified within another `root_node_budget` shared across reselections.
struct ModelRawArenaPlayer {
    ActorSource actor;
    RawSelection selection{};
    double exploration_floor{};
    StageReference exploration_reference{};
    std::optional<SearchProofConfig> proof{};
    bool operator==(const ModelRawArenaPlayer&) const = default;
};

// A player is a rule policy, or a model's search or raw policy over any actor.
using ArenaPlayerConfig = std::variant<RulePolicy, ModelSearchArenaPlayer, ModelRawArenaPlayer>;

// Whether `player` is a valid arena player configuration: its rule, search or raw-decoding
// semantics. Only the configuration is checked; no model is opened.
ValidationResult validate_arena_player(const ArenaPlayerConfig& player);

// Whether `player` can play a time-controlled matchup: a valid arena player whose search,
// if it searches, can run open-ended (`validate_open_ended_search`).
ValidationResult validate_clocked_arena_player(const ArenaPlayerConfig& player);

// One player of a matchup and how it plays there. `leaf_batch` is a searched player's
// leaf batch (docs/specs/search.md#leaf-batches): an execution setting, held at one
// unless a single game must fill its evaluator's batches alone, and recorded with the
// evidence because above one it changes the search's trajectory. `recorded` returns the
// player's decisions as `ArenaTrajectory` rows; only a sampled raw policy can be
// recorded: its behavior log-probability is the law that chose. `allocation` is how the
// player spends its own time on a clocked matchup, unread otherwise.
struct ArenaEntrant {
    ArenaPlayerConfig player;
    std::uint32_t leaf_batch{1};
    bool recorded{};
    TimeAllocation allocation{};
    bool operator==(const ArenaEntrant&) const = default;
};

// A time-controlled matchup's clock (docs/specs/experiment-system.md#time-controlled-arenas):
// the control, its allowances indexed by player, and the simulated time the clock runs
// on, if not the host's.
struct ArenaClock {
    TimeControl control;
    std::optional<SimulatedTime> simulated{};
};

// One matchup of an arena run: its `entrants`, one per seat of the game (`kPlayerCount`),
// play each of `starts` in every seat rotation, its games seeded under its own
// `arena_root`, start indices and rotations.
// `privileged` adds the privileged view columns to recorded rows: every other seat's
// concealed reserve identified, the unknown pool reduced to the deck.
//
// `clock` plays the matchup on time: each exposed decision is charged to its player's
// `GameClock`, forced ones are free; a searched player searches open-ended until its
// `TurnTimer` ends the decision, reusing its own tree across its turns, and nobody
// ponders. A seat whose bank runs out loses on time (`MatchTermination::Timeout`);
// overtime under a turn allowance costs nothing. A clocked matchup records no decisions.
// On the host's time it is not reproducible and its run needs one concurrent game per
// worker. On simulated time a searched decision costs its search's work, a raw-policy
// decision one evaluator call of one row and a rule decision nothing, so the games depend
// on the run's settings only.
struct ArenaMatchup {
    std::vector<ArenaEntrant> entrants;
    std::uint64_t arena_root{};
    std::vector<EpisodeStart> starts;
    bool privileged{};
    std::optional<ArenaClock> clock{};
};

// Plays every matchup over one set of `parallel_workers` workers, each advancing up to
// `concurrent_games` games in lockstep, whichever matchups they belong to. Each matchup
// keeps its own seeds, start indices and results, so execution settings and the company a
// matchup shares a run with change its games only through the evaluator's sensitivity to
// batch composition. Players with equal configurations, in any matchup or seat, share one
// runtime: one evaluator (on CUDA, one per worker that plays it) and one batched request
// per scheduler step. Results are per matchup, in matchup order.
std::vector<std::vector<ArenaStartResult>> run_arenas_from_starts(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    const std::string& runtime_library_path,
    const std::vector<ArenaMatchup>& matchups,
    std::uint16_t concurrent_games,
    std::uint16_t parallel_workers);

}  // namespace cppsml
