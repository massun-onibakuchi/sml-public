#pragma once

#include "cppsml/arena/arena.hpp"
#include "cppsml/policy/action_law.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cppsml::bindings {

// An entrant of `player` with the defaults of every other field: the bridge sets those
// fields, never the player variant. `selection` is `greedy`, `stage_greedy` or `sampled`;
// any other name is rejected. The exploration reference holds `null_share` when
// `has_null_share`; `proof` applies when `has_proof`.
ArenaEntrant make_rule_arena_entrant(const RulePolicy& policy);
ArenaEntrant make_model_raw_arena_entrant(
    const ActorSource& actor,
    const std::string& selection,
    double exploration_floor,
    bool has_null_share,
    double null_share,
    bool has_proof,
    const SearchProofConfig& proof);
ArenaEntrant make_model_search_arena_entrant(const ActorSource& actor, const SearchConfig& search);

// `validate_arena_player` of the entrant's player, and `validate_clocked_arena_player`
// for a time-controlled matchup.
ValidationResult validate_entrant(const ArenaEntrant& entrant);
ValidationResult validate_clocked_entrant(const ArenaEntrant& entrant);

// One matchup: its entrants play `start_count` starts in every seat rotation under
// `arena_root`. A null `selected_state_stream` plays initial setups; otherwise the stream
// supplies the `arena-start` selection from a population of `state_count` supplied
// states. The rest is `ArenaMatchup`'s.
struct ArenaMatchupRequest {
    std::vector<ArenaEntrant> entrants;
    std::uint64_t arena_root{};
    std::uint64_t start_count{};
    void* selected_state_stream{};
    std::uint64_t state_count{};
    bool privileged{};
    std::optional<ArenaClock> clock{};
};

// Plays every matchup in one `run_arenas_from_starts` run; results in matchup order.
std::vector<std::vector<ArenaStartResult>> run_arenas(
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const std::string& runtime_library_path,
    const std::vector<ArenaMatchupRequest>& matchups,
    std::uint16_t concurrent_games,
    std::uint16_t parallel_workers);

// `ArenaPlayerWork` field names, in the order `write_arena_games` writes them.
std::vector<std::string> arena_work_fields();


// One matchup's games as flat caller-owned columns, in start and rotation order (start
// `s`'s game of rotation `r` at row `N * s + r` of an N-player matchup):
// `count_arena_games` sizes the ragged choice columns, the caller allocates,
// `write_arena_games` copies. `result` and `work` hold N entries per game by player,
// `work` each player's fields in `arena_work_fields` order; physical-seat facts hold
// `kPlayerCount` entries per game. `choice_offsets` holds `games + 1`
// offsets into the choice columns; `key_offsets` holds `choices + 1` byte offsets into
// `keys`. A choice without a behavior log-probability has `has_log_probability` 0.
struct ArenaGameCounts {
    std::size_t choices{};
    std::size_t key_bytes{};
};

struct ArenaGameColumns {
    std::uint64_t* start_coordinate{};  // [starts]
    std::uint64_t* episode_seed{};
    std::uint8_t* terminal_reason{};  // `MatchTermination`
    std::uint8_t* result{};           // `ArenaResult`
    std::uint16_t* final_prestige{};
    std::uint8_t* purchased_cards{};
    std::uint64_t* work{};
    std::int64_t* choice_offsets{};
    std::int64_t* key_offsets{};
    char* keys{};
    double* log_probability{};
    std::uint8_t* has_log_probability{};
};

ArenaGameCounts count_arena_games(const std::vector<ArenaStartResult>& starts);
void write_arena_games(
    const std::vector<ArenaStartResult>& starts, const ArenaGameColumns& columns);

// The recorded rows of an arena run's matchups as one set of flat caller-owned columns, in
// matchup, start, rotation and seat order (each trajectory's decisions in play order):
// `count_arena_rows` sizes them, the caller allocates, `write_arena_rows` copies every
// trajectory in once and releases it, so the run's rows are held about once at a time.
// `game` numbers the run's games in that order, `N * (starts of earlier matchups +
// start_index) + rotation` when every matchup seats N; `candidate_offsets` holds `decisions + 1` entries. Shapes follow
// `ArenaTrajectory`; the privileged columns are written only when non-null.
struct ArenaRowCounts {
    std::size_t decisions{};
    std::size_t candidates{};
};

struct ArenaRowColumns {
    std::int64_t* game{};
    std::uint8_t* seat{};
    std::uint8_t* phase{};
    std::uint32_t* turn{};
    std::uint32_t* chosen{};
    double* behavior_log_probability{};
    float* reward{};
    float* entity_tokens{};
    std::uint8_t* entity_masks{};
    std::uint8_t* unknown_cards{};
    float* decision_context{};
    float* privileged_entity_tokens{};
    std::uint8_t* privileged_entity_masks{};
    std::uint8_t* privileged_unknown_cards{};
    std::int64_t* candidate_offsets{};
    float* candidate_action_tokens{};
    std::int64_t* entity_reference_indices{};
    std::uint8_t* eligible_nobles{};
    std::uint16_t* leader_prestige{};
    std::uint8_t* bonuses{};
    std::uint8_t* blind{};
    std::uint8_t* finishing{};
    std::uint8_t* tree_family{};
    std::uint16_t* tree_intent{};
    std::uint8_t* null_take{};
};

ArenaRowCounts count_arena_rows(const std::vector<std::vector<ArenaStartResult>>& matchups);
void write_arena_rows(
    std::vector<std::vector<ArenaStartResult>>& matchups, const ArenaRowColumns& columns);

// The `stage_reference` of every decision of recorded row columns (`write_arena_rows`):
// for the `decisions` decisions behind `candidate_offsets` (`decisions + 1` entries), each
// candidate's log reference masses of its family, intent and parameter, written row-major
// into `log_masses` (`[candidates, 3]`).
void write_stage_reference(
    std::size_t decisions,
    const std::int64_t* candidate_offsets,
    const std::uint8_t* tree_family,
    const std::uint16_t* tree_intent,
    const std::uint8_t* null_take,
    const StageReference& reference,
    float* log_masses);

}  // namespace cppsml::bindings
