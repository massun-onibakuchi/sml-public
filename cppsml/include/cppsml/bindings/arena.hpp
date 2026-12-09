#pragma once

#include "cppsml/arena/arena.hpp"
#include "cppsml/policy/action_law.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cppsml::bindings {

// Other fields keep defaults. `selection`: `greedy`, `stage_greedy` or `sampled`. The
// exploration reference holds `null_share` when `has_null_share`.
ArenaEntrant make_rule_arena_entrant(const RulePolicy& policy);
ArenaEntrant make_model_raw_arena_entrant(
    const ActorSource& actor,
    const std::string& selection,
    double exploration_floor,
    bool has_null_share,
    double null_share,
    const std::optional<SearchProofConfig>& proof);
ArenaEntrant make_model_search_arena_entrant(
    const ActorSource& actor, const SearchConfig& search, const std::optional<SearchBeliefConfig>& belief);

// Clocked matchups also check `validate_clocked_arena_player`.
ValidationResult validate_entrant(const ArenaEntrant& entrant);
ValidationResult validate_clocked_entrant(const ArenaEntrant& entrant);

// Null `selected_state_stream` plays initial setups; otherwise it supplies the `arena-start`
// selection over `state_count` states.
struct ArenaMatchupRequest {
    std::vector<ArenaEntrant> entrants;
    std::uint64_t arena_root{};
    std::uint64_t start_count{};
    void* selected_state_stream{};
    std::uint64_t state_count{};
    std::optional<ArenaClock> clock{};
    bool record_choices{true};
};

std::vector<std::vector<ArenaStartResult>> run_arenas(
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const std::string& runtime_library_path,
    const std::vector<ArenaMatchupRequest>& matchups,
    std::uint16_t concurrent_games,
    std::uint16_t parallel_workers);

// In `write_arena_games` order.
std::vector<std::string> arena_work_fields();


// `count_arena_games` sizes, caller allocates, `write_arena_games` copies. Row `N * s + r`;
// `result`/`work` by player; `key_offsets` are byte offsets into `keys`.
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

// `count_arena_rows` sizes, `write_arena_rows` copies and releases each trajectory. Order:
// matchup, start, rotation, seat.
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

// Row-major `[candidates, 3]`: family, intent, parameter.
void write_stage_reference(
    std::size_t decisions,
    const std::int64_t* candidate_offsets,
    const std::uint8_t* tree_family,
    const std::uint16_t* tree_intent,
    const std::uint8_t* null_take,
    const StageReference& reference,
    float* log_masses);

}  // namespace cppsml::bindings
