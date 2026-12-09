#pragma once

#include "cppsml/arrow/stream.hpp"
#include "cppsml/episode/self_play.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cppsml::arrow {

// Fresh-tree targets of caller-owned `coordinates`, in order; `actor` must be leaf-law.
// Optional caller-owned `belief_weights` `[coordinate_count, kPlayerCount - 1,
// kReserveSlotsPerPlayer, kCardCount]`: finite, nonnegative, opponents in turn order; all-zero
// keeps the uniform prior (docs/specs/search.md#belief-tracking).
void* search_states_arrow(
    void* state_stream,
    const std::uint64_t* coordinates,
    std::size_t coordinate_count,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const ActorSource& actor,
    const std::string& runtime_library_path,
    const SearchConfig& search_config,
    std::uint64_t execution_root,
    std::uint16_t concurrent_roots,
    const float* belief_weights = nullptr);

// `execution` controls batching only. Null
// `selected_state_stream` plays initial setups; `fork-start` plays each start once, in order.
//
// Plays on a background thread after validation. Decisions stream per episode in source order;
// episodes stream after play ends, so drain decisions first. Failures surface as stream errors;
// releasing both streams stops play.
ArrowStreamPair generate_self_play_arrow(
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const ActorSource& generator,
    const std::string& runtime_library_path,
    const SearchConfig& search_config,
    const std::optional<PlayoutCap>& playout_cap,
    const std::optional<SearchBeliefConfig>& belief,
    std::uint64_t execution_root,
    std::uint64_t group_count,
    void* selected_state_stream,
    std::uint64_t state_count,
    const std::string& start_domain,
    SelfPlayExecution execution);

}  // namespace cppsml::arrow
