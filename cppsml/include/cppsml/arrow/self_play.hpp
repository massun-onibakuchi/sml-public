#pragma once

#include "cppsml/arrow/stream.hpp"
#include "cppsml/episode/self_play.hpp"
#include "cppsml/search/search.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cppsml::arrow {

// Detached, fresh-tree targets (`search_fixed_states`) of the supplied states at
// `coordinates`, in that order, under `actor`, whose logits must be a leaf law. No episode
// is played. `coordinates` points at `coordinate_count` caller-owned values.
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
    std::uint16_t concurrent_roots);

// Each parallel worker advances up to `concurrent_games` episodes in lockstep. Both values
// are execution settings, not part of the source contract. See
// `cppsml/episode/self_play.hpp` for their ordering and reproducibility guarantees. A null
// `selected_state_stream` plays initial setups; otherwise the stream supplies the selected
// states from a population of `state_count`.
//
// Settings are validated and the evaluator opened before this returns; play then runs on
// a background thread. The decision stream yields one batch per nonempty episode in source
// order as soon as every earlier episode has finished, holding no finished episode's
// records; the episode stream yields every episode once play has finished, so consumers
// drain decisions first. A play failure surfaces as a stream error; releasing both streams
// stops play.
ArrowStreamPair generate_self_play_arrow(
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const ActorSource& generator,
    const std::string& runtime_library_path,
    const SearchConfig& search_config,
    const std::optional<PlayoutCap>& playout_cap,
    std::uint64_t execution_root,
    std::uint64_t group_count,
    void* selected_state_stream,
    std::uint64_t state_count,
    std::uint16_t concurrent_games,
    std::uint16_t parallel_workers);

}  // namespace cppsml::arrow
