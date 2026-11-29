#pragma once

#include "splendor/catalog.hpp"
#include "splendor/state.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace cppsml {

// One experiment start: its address and the omniscient state it denotes.
struct EpisodeStart {
    std::uint64_t coordinate{};
    State state;
};

// The supplied-state selector derive64(root, domain, [g]) mod state_count for plan
// groups g in [begin, begin + count): `group-start` for episode generation, `arena-start`
// for arena pairs.
std::vector<std::uint64_t> selected_start_coordinates(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t begin,
    std::uint64_t count,
    std::uint64_t state_count);

// Write an ordered plan directly into the caller's uint64 buffer. Initial setups
// use domain `setup` without a population; supplied starts use a positive population.
void write_start_coordinates(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t begin,
    std::size_t count,
    std::optional<std::uint64_t> state_count,
    std::uint64_t* output);

namespace internal {

// One start address: an initial setup seed when `state_count` is absent, otherwise
// an index into the supplied population. Callers establish a positive state_count.
std::uint64_t start_coordinate(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t group,
    std::optional<std::uint64_t> state_count = std::nullopt);

// Initial-setup starts for plan groups `[begin, begin + count)` of `root`.
std::vector<EpisodeStart> initial_setup_starts(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t root,
    std::uint64_t begin,
    std::uint64_t count);

// The episode seeds of one orientation episode of one plan group under `domain` of `root`.
detail::EpisodeSeeds addressed_episode_seeds(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t start_coordinate,
    std::uint64_t group,
    std::uint8_t orientation);

}  // namespace internal
}  // namespace cppsml
