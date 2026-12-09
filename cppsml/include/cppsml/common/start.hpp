#pragma once

#include "splendor/catalog.hpp"
#include "splendor/state.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cppsml {

// A fork plays MAIN `choice_key` before any search; both orientations continue one
// counterfactual turn.
struct EpisodeStart {
    std::uint64_t coordinate{};
    State state;
    std::optional<std::string> first_choice{};
};

// Groups [begin, begin + count): `group-start` and `arena-start` draw derive64(root, domain,
// [g]) mod state_count with replacement; `fork-start` plays group g from state g.
std::vector<std::uint64_t> selected_start_coordinates(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t begin,
    std::uint64_t count,
    std::uint64_t state_count);

// Initial setups use domain `setup` without a population.
void write_start_coordinates(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t begin,
    std::size_t count,
    std::optional<std::uint64_t> state_count,
    std::uint64_t* output);

namespace internal {

// Setup seed without `state_count`, else a population index.
std::uint64_t start_coordinate(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t group,
    std::optional<std::uint64_t> state_count = std::nullopt);

std::vector<EpisodeStart> initial_setup_starts(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t root,
    std::uint64_t begin,
    std::uint64_t count);

detail::EpisodeSeeds addressed_episode_seeds(
    std::uint64_t root,
    std::string_view domain,
    std::uint64_t start_coordinate,
    std::uint64_t group,
    std::uint8_t orientation);

}  // namespace internal
}  // namespace cppsml
