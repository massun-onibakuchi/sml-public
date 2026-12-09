#include "cppsml/common/start.hpp"

#include "splendor/seed.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace cppsml {

std::vector<std::uint64_t> selected_start_coordinates(
    const std::uint64_t root,
    const std::string_view domain,
    const std::uint64_t begin,
    const std::uint64_t count,
    const std::uint64_t state_count) {
    // begin + count - 1 must fit uint64.
    if (count == 0 || state_count == 0 || count > std::numeric_limits<std::size_t>::max()
        || begin > std::numeric_limits<std::uint64_t>::max() - (count - 1)) {
        throw std::invalid_argument("supplied start counts are invalid");
    }
    std::vector<std::uint64_t> output;
    output.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t offset = 0; offset < count; ++offset) {
        output.push_back(internal::start_coordinate(root, domain, begin + offset, state_count));
    }
    return output;
}

void write_start_coordinates(
    const std::uint64_t root,
    const std::string_view domain,
    const std::uint64_t begin,
    const std::size_t count,
    const std::optional<std::uint64_t> state_count,
    std::uint64_t* output) {
    if (count == 0 || !output
        || begin > std::numeric_limits<std::uint64_t>::max() - (count - 1)) {
        throw std::invalid_argument("start coordinate range is invalid");
    }
    if (state_count ? (*state_count == 0
                       || (domain != "group-start" && domain != "arena-start" && domain != "fork-start"))
                    : domain != "setup") {
        throw std::invalid_argument("start coordinate domain or population is invalid");
    }
    for (std::size_t offset = 0; offset < count; ++offset) {
        output[offset] = internal::start_coordinate(root, domain, begin + offset, state_count);
    }
}

namespace internal {

std::uint64_t start_coordinate(
    const std::uint64_t root,
    const std::string_view domain,
    const std::uint64_t group,
    const std::optional<std::uint64_t> state_count) {
    const std::array<std::uint64_t, 1> coordinate{group};
    if (domain == "fork-start") {
        if (!state_count || group >= *state_count) {
            throw std::invalid_argument("fork-start group has no supplied fork state");
        }
        return group;
    }
    const std::uint64_t seed = derive64(root, domain, coordinate);
    return state_count ? seed % *state_count : seed;
}

std::vector<EpisodeStart> initial_setup_starts(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t root,
    const std::uint64_t begin,
    const std::uint64_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / 2) {
        throw std::invalid_argument("initial-setup start count exceeds addressable memory");
    }
    std::vector<EpisodeStart> starts;
    starts.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t offset = 0; offset < count; ++offset) {
        const std::uint64_t setup = start_coordinate(root, "setup", begin + offset);
        starts.push_back(EpisodeStart{setup, initial_state(catalog, kPlayerCount, max_game_plies, setup)});
    }
    return starts;
}

detail::EpisodeSeeds addressed_episode_seeds(
    const std::uint64_t root,
    const std::string_view domain,
    const std::uint64_t start_coordinate,
    const std::uint64_t group,
    const std::uint8_t orientation) {
    const std::array<std::uint64_t, 3> coordinates{start_coordinate, group, orientation};
    return detail::EpisodeSeeds(derive64(root, domain, coordinates));
}

}  // namespace internal
}  // namespace cppsml
