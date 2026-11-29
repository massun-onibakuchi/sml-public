#pragma once

#include "cppsml/arena/arena.hpp"
#include "cppsml/common/task_pool.hpp"
#include "player_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cppsml {

// One game of an arena run: a matchup's start in one seat rotation.
struct ArenaJob {
    std::size_t matchup{};
    std::uint64_t start_index{};
    std::uint8_t rotation{};
    const EpisodeStart& start;
    ArenaGameResult& result;
};

// Plays `jobs` on one worker, advancing up to `concurrent_games` of them in lockstep, and
// writing to each job's distinct result slot. `roles[m][p]` names matchup `m`'s player `p` in
// `runtimes`; a runtime no job uses may be null. Searches advance on `pool`; the
// runtimes' batched requests of one step run on `player_pool`, each on its own session.
void play_jobs(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    const std::vector<ArenaMatchup>& matchups,
    const std::vector<std::vector<std::size_t>>& roles,
    std::vector<const PlayerRuntime*> runtimes,
    std::vector<ArenaJob> jobs,
    std::uint16_t concurrent_games,
    TaskPool& pool,
    TaskPool& player_pool);

}  // namespace cppsml
