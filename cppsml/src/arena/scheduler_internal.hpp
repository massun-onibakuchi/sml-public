#pragma once

#include "cppsml/arena/arena.hpp"
#include "cppsml/common/task_pool.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace cppsml {

// Evaluator index per model entrant.
struct WorkerMatchup {
    const ArenaMatchup& matchup;
    std::array<std::optional<std::size_t>, kMaxPlayers> actors{};
};

struct ArenaJob {
    const WorkerMatchup& schedule;
    std::uint64_t start_index{};
    std::uint8_t rotation{};
    const EpisodeStart& start;
    ArenaGameResult& result;
};

void play_jobs(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::span<const std::shared_ptr<SearchEvaluator>> evaluators,
    std::span<const ArenaJob> jobs,
    std::uint16_t concurrent_games,
    TaskPool& pool,
    TaskPool& actor_pool);

}  // namespace cppsml
