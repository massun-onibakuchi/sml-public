#include "cppsml/arena/arena.hpp"

#include "player_internal.hpp"
#include "scheduler_internal.hpp"

#include "cppsml/common/game.hpp"
#include "cppsml/common/partition.hpp"
#include "cppsml/common/task_pool.hpp"
#include "cppsml/episode/start.hpp"

#include <algorithm>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cppsml {

ValidationResult validate_arena_player(const ArenaPlayerConfig& player) {
    const auto prefixed = [](const char* subject, ValidationResult result) {
        if (!result) result.message = std::string(subject) + result.message;
        return result;
    };
    return std::visit(
        [&](const auto& config) -> ValidationResult {
            using Player = std::decay_t<decltype(config)>;
            if constexpr (std::is_same_v<Player, RulePolicy>) {
                return validate_rule_policy(config);
            } else if constexpr (std::is_same_v<Player, ModelSearchArenaPlayer>) {
                return prefixed("search ", validate_search_config(config.search));
            } else {
                if (const ValidationResult result = validate_proof_config(config.proof);
                    !result) {
                    return prefixed("raw policy ", result);
                }
                if (!(config.exploration_floor >= 0.0 && config.exploration_floor < 1.0)
                    || (config.exploration_floor > 0.0
                        && config.selection != RawSelection::Sampled)) {
                    return ValidationResult{
                        false,
                        "raw policy exploration floor must lie in [0, 1) and needs sampled "
                        "selection"};
                }
                if (const ValidationResult result =
                        validate_stage_reference(config.exploration_reference);
                    !result) {
                    return prefixed("raw policy exploration ", result);
                }
                if (config.exploration_floor == 0.0
                    && config.exploration_reference != StageReference{}) {
                    return ValidationResult{
                        false, "raw policy exploration reference needs a positive floor"};
                }
                if (config.proof && config.selection == RawSelection::Sampled) {
                    return ValidationResult{false, "raw policy proof needs greedy selection"};
                }
                return ValidationResult{true, {}};
            }
        },
        player);
}

ValidationResult validate_clocked_arena_player(const ArenaPlayerConfig& player) {
    if (const ValidationResult result = validate_arena_player(player); !result) return result;
    if (const auto* searched = std::get_if<ModelSearchArenaPlayer>(&player)) {
        if (ValidationResult result = validate_open_ended_search(searched->search); !result) {
            result.message = "clocked search " + result.message;
            return result;
        }
    }
    return ValidationResult{true, {}};
}

namespace {

void require(const ValidationResult& result) {
    if (!result) throw std::invalid_argument("invalid arena " + result.message);
}

// Rejects a matchup the run cannot play before anything is opened. Each player's own
// configuration is checked when its runtime opens.
void validate_matchup(const ArenaMatchup& matchup, const std::uint16_t concurrent_games) {
    if (matchup.entrants.size() != kPlayerCount) {
        throw std::invalid_argument("an arena matchup seats one entrant per seat");
    }
    if (matchup.starts.empty()) throw std::invalid_argument("arena starts are empty");
    if (matchup.privileged) {
        for (const EpisodeStart& start : matchup.starts) {
            if (!omniscient(start.state)) {
                throw std::invalid_argument(
                    "a privileged recording needs omniscient start states");
            }
        }
    }
    for (const ArenaEntrant& entrant : matchup.entrants) {
        const auto* raw = std::get_if<ModelRawArenaPlayer>(&entrant.player);
        if (entrant.recorded && !(raw && raw->selection == RawSelection::Sampled)) {
            throw std::invalid_argument("an arena records only a sampled raw policy's decisions");
        }
        if (entrant.leaf_batch == 0) throw std::invalid_argument("arena leaf_batch must be positive");
    }
    if (!matchup.clock) return;
    const ArenaClock& clock = *matchup.clock;
    // Lockstep games would share every step's wall time.
    if (!clock.simulated && concurrent_games != 1) {
        throw std::invalid_argument("a wall-clock arena plays one concurrent game per worker");
    }
    if (clock.control.allowance_ms.size() != matchup.entrants.size()) {
        throw std::invalid_argument("an arena time control has one allowance per player");
    }
    require(validate_time_control(clock.control));
    if (clock.simulated) require(validate_simulated_time(*clock.simulated));
    for (const ArenaEntrant& entrant : matchup.entrants) {
        if (entrant.recorded) {
            throw std::invalid_argument("a time-controlled arena records no decisions");
        }
        require(validate_time_allocation(entrant.allocation));
        require(validate_clocked_arena_player(entrant.player));
    }
}

std::vector<ArenaJob> plan_jobs(
    const std::vector<ArenaMatchup>& matchups,
    std::vector<std::vector<ArenaStartResult>>& output,
    const std::size_t begin,
    const std::size_t end) {
    std::vector<ArenaJob> jobs;
    jobs.reserve((end - begin) * kPlayerCount);
    std::size_t first = 0;
    for (std::size_t matchup = 0; matchup < matchups.size(); ++matchup) {
        const std::vector<EpisodeStart>& starts = matchups[matchup].starts;
        const std::size_t rotations = matchups[matchup].entrants.size();
        const std::size_t from = std::max(begin, first);
        const std::size_t to = std::min(end, first + starts.size());
        for (std::size_t start = from; start < to; ++start) {
            const std::size_t index = start - first;
            ArenaStartResult& result = output[matchup][index];
            result.start_index = index;
            result.start_coordinate = starts[index].coordinate;
            result.games.resize(rotations);
            for (std::size_t rotation = 0; rotation < rotations; ++rotation) {
                jobs.push_back(ArenaJob{
                    matchup, index, static_cast<std::uint8_t>(rotation),
                    starts[index], result.games[rotation]});
            }
        }
        first += starts.size();
    }
    return jobs;
}

}  // namespace

std::vector<std::vector<ArenaStartResult>> run_arenas_from_starts(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::string& runtime_library_path,
    const std::vector<ArenaMatchup>& matchups,
    const std::uint16_t concurrent_games,
    const std::uint16_t parallel_workers) {
    if (matchups.empty()) throw std::invalid_argument("an arena run needs a matchup");
    if (concurrent_games == 0) {
        throw std::invalid_argument("arena concurrent_games must be positive");
    }
    if (parallel_workers == 0) {
        throw std::invalid_argument("arena parallel_workers must be positive");
    }
    if (max_game_plies == 0) {
        throw std::invalid_argument("max_game_plies must be positive");
    }
    // One runtime per distinct player configuration, shared by every matchup and seat
    // that plays it.
    std::vector<ArenaPlayerConfig> configs;
    std::vector<std::vector<std::size_t>> roles;
    std::size_t start_count = 0;
    for (const ArenaMatchup& matchup : matchups) {
        validate_matchup(matchup, concurrent_games);
        start_count += matchup.starts.size();
        std::vector<std::size_t>& runtimes = roles.emplace_back();
        for (const ArenaEntrant& entrant : matchup.entrants) {
            const auto known = std::find(configs.begin(), configs.end(), entrant.player);
            runtimes.push_back(static_cast<std::size_t>(std::distance(configs.begin(), known)));
            if (known == configs.end()) configs.push_back(entrant.player);
        }
    }
    const std::size_t worker_count = std::min<std::size_t>(parallel_workers, start_count);
    const std::size_t cuda_worker_threads = std::max<std::size_t>(
        1, std::thread::hardware_concurrency() / worker_count);
    std::vector<PlayerRuntime> runtimes;
    runtimes.reserve(configs.size());
    for (ArenaPlayerConfig& config : configs) {
        runtimes.emplace_back(
            std::move(config), max_game_plies, catalog, runtime_library_path,
            cuda_worker_threads, std::span<const PlayerRuntime>(runtimes));
    }
    const bool exclusive = std::any_of(
        runtimes.begin(), runtimes.end(),
        [](const PlayerRuntime& runtime) { return runtime.exclusive(); });
    // The global index of each runtime's first start: the worker that plays it owns the
    // runtime's CUDA sessions; any later worker that plays the runtime opens its own.
    std::vector<std::size_t> first_start(runtimes.size(), start_count);
    for (std::size_t matchup = 0, offset = 0; matchup < matchups.size(); ++matchup) {
        for (const std::size_t runtime : roles[matchup]) {
            first_start[runtime] = std::min(first_start[runtime], offset);
        }
        offset += matchups[matchup].starts.size();
    }
    // Partition by start: one worker owns every rotation of a result. Size the
    // outer containers before launching workers so their destinations stay fixed.
    std::vector<std::vector<ArenaStartResult>> output(matchups.size());
    for (std::size_t m = 0; m < matchups.size(); ++m) {
        output[m].resize(matchups[m].starts.size());
    }
    internal::run_index_partitions(
        start_count,
        parallel_workers,
        [&](std::size_t, const std::size_t begin, const std::size_t end) {
            std::vector<ArenaJob> jobs = plan_jobs(matchups, output, begin, end);
            // Runtimes this worker never plays stay null.
            std::vector<std::optional<PlayerRuntime>> owned(runtimes.size());
            std::vector<const PlayerRuntime*> worker_runtimes(runtimes.size(), nullptr);
            for (const ArenaJob& job : jobs) {
                for (const std::size_t runtime : roles[job.matchup]) {
                    if (worker_runtimes[runtime]) continue;
                    const PlayerRuntime& shared = runtimes[runtime];
                    const bool owner = begin <= first_start[runtime] && first_start[runtime] < end;
                    worker_runtimes[runtime] = !shared.exclusive() || owner
                        ? &shared
                        : &owned[runtime].emplace(shared.with_own_sessions());
                }
            }
            TaskPool pool(exclusive ? cuda_worker_threads - 1 : 0);
            TaskPool player_pool(exclusive ? 1 : 0);
            play_jobs(
                catalog, max_game_plies, matchups, roles, std::move(worker_runtimes),
                std::move(jobs), concurrent_games, pool, player_pool);
        });

    return output;
}

}  // namespace cppsml
