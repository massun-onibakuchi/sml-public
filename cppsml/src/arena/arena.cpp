#include "cppsml/arena/arena.hpp"

#include "scheduler_internal.hpp"

#include "cppsml/common/game.hpp"
#include "cppsml/common/partition.hpp"
#include "cppsml/common/task_pool.hpp"
#include "cppsml/common/start.hpp"

#include <algorithm>
#include <deque>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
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
                if (config.belief) {
                    if (const ValidationResult result = validate_search_belief(*config.belief); !result) {
                        return prefixed("search ", result);
                    }
                }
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

void validate_matchup(const ArenaMatchup& matchup, const std::uint16_t concurrent_games) {
    if (matchup.starts.empty()) throw std::invalid_argument("arena starts are empty");
    for (const EpisodeStart& start : matchup.starts) {
        require_player_count(start.state);
        if (start.state.player_count != matchup.entrants.size()) {
            throw std::invalid_argument("an arena matchup seats one entrant per seat");
        }
    }
    for (const ArenaEntrant& entrant : matchup.entrants) {
        require(matchup.clock ? validate_clocked_arena_player(entrant.player)
                              : validate_arena_player(entrant.player));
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
    }
}

const ActorSource* actor_of(const ArenaPlayerConfig& player) {
    if (const auto* search = std::get_if<ModelSearchArenaPlayer>(&player)) return &search->actor;
    if (const auto* raw = std::get_if<ModelRawArenaPlayer>(&player)) return &raw->actor;
    return nullptr;
}

// Thread-safe evaluators are kept for the run; exclusive actors are opened per worker.
class ArenaActors {
public:
    ArenaActors(const Catalog& catalog, ActorRuntime runtime)
        : catalog_(catalog), runtime_(std::move(runtime)) {}

    OpenedActor acquire(const ActorSource& source) {
        {
            const std::lock_guard lock(mutex_);
            const auto known = std::find_if(actors_.begin(), actors_.end(),
                [&](const auto& entry) { return *entry.first == source; });
            if (known == actors_.end()) {
                auto opened = open_actor(source, catalog_, runtime_);
                actors_.emplace_back(&source, opened.exclusive ? nullptr : opened.evaluator);
                return opened;
            }
            if (known->second) return {known->second, false};
        }
        return open_actor(source, catalog_, runtime_);
    }

private:
    const Catalog& catalog_;
    ActorRuntime runtime_;
    std::mutex mutex_;
    std::vector<std::pair<const ActorSource*, std::shared_ptr<SearchEvaluator>>> actors_;
};

void play_partition(
    const Catalog& catalog, const std::uint32_t max_game_plies,
    const std::vector<ArenaMatchup>& matchups, const std::uint16_t concurrent_games,
    const std::size_t worker_threads, ArenaActors& actors,
    std::vector<std::vector<ArenaStartResult>>& output,
    const std::size_t begin, const std::size_t end) {
    std::vector<const ActorSource*> sources;
    std::vector<std::shared_ptr<SearchEvaluator>> evaluators;
    bool uses_cuda = false;
    std::deque<WorkerMatchup> schedules;  // Jobs borrow their schedule.
    std::vector<ArenaJob> jobs;
    jobs.reserve((end - begin) * kMaxPlayers);
    std::size_t first = 0;
    for (std::size_t matchup = 0; matchup < matchups.size(); ++matchup) {
        const auto& setup = matchups[matchup];
        const auto& starts = setup.starts;
        const std::size_t rotations = setup.entrants.size();
        const auto offset = first;
        first += starts.size();
        const auto from = std::max(begin, offset);
        const auto to = std::min(end, first);
        if (from >= to) continue;
        WorkerMatchup& schedule = schedules.emplace_back(WorkerMatchup{setup});
        for (std::size_t player = 0; player < rotations; ++player) {
            const ActorSource* source = actor_of(setup.entrants[player].player);
            if (!source) continue;
            const auto known = std::find_if(sources.begin(), sources.end(),
                [&](const ActorSource* candidate) { return *candidate == *source; });
            schedule.actors[player] = static_cast<std::size_t>(std::distance(sources.begin(), known));
            if (known == sources.end()) {
                auto opened = actors.acquire(*source);
                uses_cuda |= opened.exclusive;
                sources.push_back(source);
                evaluators.push_back(std::move(opened.evaluator));
            }
        }
        for (std::size_t start = from; start < to; ++start) {
            const std::size_t index = start - offset;
            ArenaStartResult& result = output[matchup][index];
            result.start_index = index;
            result.start_coordinate = starts[index].coordinate;
            result.games.resize(rotations);
            for (std::size_t rotation = 0; rotation < rotations; ++rotation) {
                jobs.push_back(ArenaJob{
                    schedule, index, static_cast<std::uint8_t>(rotation),
                    starts[index], result.games[rotation]});
            }
        }
    }
    TaskPool pool(uses_cuda ? worker_threads - 1 : 0);
    TaskPool actor_pool(uses_cuda && evaluators.size() > 1 ? 1 : 0);
    play_jobs(catalog, max_game_plies, evaluators, jobs, concurrent_games, pool, actor_pool);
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
    std::size_t start_count = 0;
    std::vector<std::vector<ArenaStartResult>> output;
    output.reserve(matchups.size());
    for (const ArenaMatchup& matchup : matchups) {
        validate_matchup(matchup, concurrent_games);
        start_count += matchup.starts.size();
        output.emplace_back(matchup.starts.size());
    }
    const std::size_t worker_count = std::min<std::size_t>(parallel_workers, start_count);
    const std::size_t worker_threads = internal::threads_per_worker(worker_count);
    ArenaActors actors(catalog, ActorRuntime{runtime_library_path, worker_threads});
    internal::run_index_partitions(
        start_count, parallel_workers,
        [&](std::size_t, const std::size_t begin, const std::size_t end) {
            play_partition(catalog, max_game_plies, matchups, concurrent_games, worker_threads,
                           actors, output, begin, end);
        });
    return output;
}

}  // namespace cppsml
