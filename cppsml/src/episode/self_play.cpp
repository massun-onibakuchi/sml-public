#include "cppsml/episode/self_play.hpp"

#include "splendor/seed.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/start.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/partition.hpp"

#include "cppsml/common/task_pool.hpp"
#include "cppsml/search/belief_tracker.hpp"
#include "cppsml/search/worker.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cppsml {
namespace {

struct Job {
    std::size_t index;
    std::size_t group_id() const { return index / kPlayerCount; }
    std::uint8_t orientation() const { return static_cast<std::uint8_t>(index % kPlayerCount); }
};

// Private worker, seeds and tree; shared batch composition can still change floats.
struct Slot {
    std::optional<Job> job{};
    SearchWorker worker;
    Decision decision{};
    detail::EpisodeSeeds seeds{};
    std::uint32_t decision_ordinal{};
    bool searching{};
    bool full_search{true};
    std::vector<SelfPlayDecisionRecord> records{};
    std::unique_ptr<BeliefTracker> tracker{};
    std::span<const SearchEvaluationInput> tracker_rows{};
};

PuctSearchConfig fast_search_config(const PuctSearchConfig& full, const PlayoutCap& cap) {
    PuctSearchConfig fast = full;
    fast.simulation_budget = cap.simulation_budget;
    fast.model_simulations = cap.model_simulations;
    fast.cleanup = cap.cleanup;
    fast.root_noise.reset();
    return fast;
}

class Scheduler {
public:
    Scheduler(
        const Catalog& catalog,
        const std::uint32_t max_game_plies,
        const SearchConfig& search_config,
        const std::optional<PlayoutCap>& playout_cap,
        const std::optional<SearchBeliefConfig>& belief,
        std::shared_ptr<SearchEvaluator> evaluator,
        const std::uint64_t execution_root,
        std::span<const EpisodeStart> starts,
        const std::size_t group_begin,
        const std::size_t group_end,
        const SelfPlayExecution execution,
        TaskPool& pool,
        SelfPlayEpisodeSink& sink,
        const std::atomic<bool>& stop)
        : catalog_(catalog),
          max_game_plies_(max_game_plies),
          search_config_(search_config),
          belief_(belief),
          evaluator_(std::move(evaluator)),
          execution_root_(execution_root),
          starts_(starts),
          next_job_(group_begin * kPlayerCount),
          end_job_(group_end * kPlayerCount),
          pool_(pool),
          sink_(sink),
          stop_(stop) {
        worker_options_.defer_world_policy = execution.defer_world_policy;
        if (playout_cap) {
            full_search_probability_ = playout_cap->full_search_probability;
            worker_options_.fast_search =
                fast_search_config(std::get<PuctSearchConfig>(search_config_), *playout_cap);
        }
        const std::size_t width = std::min<std::size_t>(execution.concurrent_games, end_job_ - next_job_);
        slots_.reserve(width);
        for (std::size_t slot = 0; slot < width; ++slot) {
            slots_.push_back(Slot{.worker = make_worker()});
        }
    }

    // Uncached tracker hypotheses ride the same request as leaves and are folded in first.
    void run() {
        SearchEvaluationBatch batch(slots_.size());
        struct TrackerSpan { Slot* slot; std::size_t begin, size; };
        std::vector<TrackerSpan> tracked;
        while (!stop_.load(std::memory_order_relaxed)) {
            // Only claims read the shared job order, so they run afterwards in slot order.
            pool_.for_each(slots_.size(), [this](const std::size_t slot) {
                advance_claimed(slots_[slot]);
            });
            tracked.clear();
            for (Slot& slot : slots_) {
                if (!slot.job) advance(slot);
                if (slot.tracker_rows.empty()) {
                    batch.add_pending(slot.worker);
                } else {
                    tracked.push_back({&slot, batch.add(slot.tracker_rows), slot.tracker_rows.size()});
                }
            }
            if (batch.empty()) break;
            std::vector<SearchEvaluation> evaluations = batch.request(*evaluator_);
            for (const auto& [slot, begin, size] : tracked) {
                slot->tracker->update(std::span(evaluations).subspan(begin, size));
                slot->tracker_rows = {};
            }
            batch.supply(std::move(evaluations), &pool_);
        }
    }

private:
    const Catalog& catalog_;
    std::uint32_t max_game_plies_;
    const SearchConfig& search_config_;
    std::optional<SearchBeliefConfig> belief_;
    double full_search_probability_{1.0};
    SearchWorkerOptions worker_options_;
    std::shared_ptr<SearchEvaluator> evaluator_;
    std::uint64_t execution_root_;
    std::span<const EpisodeStart> starts_;
    std::size_t next_job_;
    std::size_t end_job_;
    std::vector<Slot> slots_;
    TaskPool& pool_;
    SelfPlayEpisodeSink& sink_;
    const std::atomic<bool>& stop_;

    void advance(Slot& slot) {
        while (true) {
            if (!slot.job && !claim(slot)) return;
            advance_claimed(slot);
            if (slot.job) return;
        }
    }

    void advance_claimed(Slot& slot) {
        while (slot.job) {
            if (!slot.tracker_rows.empty()) return;
            if (!slot.searching) {
                std::vector<TurnChoice> choices;
                if (const std::optional<TerminalFacts> terminal = detail::play_forced(
                        slot.decision, choices, slot.seeds, max_game_plies_, catalog_)) {
                    finish(slot, *terminal);
                    return;
                }
                begin_search(slot);
                slot.searching = true;
            }
            if (!slot.worker.pending().empty()) return;
            apply_decision(slot);
        }
    }

    // MAIN and CLEANUP share the turn seed's class.
    void begin_search(Slot& slot) {
        const PlayerView root = observe_actor(slot.decision);
        const std::uint64_t decision_seed = slot.seeds.decision(slot.decision);
        if (slot.tracker) {
            slot.worker.set_belief(slot.tracker->belief(
                slot.decision, slot.decision.state.current_player, belief_->floor));
        }
        slot.full_search = !worker_options_.fast_search
            || u01(derive64(slot.seeds.decision(slot.decision.state), "playout-cap"))
                < full_search_probability_;
        if (slot.full_search) {
            slot.worker.begin(root, decision_seed, turn_ordinal(slot));
        } else {
            slot.worker.begin_fast(root, decision_seed, turn_ordinal(slot));
        }
    }

    SearchWorker make_worker() const {
        return SearchWorker(
            search_config_, max_game_plies_, catalog_, SearchUse::FullResult, worker_options_);
    }

    bool claim(Slot& slot) {
        if (next_job_ == end_job_) return false;
        const Job job{next_job_++};
        const auto& start = starts_[job.group_id()];
        // Fresh worker per episode: no state crosses games.
        slot.worker = make_worker();
        slot.job = job;
        slot.seeds = internal::addressed_episode_seeds(
            execution_root_, "episode", start.coordinate, job.group_id(), job.orientation());
        slot.decision = Decision{start.state, DecisionPhase::Main};
        slot.decision_ordinal = 0;
        slot.tracker_rows = {};
        slot.tracker = belief_
            ? std::make_unique<BeliefTracker>(
                  catalog_, max_game_plies_, belief_->temperature, belief_->max_concealed)
            : nullptr;
        slot.searching = false;
        slot.records.clear();
        if (start.first_choice) {
            // A fork plays its counterfactual unsearched and unrecorded; the next decision
            // starts the rows.
            const std::vector<TurnChoice> choices =
                decision_choices(slot.decision, max_game_plies_, catalog_);
            if (const std::optional<TerminalFacts> terminal = detail::play_choice(
                    slot.decision, find_choice(choices, *start.first_choice), slot.seeds,
                    max_game_plies_, catalog_)) {
                finish(slot, *terminal);
            }
        }
        return true;
    }

    void apply_decision(Slot& slot) {
        SearchResult result = slot.worker.take_result();
        slot.searching = false;
        const Job job = *slot.job;
        const std::uint64_t root_visit_total = std::accumulate(
            result.visit_counts.begin(), result.visit_counts.end(), std::uint64_t{0});
        const std::uint64_t noise_visit_total = std::accumulate(
            result.noise_visit_counts.begin(),
            result.noise_visit_counts.end(),
            std::uint64_t{0});
        if (slot.decision_ordinal == std::numeric_limits<std::uint32_t>::max()) {
            throw std::logic_error("episode decision ordinal overflows uint32");
        }
        slot.records.push_back(SelfPlayDecisionRecord{
            DecisionRecord{
                job.group_id(),
                job.orientation(),
                slot.decision_ordinal,
                observe_actor(slot.decision).state(),
                static_cast<std::uint16_t>(result.candidate_keys.size()),
                choice_key(result.selected_choice),
                {result.policy_target.begin(), result.policy_target.end()},
                slot.decision.phase,
            },
            turn_ordinal(slot),
            std::move(result.candidate_keys),
            std::move(result.visit_counts),
            std::move(result.noise_visit_counts),
            root_visit_total,
            noise_visit_total,
            result.root_value,
            result.completed_simulations,
            std::move(result.root_priors),
            result.model_simulations,
            slot.full_search,
            result.resolved,
            result.root_evaluator_value,
            std::move(result.mean_action_values),
        });
        ++slot.decision_ordinal;
        if (slot.tracker) observe_choice(slot, result.selected_choice);
        if (const std::optional<TerminalFacts> terminal = detail::play_choice(
                slot.decision, result.selected_choice, slot.seeds, max_game_plies_, catalog_)) {
            finish(slot, *terminal);
        }
    }

    std::uint32_t turn_ordinal(const Slot& slot) const {
        return slot.decision.state.game_ply - starts_[slot.job->group_id()].state.game_ply;
    }

    // The worker's model simulations already scored many of these exact actor views.
    void observe_choice(Slot& slot, const TurnChoice& selected) {
        slot.tracker_rows = slot.tracker->observe(slot.decision, selected, slot.worker);
    }

    // An all-forced episode ends with no record.
    void finish(Slot& slot, const TerminalFacts& terminal) {
        const Job job = *slot.job;
        const std::size_t count = slot.records.size();
        if (count > std::numeric_limits<std::uint32_t>::max()) {
            throw std::logic_error("self-play decision count is outside uint32 range");
        }
        SelfPlayEpisodeRecord episode{
            job.group_id(),
            job.orientation(),
            starts_[job.group_id()].coordinate,
            slot.seeds.episode(),
            static_cast<std::uint32_t>(count),
            starts_[job.group_id()].state.game_ply,
            turn_ordinal(slot),
            terminal,
        };
        slot.job.reset();
        slot.tracker_rows = {};
        sink_.finish(job.index, std::move(episode), std::move(slot.records));
        slot.records = {};
    }
};

}  // namespace

ValidationResult validate_playout_cap(const SearchConfig& full, const PlayoutCap& cap) {
    const auto invalid = [](const char* message) { return ValidationResult{false, message}; };
    const auto* puct = std::get_if<PuctSearchConfig>(&full);
    if (!puct) return invalid("a playout cap needs a PUCT self-play search");
    if (!std::isfinite(cap.full_search_probability) || cap.full_search_probability <= 0.0
        || cap.full_search_probability >= 1.0) {
        return invalid("playout cap full_search_probability must be in (0, 1)");
    }
    if (cap.simulation_budget == 0 || cap.simulation_budget >= puct->simulation_budget) {
        return invalid("a fast search's simulation_budget is positive and below the full one");
    }
    if (cap.model_simulations > puct->model_simulations) {
        return invalid("a fast search runs no more model simulations than the full one");
    }
    if (cap.cleanup.has_value() != puct->cleanup.has_value()) {
        return invalid("a fast search has a CLEANUP allocation exactly when the full one does");
    }
    if (cap.cleanup
        && (cap.cleanup->minimum_visits > puct->cleanup->minimum_visits
            || cap.cleanup->additional_simulations > puct->cleanup->additional_simulations)) {
        return invalid("a fast CLEANUP allocation is no larger than the full one");
    }
    return validate_search_config(fast_search_config(*puct, cap));
}

std::optional<PlayoutCap> parse_playout_cap(const splendor::Json& raw) {
    if (raw.is_null()) return std::nullopt;
    raw.closed({"full_search_probability", "fast_search"}, "playout cap");
    const splendor::Json& fast = raw.at("fast_search");
    fast.closed({"simulation_budget", "model_simulations", "cleanup"}, "fast search");
    return PlayoutCap{
        raw.at("full_search_probability").as_double("full_search_probability"),
        static_cast<std::uint32_t>(fast.at("simulation_budget").as_uint("fast simulation_budget", 32)),
        static_cast<std::uint32_t>(fast.at("model_simulations").as_uint("fast model_simulations", 32)),
        parse_cleanup_allocation(fast.at("cleanup"))};
}

splendor::Json playout_cap_json(const std::optional<PlayoutCap>& cap) {
    using splendor::Json;
    if (!cap) return Json();
    return Json(Json::Object{
        {"full_search_probability", cap->full_search_probability},
        {"fast_search", Json(Json::Object{
             {"simulation_budget", cap->simulation_budget},
             {"model_simulations", cap->model_simulations},
             {"cleanup", cleanup_allocation_json(cap->cleanup)}})}});
}

std::vector<EpisodeStart> self_play_initial_setup_starts(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t execution_root,
    const std::uint64_t group_count) {
    if (group_count == 0
        || group_count > std::numeric_limits<std::size_t>::max() / kPlayerCount) {
        throw std::invalid_argument("self-play group_count is invalid");
    }
    return internal::initial_setup_starts(catalog, max_game_plies, execution_root, 0, group_count);
}

SelfPlayRun::SelfPlayRun(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    ActorSource generator,
    const std::string& runtime_library_path,
    const SearchConfig& search_config,
    const std::optional<PlayoutCap>& playout_cap,
    const std::optional<SearchBeliefConfig>& belief,
    const std::uint64_t execution_root,
    std::vector<EpisodeStart> starts,
    const SelfPlayExecution execution)
    : catalog_(catalog),
      max_game_plies_(max_game_plies),
      generator_(std::move(generator)),
      runtime_library_path_(runtime_library_path),
      search_config_(search_config),
      playout_cap_(playout_cap),
      belief_(belief),
      execution_root_(execution_root),
      starts_(std::move(starts)),
      execution_(execution) {
    if (starts_.empty() || starts_.size() > std::numeric_limits<std::size_t>::max() / kPlayerCount) {
        throw std::invalid_argument("self-play start count is invalid");
    }
    if (execution.concurrent_games == 0) {
        throw std::invalid_argument("self-play concurrent_games must be positive");
    }
    if (execution.parallel_workers == 0) {
        throw std::invalid_argument("self-play parallel_workers must be positive");
    }
    if (max_game_plies == 0) {
        throw std::invalid_argument("max_game_plies must be positive");
    }
    if (actor_policy_law(generator_) != PolicyLaw::Leaf) {
        throw std::invalid_argument("search self-play generates with leaf-law actors only");
    }
    if (const ValidationResult result = validate_search_config(search_config); !result) {
        throw std::invalid_argument("invalid search configuration: " + result.message);
    }
    if (playout_cap) {
        if (const ValidationResult result = validate_playout_cap(search_config, *playout_cap);
            !result) {
            throw std::invalid_argument("invalid playout cap: " + result.message);
        }
    }
    if (belief) {
        if (const ValidationResult result = validate_search_belief(*belief); !result) {
            throw std::invalid_argument("invalid self-play belief: " + result.message);
        }
    }
    // Each exclusive evaluator gets its share of the process CPU budget. Other sessions share.
    const std::size_t worker_count = std::min<std::size_t>(execution.parallel_workers, starts_.size());
    cuda_worker_threads_ = internal::threads_per_worker(worker_count);
    shared_generator_ = open_generator();
}

OpenedActor SelfPlayRun::open_generator() const {
    return open_actor(
        generator_, catalog_, ActorRuntime{runtime_library_path_, cuda_worker_threads_});
}

void SelfPlayRun::run(SelfPlayEpisodeSink& sink, const std::atomic<bool>& stop) const {

    internal::run_index_partitions(
        starts_.size(),
        execution_.parallel_workers,
        [&](const std::size_t worker,
            const std::size_t group_begin,
            const std::size_t group_end) {
            const bool exclusive = shared_generator_.exclusive;
            const std::shared_ptr<SearchEvaluator> evaluator = exclusive && worker != 0
                ? open_generator().evaluator
                : shared_generator_.evaluator;

            TaskPool pool(exclusive ? cuda_worker_threads_ - 1 : 0);
            Scheduler scheduler(
                catalog_,
                max_game_plies_,
                search_config_,
                playout_cap_,
                belief_,
                evaluator,
                execution_root_,
                starts_,
                group_begin,
                group_end,
                execution_,
                pool,
                sink,
                stop);
            scheduler.run();
        });
}

}  // namespace cppsml
