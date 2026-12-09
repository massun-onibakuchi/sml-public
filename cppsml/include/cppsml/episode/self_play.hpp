#pragma once

#include "cppsml/actor/actor.hpp"
#include "cppsml/episode/supervised.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/common/start.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cppsml {

// Turns from `start_game_ply`, forced and terminal included.
struct SelfPlayEpisodeRecord {
    std::uint64_t group_id{};
    std::uint8_t orientation{};
    std::uint64_t start_coordinate{};
    std::uint64_t episode_seed{};
    std::uint32_t decision_count{};
    std::uint32_t start_game_ply{};
    std::uint32_t turn_count{};
    TerminalFacts terminal;
};

// `turn_ordinal` = `observation.game_ply - start_game_ply`.
template <typename Probability>
struct SearchedDecisionRecord {
    PolicyDecisionRecord<Probability> decision;
    std::uint32_t turn_ordinal{};
    std::vector<std::string> candidate_keys;
    std::vector<std::uint64_t> visit_counts;
    std::vector<std::uint64_t> noise_visit_counts;
    std::uint64_t root_visit_total{};
    std::uint64_t noise_visit_total{};
    float root_value{};
    std::uint32_t completed_simulations{};
    // Root priors before noise or allocation.
    std::vector<float> root_priors;
    std::uint32_t model_simulations{};
    bool full_search{true};
    bool root_resolved{};
    float root_evaluator_value{};
    // Null where the root never visited the choice.
    std::vector<std::optional<double>> mean_action_values;
};

using SelfPlayDecisionRecord = SearchedDecisionRecord<float>;

// Each turn draws `u01(derive64(turn seed, "playout-cap"))`; below `full_search_probability` it
// searches full, else fast (this budget, no root noise). Valid: probability in (0, 1), budget
// below full, no more model simulations, CLEANUP allocation exactly when full has one and no
// larger.
struct PlayoutCap {
    double full_search_probability{};
    std::uint32_t simulation_budget{};
    std::uint32_t model_simulations{};
    std::optional<PuctCleanupAllocation> cleanup;
};

ValidationResult validate_playout_cap(const SearchConfig& full, const PlayoutCap& cap);

// JSON: null or `{full_search_probability, fast_search: {simulation_budget, model_simulations,
// cleanup}}`.
std::optional<PlayoutCap> parse_playout_cap(const splendor::Json& raw);
splendor::Json playout_cap_json(const std::optional<PlayoutCap>& cap);

// May be called concurrently, in any order. `job` = `kPlayerCount * group_id + orientation`.
class SelfPlayEpisodeSink {
public:
    virtual ~SelfPlayEpisodeSink() = default;
    virtual void finish(
        std::size_t job,
        SelfPlayEpisodeRecord episode,
        std::vector<SelfPlayDecisionRecord> decisions) = 0;
};

std::vector<EpisodeStart> self_play_initial_setup_starts(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t execution_root,
    std::uint64_t group_count);

struct SelfPlayExecution {
    std::uint16_t concurrent_games;
    std::uint16_t parallel_workers;
    bool defer_world_policy{};
};

// `generator` logits must be a leaf law; `catalog` must outlive the run. Execution settings
// keep seeds and source order, but batching may change floats. `belief`: per-episode tracker
// (docs/specs/search.md#belief-tracking).
class SelfPlayRun {
public:
    SelfPlayRun(
        const Catalog& catalog,
        std::uint32_t max_game_plies,
        ActorSource generator,
        const std::string& runtime_library_path,
        const SearchConfig& search_config,
        const std::optional<PlayoutCap>& playout_cap,
        const std::optional<SearchBeliefConfig>& belief,
        std::uint64_t execution_root,
        std::vector<EpisodeStart> starts,
        SelfPlayExecution execution);

    std::size_t episode_count() const noexcept { return kPlayerCount * starts_.size(); }

    // After `stop`, unfinished episodes never reach the sink.
    void run(SelfPlayEpisodeSink& sink, const std::atomic<bool>& stop) const;

private:
    OpenedActor open_generator() const;

    const Catalog& catalog_;
    std::uint32_t max_game_plies_;
    ActorSource generator_;
    std::string runtime_library_path_;
    SearchConfig search_config_;
    std::optional<PlayoutCap> playout_cap_;
    std::optional<SearchBeliefConfig> belief_;
    std::uint64_t execution_root_;
    std::vector<EpisodeStart> starts_;
    SelfPlayExecution execution_;
    std::size_t cuda_worker_threads_{1};
    OpenedActor shared_generator_;
};

}  // namespace cppsml
