#pragma once

#include "cppsml/actor/actor.hpp"
#include "cppsml/episode/supervised.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/episode/start.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cppsml {

// `decision_count` counts recorded decisions; `turn_count` counts every completed turn
// from the start state's `start_game_ply`, forced and terminal turns included.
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

// One searched decision: a turn-start MAIN or a same-actor CLEANUP after the draw.
// `decision.observation` is that decision's state as its actor saw it; a decision with
// exactly one legal choice is played without search and leaves no record.
// `turn_ordinal` is the episode-relative turn, `observation.game_ply - start_game_ply`,
// which a turn's MAIN and CLEANUP share.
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
    // The evaluator's choice-aligned root priors before any noise or allocation, and
    // the model simulations the search ran while the actor concealed a card.
    std::vector<float> root_priors;
    std::uint32_t model_simulations{};
    // The turn's scheduled search class under a playout cap (always full without one),
    // whether the root was exactly resolved, and the evaluator's value at the root.
    bool full_search{true};
    bool root_resolved{};
    float root_evaluator_value{};
    // Each choice's mean backed-up value for the acting seat, null where the root never
    // visited it: with the visits, what improvement targets need beyond the stored one.
    std::vector<std::optional<double>> mean_action_values;
};

using SelfPlayDecisionRecord = SearchedDecisionRecord<float>;

// Playout cap randomization. Each turn draws `u01(derive64(turn seed, "playout-cap"))`:
// below `full_search_probability` its MAIN and CLEANUP searches are full -- the self-play
// configuration -- otherwise fast: that configuration with this budget, model simulations
// and CLEANUP allocation, and no root noise. Both classes share one worker per episode.
// A cap shrinks a PUCT configuration: a probability in (0, 1), a positive budget below the
// full one, no more model simulations, and a CLEANUP allocation exactly when the full
// configuration has one, with a minimum and additional simulations no larger.
struct PlayoutCap {
    double full_search_probability{};
    std::uint32_t simulation_budget{};
    std::uint32_t model_simulations{};
    std::optional<PuctCleanupAllocation> cleanup;
};

// Whether `cap` shrinks the PUCT configuration `full` as above, its fast configuration
// itself a valid search.
ValidationResult validate_playout_cap(const SearchConfig& full, const PlayoutCap& cap);

// The resolved JSON form of a playout cap (`parse_search_config`'s convention): null, or
// `{full_search_probability, fast_search: {simulation_budget, model_simulations, cleanup}}`.
std::optional<PlayoutCap> parse_playout_cap(const splendor::Json& raw);
splendor::Json playout_cap_json(const std::optional<PlayoutCap>& cap);

// Receives each episode the moment it finishes, from the thread that played it: calls for
// different episodes may run concurrently and in any order. `job` is the episode's position
// in source order, `kPlayerCount * group_id + orientation` over the run's starts.
class SelfPlayEpisodeSink {
public:
    virtual ~SelfPlayEpisodeSink() = default;
    virtual void finish(
        std::size_t job,
        SelfPlayEpisodeRecord episode,
        std::vector<SelfPlayDecisionRecord> decisions) = 0;
};

// The starts of `group_count` initial-setup groups.
std::vector<EpisodeStart> self_play_initial_setup_starts(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t execution_root,
    std::uint64_t group_count);

// One self-play run over `starts`, one orientation per seat in each group, every seat
// played by the `generator` actor, whose logits must be a leaf law: its rows label the supervised fit.
// Construction validates every setting and opens the shared evaluator; `catalog` must
// outlive the run. `concurrent_games` and `parallel_workers` are execution settings, not
// source contracts. Each parallel worker advances up to `concurrent_games` episodes in
// lockstep over a contiguous range of groups. Workers share one evaluator unless it is
// exclusive (`OpenedActor`), when each owns one. Neither setting changes seed addressing,
// search settings, or source order. Different batch membership may change floating-point
// results, so reproduction requires the same resolved execution.
class SelfPlayRun {
public:
    SelfPlayRun(
        const Catalog& catalog,
        std::uint32_t max_game_plies,
        ActorSource generator,
        const std::string& runtime_library_path,
        const SearchConfig& search_config,
        const std::optional<PlayoutCap>& playout_cap,
        std::uint64_t execution_root,
        std::vector<EpisodeStart> starts,
        std::uint16_t concurrent_games,
        std::uint16_t parallel_workers = 1);

    std::size_t episode_count() const noexcept { return kPlayerCount * starts_.size(); }

    // Plays every episode into `sink`, returning once all have finished; once `stop` is
    // set, workers return after their current step and unfinished episodes never reach
    // the sink.
    void run(SelfPlayEpisodeSink& sink, const std::atomic<bool>& stop) const;

private:
    OpenedActor open_generator() const;

    const Catalog& catalog_;
    std::uint32_t max_game_plies_;
    ActorSource generator_;
    std::string runtime_library_path_;
    SearchConfig search_config_;
    std::optional<PlayoutCap> playout_cap_;
    std::uint64_t execution_root_;
    std::vector<EpisodeStart> starts_;
    std::uint16_t concurrent_games_;
    std::uint16_t parallel_workers_;
    std::size_t cuda_worker_threads_{1};
    OpenedActor shared_generator_;
};

}  // namespace cppsml
