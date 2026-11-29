#pragma once

#include "splendor/json.hpp"
#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/evaluator.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace cppsml {

struct PuctRootNoise {
    double alpha{};
    double epsilon{};
    bool operator==(const PuctRootNoise&) const = default;
};

// The first `turns` turns of an episode, counted from its start, select at `temperature`.
struct PuctOpeningMoveSelection {
    std::uint32_t turns{};
    double temperature{};
    bool operator==(const PuctOpeningMoveSelection&) const = default;
};

struct PuctMoveSelection {
    double temperature{};
    std::optional<PuctOpeningMoveSelection> opening;
    bool operator==(const PuctMoveSelection&) const = default;
};

// A CLEANUP root searched under this allocation ignores the evaluator's priors: each of
// its K choices first receives `minimum_visits` forced simulations, then
// `additional_simulations` follow PUCT under uniform priors. The invocation spends
// `minimum_visits * K + additional_simulations` in place of `simulation_budget`.
struct PuctCleanupAllocation {
    std::uint32_t minimum_visits{};
    std::uint32_t additional_simulations{};
    bool operator==(const PuctCleanupAllocation&) const = default;
};

// Endgame sure-win proofs (docs/specs/search.md#endgame-proofs), independent of PUCT and
// Gumbel statistics, within `horizon_turns` completed turns. Each newly expanded non-root
// entry proves its actor's win, and each root choice that another seat can force a win
// after it, with `entry_node_budget` generated proof nodes, none when zero. The root seat
// proves its own win within `root_node_budget`, at least `entry_node_budget` so a root
// proves whatever its entry proved, and verifies the choice it is about to play within
// another `root_node_budget`. Only proven outcomes enter the tree.
struct SearchProofConfig {
    std::uint32_t horizon_turns{};
    std::uint32_t root_node_budget{};
    std::uint32_t entry_node_budget{};
    bool operator==(const SearchProofConfig&) const = default;
};

// Null is valid; otherwise the horizon is the solver's, the root budget positive and the
// entry budget at most the root budget.
ValidationResult validate_proof_config(const std::optional<SearchProofConfig>& proof);

// Absolute completed game turns, not the invocation's episode-relative ordinal.
struct PuctPriorOpening {
    std::uint32_t before_game_ply{};
    double temperature{};
    bool operator==(const PuctPriorOpening&) const = default;
};

// While the root seat conceals a card, a fixed-budget invocation also runs
// `model_simulations` model simulations, interleaved with its root simulations (an
// open-ended one paces them per `simulation_budget` root simulations): they build the
// other seats' statistics from worlds the public could hold. Zero leaves those seats to
// their actor-view priors wherever the root seat's card is hidden from them.
struct PuctSearchConfig {
    std::uint32_t simulation_budget{};
    double c_puct{};
    double fpu_reduction{};
    std::optional<PuctRootNoise> root_noise;
    PuctMoveSelection move_selection;
    bool reuse_tree{};
    std::optional<PuctCleanupAllocation> cleanup{};
    std::uint32_t model_simulations{};
    std::optional<SearchProofConfig> proof{};
    // Search prior softmax(logits / T), before root noise.
    double prior_temperature{1.0};
    std::optional<PuctPriorOpening> prior_opening{};
    bool operator==(const PuctSearchConfig&) const = default;
};

struct GumbelSearchConfig {
    std::uint32_t simulation_budget{};
    std::uint16_t max_considered_candidates{};
    double improvement_scale{1.0};
    bool reuse_tree{};
    std::uint32_t model_simulations{};
    std::optional<SearchProofConfig> proof{};
    bool operator==(const GumbelSearchConfig&) const = default;
};

using SearchConfig = std::variant<PuctSearchConfig, GumbelSearchConfig>;

ValidationResult validate_search_config(const SearchConfig& config);

// The resolved JSON form of a search configuration: the closed object of its contract,
// every field typed and bounded (a PUCT `prior_opening` may be absent, reading as null).
// Every boundary (Python, browser, tools) hands a configuration over in this form and the
// parser is its one reader; `validate_search_config` then owns the semantics.
// `search_config_json` writes the canonical form, every member present.
SearchConfig parse_search_config(const splendor::Json& raw);
splendor::Json search_config_json(const SearchConfig& config);

// The same for the optional members that other configurations share: null or the closed
// proof object, and null or the closed CLEANUP allocation.
std::optional<SearchProofConfig> parse_proof_config(const splendor::Json& raw);
splendor::Json proof_config_json(const std::optional<SearchProofConfig>& proof);
std::optional<PuctCleanupAllocation> parse_cleanup_allocation(const splendor::Json& raw);
splendor::Json cleanup_allocation_json(const std::optional<PuctCleanupAllocation>& cleanup);

// Whether `config` can run open-ended invocations (`SearchSession::run_open_ended`,
// docs/specs/search.md#open-ended-invocations): a valid noise-free PUCT configuration with
// tree reuse and at most one model simulation per root simulation.
ValidationResult validate_open_ended_search(const SearchConfig& config);

// PUCT clean support (docs/specs/search.md#puct): a root's effective counts are its raw
// visits when its clean (noise-free) visits `raw_total - noise_total` fall below
// `max(1, ceil(raw_total / 8))`, otherwise its clean visits. Noise-cleaned training targets
// apply the same rule to stored root statistics.
constexpr bool puct_clean_support_fallback(
    const std::uint64_t raw_total, const std::uint64_t noise_total) noexcept {
    const std::uint64_t ceiling = raw_total / 8 + (raw_total % 8 != 0 ? 1 : 0);
    return raw_total - noise_total < (ceiling > 1 ? ceiling : 1);
}

struct SearchResult {
    std::string algorithm_contract;
    std::vector<std::string> candidate_keys;
    std::vector<double> policy_target;
    TurnChoice selected_choice;
    std::vector<std::uint64_t> visit_counts;
    std::vector<std::uint64_t> noise_visit_counts;
    std::vector<std::optional<double>> mean_action_values;
    // The evaluator's root priors, candidate-aligned, before noise or allocation.
    std::vector<float> root_priors;
    float root_evaluator_value{};
    float root_value{};
    // Root simulations this invocation completed, and model simulations; the latter are
    // zero whenever the root seat conceals no card.
    std::uint32_t completed_simulations{};
    std::uint32_t model_simulations{};
    bool reused_tree{};
    // The root was exactly resolved: some choice wins outright, every choice is exact, or
    // the root seat's sure win is proven.
    bool resolved{};
    // Per candidate: another seat is proven to force a win after it. Such candidates are
    // neither selected nor taught while some candidate is not.
    std::vector<bool> proven_losing;
};

// Ends an open-ended invocation cooperatively. `request` is safe from any thread; the
// invocation honours it between simulations, once its root can produce a result.
class SearchStop {
public:
    void request() noexcept { requested_.store(true, std::memory_order_relaxed); }
    bool requested() const noexcept { return requested_.load(std::memory_order_relaxed); }

private:
    std::atomic<bool> requested_{false};
};

// Where an open-ended invocation's root stands among its choices in play (a choice
// proven losing is out of play while another is not), on backed-up statistics only.
// The leader holds the most visits, lowest index first, the runner-up the next most. The
// root is challenged when a choice holding at least `support` of the leader's visits,
// and at least four, has a greater mean value than the leader.
struct RootStanding {
    std::uint64_t leader_visits{};
    std::uint64_t runner_up_visits{};
    bool challenged{};
};

// An open-ended invocation between two rounds, as its `SearchLimit` sees it: borrowed for
// the call. `simulations` and `model_simulations` are the ones the invocation completed,
// `evaluations` the evaluator rows it requested, its root's and deferred priors included,
// and `calls` the evaluator calls that carried them. `in_flight` root simulations carried
// over from the last round have not backed up yet, and `headroom` is how many more root
// visits may start before the visit limit. A resolved root's selection is exact; a root
// that does not select by visits (a CLEANUP-allocation root selects by value, a positive
// temperature samples) cannot be judged by its visit standing.
class SearchProgress {
public:
    std::uint64_t simulations{};
    std::uint64_t model_simulations{};
    std::uint64_t evaluations{};
    std::uint64_t calls{};
    std::uint64_t in_flight{};
    std::uint64_t headroom{};
    bool resolved{};
    bool selects_by_visits{};

    virtual RootStanding standing(double support) const = 0;

protected:
    ~SearchProgress() = default;
};

// Ends an open-ended invocation from its own progress, as `SearchStop` ends it from
// outside. The invocation asks `due` before every round, on its own thread, and ends as
// `SearchStop` ends it once the answer is yes; it reports `closed` exactly once when it
// ends, however it ended, with its final progress, so a limit that outlives several
// invocations over one decision accounts for each one's work.
class SearchLimit {
public:
    virtual bool due(const SearchProgress& progress) = 0;
    virtual void closed(const SearchProgress& progress) = 0;

protected:
    ~SearchLimit() = default;
};

// `leaf_batch` is how many PUCT simulations descend together, under virtual visits, before
// one evaluator call scores their leaves (docs/specs/search.md#leaf-batches); one is the
// sequential search. It is an execution setting, but above one it changes the trajectory,
// so comparisons hold it fixed. A Gumbel configuration ignores it.
class SearchSession {
public:
    SearchSession(
        SearchConfig config,
        std::shared_ptr<SearchEvaluator> evaluator,
        std::uint32_t max_game_plies,
        Catalog catalog,
        std::uint32_t leaf_batch = 1);
    ~SearchSession();

    SearchSession(SearchSession&&) noexcept;
    SearchSession& operator=(SearchSession&&) noexcept;
    SearchSession(const SearchSession&) = delete;
    SearchSession& operator=(const SearchSession&) = delete;

    // `root` is the acting seat's own view of its decision; the search never reads
    // knowledge that seat lacks. `turn_ordinal` is the decision's episode-relative
    // zero-based turn; a turn's MAIN and CLEANUP share it. It is used solely for move
    // selection.
    SearchResult run(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal);

    // An open-ended invocation: noise-free PUCT with tree reuse, simulating past any
    // budget until `stop` is requested or `limit`, if any, is due, and the root can
    // produce a result, or until the root's aggregate visits reach `root_visit_limit`.
    // Its whole tree is retained, so the next invocation may re-root to any observed
    // descendant or to the same decision. `stop` and `limit` must outlive the call.
    SearchResult run_open_ended(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal,
        const SearchStop& stop,
        std::uint32_t root_visit_limit,
        SearchLimit* limit = nullptr);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cppsml
