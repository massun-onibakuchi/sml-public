#pragma once

#include "splendor/json.hpp"
#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/evaluator.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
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

// First `turns` episode turns select at `temperature`.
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

// CLEANUP root ignores priors: `minimum_visits` forced per choice, then
// `additional_simulations` under uniform priors; replaces `simulation_budget`.
struct PuctCleanupAllocation {
    std::uint32_t minimum_visits{};
    std::uint32_t additional_simulations{};
    bool operator==(const PuctCleanupAllocation&) const = default;
};

// Endgame sure-win proofs (docs/specs/search.md#endgame-proofs) within `horizon_turns`. Entries
// and root choices get `entry_node_budget` nodes (zero: none); root win proof and played-choice
// check each get `root_node_budget` >= entry budget.
struct SearchProofConfig {
    std::uint32_t horizon_turns{};
    std::uint32_t root_node_budget{};
    std::uint32_t entry_node_budget{};
    bool operator==(const SearchProofConfig&) const = default;
};

// Null valid; else solver horizon, root budget > 0, entry <= root.
ValidationResult validate_proof_config(const std::optional<SearchProofConfig>& proof);

// Certified own win, else `select(scored)` after excluding choices proven losing within `proof`.
std::size_t select_proven_choice(
    const SearchProofConfig& proof,
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    const PlayerView& view,
    std::span<const TurnChoice> choices,
    std::span<const float> logits,
    const std::function<std::size_t(std::span<const float>)>& select);

// Absolute game turns, not episode-relative.
struct PuctPriorOpening {
    std::uint32_t before_game_ply{};
    double temperature{};
    bool operator==(const PuctPriorOpening&) const = default;
};

// Root seat's belief over another seat's concealed reserve
// (docs/specs/search.md#hidden-worlds): nonnegative weight per card id; all-zero or absent
// draws uniformly. Must depend only on root seat's knowledge and public history.
struct ConcealedBelief {
    std::uint8_t seat{};
    std::uint8_t slot{};
    std::array<float, kCardCount> weight{};
    bool operator==(const ConcealedBelief&) const = default;
};

// Concealed-reserve belief (docs/specs/search.md#belief-tracking): `BeliefTracker` posterior
// under own policy at `temperature`, mixed with `floor` uniform; `max_concealed` caps the
// acting seat's concealed count updated by factored posterior conditioning (1..3).
struct SearchBeliefConfig {
    double temperature{};
    double floor{};
    std::uint8_t max_concealed{1};
    bool operator==(const SearchBeliefConfig&) const = default;
};

// Temperature finite >= 0; floor in [0, 1]; max_concealed in [1, kReserveSlotsPerPlayer].
ValidationResult validate_search_belief(const SearchBeliefConfig& belief);

// World-valued leaves (docs/specs/search.md#world-valued-leaves): `Own` values other seats'
// leaves from the root's world while it conceals a card; `OwnKnown` does the same while clearing
// the concealed flag on other seats' revealed reserves (in-distribution for actor-trained nets);
// `All` also values root-seat leaves. Evaluator must support `reveal`.
enum class WorldLeaves : std::uint8_t { None, Own, OwnKnown, All };

struct WorldLeafCalibration {
    double scale{1.0};
    double bias{};
    double two_plus_bias{};
    double progress_bias{};
    bool operator==(const WorldLeafCalibration&) const = default;
};

// `model_simulations`: extra simulations from public-consistent worlds, building other seats'
// statistics while the root conceals a card; zero leaves them at actor-view priors.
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
    // softmax(logits / T), before root noise.
    double prior_temperature{1.0};
    std::optional<PuctPriorOpening> prior_opening{};
    WorldLeaves world_leaves{WorldLeaves::None};
    std::optional<WorldLeafCalibration> world_leaf_calibration{};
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

// Closed JSON contract form; the one parser for all boundaries, semantics in
// `validate_search_config`. `prior_opening` may be absent (null); `world_leaves` present iff
// world-valued. `search_config_json` writes canonical form.
SearchConfig parse_search_config(const splendor::Json& raw);
splendor::Json search_config_json(const SearchConfig& config);

// Shared optional members: null or closed object.
std::optional<SearchProofConfig> parse_proof_config(const splendor::Json& raw);
splendor::Json proof_config_json(const std::optional<SearchProofConfig>& proof);
std::optional<PuctCleanupAllocation> parse_cleanup_allocation(const splendor::Json& raw);
splendor::Json cleanup_allocation_json(const std::optional<PuctCleanupAllocation>& cleanup);
// Null or a valid closed `{temperature, floor}`.
std::optional<SearchBeliefConfig> parse_search_belief(const splendor::Json& raw);
splendor::Json search_belief_json(const std::optional<SearchBeliefConfig>& belief);

// Open-ended capable (docs/specs/search.md#open-ended-invocations): valid noise-free PUCT, tree
// reuse, <= 1 model simulation per root simulation.
ValidationResult validate_open_ended_search(const SearchConfig& config);

// Clean support (docs/specs/search.md#puct): use raw visits when clean visits fall below
// `max(1, ceil(raw_total / 8))`. Training targets apply the same rule.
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
    // Candidate-aligned, before noise/allocation.
    std::vector<float> root_priors;
    float root_evaluator_value{};
    float root_value{};
    // Model simulations are zero unless the root conceals a card.
    std::uint32_t completed_simulations{};
    std::uint32_t model_simulations{};
    bool reused_tree{};
    // Exact: a choice wins outright, all choices exact, or root win proven.
    bool resolved{};
    // Proven losing; neither selected nor taught while some candidate is not.
    std::vector<bool> proven_losing;
};

// `request` is thread-safe; honoured between simulations once the root can produce a result.
class SearchStop {
public:
    void request() noexcept { requested_.store(true, std::memory_order_relaxed); }
    bool requested() const noexcept { return requested_.load(std::memory_order_relaxed); }

private:
    std::atomic<bool> requested_{false};
};

// Root standing on backed-up stats, losing choices excluded while others remain. Leader: most
// visits, lowest index. Challenged: a choice with >= `support` of leader visits (and >= 4) has
// a higher mean.
struct RootStanding {
    std::uint64_t leader_visits{};
    std::uint64_t runner_up_visits{};
    bool challenged{};
};

// Borrowed for the call. `evaluations` counts rows incl. root/deferred priors; `calls`
// evaluator calls. `in_flight` simulations not yet backed up; `headroom` visits before the
// limit. Non-visit roots (CLEANUP allocation, positive temperature) cannot be judged by
// standing.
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

// `due` asked before every round on the invocation thread; `closed` reported exactly once with
// final progress.
class SearchLimit {
public:
    virtual bool due(const SearchProgress& progress) = 0;
    virtual void closed(const SearchProgress& progress) = 0;

protected:
    ~SearchLimit() = default;
};

// `leaf_batch` (docs/specs/search.md#leaf-batches): simulations per evaluator call under
// virtual visits; one is sequential. Above one it changes the trajectory; ignored by Gumbel.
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

    // `root` is the acting seat's view; never reads knowledge it lacks. `turn_ordinal`:
    // episode-relative, MAIN and CLEANUP share it; used only for move selection.
    SearchResult run(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal);

    // Noise-free PUCT with tree reuse; runs until `stop`/`limit` and the root can produce a
    // result, or `root_visit_limit`. Whole tree retained for re-rooting. `stop` and `limit`
    // must outlive the call.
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
