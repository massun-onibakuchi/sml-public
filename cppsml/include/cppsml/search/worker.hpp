#pragma once

#include "cppsml/search/search.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

// Batched search driver surface (docs/specs/search.md#parallel-roots).
namespace cppsml {

class TaskPool;

namespace internal {
class SearchWorkerImpl;
}  // namespace internal

// SelectedAction stops clean PUCT invocations (no noise, zero temperature, no reuse) once the
// selection is locked.
enum class SearchUse { FullResult, SelectedAction };

struct SearchWorkerOptions {
    // Run by begin_fast(). PUCT, differing only in `simulation_budget`, `model_simulations`,
    // `cleanup`, `root_noise`, so tree, credit and memo carry across.
    std::optional<PuctSearchConfig> fast_search{};
    // In-flight PUCT simulations per evaluator call (docs/specs/search.md#leaf-batches); 1 =
    // sequential. Gumbel ignores it.
    std::uint32_t leaf_batch{1};
    bool state_only_value{};
    // Joint evaluator: request the actor view of a world-valued leaf on demand, not speculatively.
    bool defer_world_policy{};
};

// One search invocation over one root, suspended a round at a time at its evaluation boundary.
// Search results never observe driver batching.
//
// Memoizes by exact actor view: feed one worker from one evaluator for its lifetime.
class SearchWorker {
public:
    SearchWorker(
        SearchConfig config,
        std::uint32_t max_game_plies,
        Catalog catalog,
        SearchUse use,
        SearchWorkerOptions options = {});
    ~SearchWorker();

    SearchWorker(SearchWorker&&) noexcept;
    SearchWorker& operator=(SearchWorker&&) noexcept;
    SearchWorker(const SearchWorker&) = delete;
    SearchWorker& operator=(const SearchWorker&) = delete;

    // MAIN or CLEANUP. `turn_ordinal`: episode-relative, move selection only.
    void begin(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal);

    void begin_fast(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal);

    // `stop` and `limit` must outlive the invocation.
    void begin_open_ended(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal,
        const SearchStop& stop,
        std::uint32_t root_visit_limit,
        SearchLimit* limit = nullptr);

    // Root seat's beliefs over others' concealed reserves (docs/specs/search.md#hidden-worlds);
    // empty = uniform prior. Set before begin() from public information and own knowledge only.
    void set_belief(std::vector<ConcealedBelief> belief);

    // Simulation order; valid until the next supply().
    std::span<const SearchEvaluationInput> pending() const;

    // This evaluator's memoized policy logits in canonical legal-choice order, or
    // empty if not scored. Borrowed until the worker next advances, begins or resets.
    std::span<const float> recalled_policy(const PlayerView& view) const;

    // In pending() order; moved from.
    void supply(std::span<SearchEvaluation> evaluations);

    bool complete() const;
    // FullResult only; once.
    SearchResult take_result();
    const TurnChoice& selected_choice() const;
    std::uint32_t completed_simulations() const;
    std::uint64_t evaluations() const;
    std::uint64_t calls() const;

private:
    std::unique_ptr<internal::SearchWorkerImpl> impl_;
};

// Workers must stay alive and unmoved through evaluate()/supply(); never enqueue twice. Discard
// after an exception.
class SearchEvaluationBatch {
public:
    explicit SearchEvaluationBatch(std::size_t capacity);

    void add_pending(SearchWorker& worker);
    // Driver-owned rows in the same request; returns their first output index.
    std::size_t add(std::span<const SearchEvaluationInput> inputs);
    bool empty() const;
    void evaluate(SearchEvaluator& evaluator, TaskPool* pool = nullptr);
    // Split evaluate(), for concurrent requests to distinct evaluators. Nonempty only.
    std::vector<SearchEvaluation> request(SearchEvaluator& evaluator) const;
    void supply(std::vector<SearchEvaluation> evaluations, TaskPool* pool = nullptr);

private:
    std::vector<SearchWorker*> workers_;
    std::vector<std::size_t> offsets_;
    std::vector<SearchEvaluationInput> inputs_;
};

}  // namespace cppsml
