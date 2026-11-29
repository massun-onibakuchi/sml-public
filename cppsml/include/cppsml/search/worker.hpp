#pragma once

#include "cppsml/search/search.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

// Search's batched driver surface (docs/specs/search.md#parallel-roots): a suspendable
// invocation per root and a batch that feeds several of them from one evaluator call.
// Drivers -- arenas, self-play, fixed-state targets, boards -- own their evaluators and
// scheduling; search owns everything between a root and its result. `SearchSession` is the
// synchronous single-root driver over the same worker.
namespace cppsml {

class TaskPool;

namespace internal {
class SearchWorkerImpl;
}  // namespace internal

// What a worker's consumer reads from each result. An arena applies only the selected
// action: its workers expose only `selected_choice()` and stop clean PUCT invocations
// (no root noise, zero move temperature, no tree reuse) once the remaining budget can no
// longer change the selection. Every other worker spends its whole budget and returns the
// full `take_result()`.
enum class SearchUse { FullResult, SelectedAction };

// A worker's execution options beyond its search configuration.
struct SearchWorkerOptions {
    // A playout-capped worker's fast search, which begin_fast() runs in place of the
    // configuration. It is PUCT and may differ from the configuration only in
    // `simulation_budget`, `model_simulations`, `cleanup` and `root_noise`, so the tree,
    // its budget credit and the memo carry across both kinds of invocation.
    std::optional<PuctSearchConfig> fast_search{};
    // How many PUCT simulations are in flight together, under virtual visits, before the
    // driver evaluates their leaves in one call (docs/specs/search.md#leaf-batches): one
    // is the sequential search, whose every simulation reads its predecessor's backup.
    // Every round costs one call: a simulation that waited on an entry another one was
    // expanding carries over into the next round. An execution setting of the driver,
    // not of the search configuration, but above one it changes which leaves a tree
    // expands; a Gumbel worker ignores it.
    std::uint32_t leaf_batch{1};
    // The evaluator needs no actions to return utility, and always defers its policy.
    bool state_only_value{};
};

// One suspended search invocation over one root.
//
// A simulation reaches at most one unexpanded information entry, so an invocation can be
// suspended exactly at its evaluation boundary, or before selecting in an entry whose
// deferred priors it needs. A worker suspends a whole round at once: a Gumbel Sequential
// Halving round, whose simulations descend disjoint subtrees, or a PUCT leaf batch; it
// exposes all of the round's pending leaves and priors together and backs them up in
// simulation order. Native drivers advance several workers over independent roots and
// evaluate their pending leaves as one inference batch; a driver that owns a single worker
// still batches its round. Search semantics, seed addressing, and tree reuse are per worker
// and never observe the driver's batching.
// A worker memoizes the evaluations it receives by exact actor view, so one worker must
// be fed by one evaluator for its whole lifetime.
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

    // Starts one invocation at a MAIN or CLEANUP decision, as its acting seat sees it, and
    // advances it to its first pending leaf. `turn_ordinal` is the episode-relative turn,
    // for move selection only.
    void begin(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal);

    // As begin(), under the worker's fast search.
    void begin_fast(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal);

    // Starts an open-ended invocation (`SearchSession::run_open_ended`). `stop` and
    // `limit` must outlive the invocation.
    void begin_open_ended(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal,
        const SearchStop& stop,
        std::uint32_t root_visit_limit,
        SearchLimit* limit = nullptr);

    // The leaves awaiting evaluation, in simulation order; empty when none. The span and
    // its references stay valid until the next supply().
    std::span<const SearchEvaluationInput> pending() const;

    // Installs one evaluation per pending leaf, in pending() order (each is moved from),
    // and advances to the next pending leaves.
    void supply(std::span<SearchEvaluation> evaluations);

    bool complete() const;
    // Transfers a FullResult worker's complete result once. Tree reuse is independent.
    SearchResult take_result();
    const TurnChoice& selected_choice() const;
    // Simulations the complete invocation ran; a selected-action stop counts only those.
    std::uint32_t completed_simulations() const;
    // Evaluator rows the complete invocation requested, and the calls that carried them.
    std::uint64_t evaluations() const;
    std::uint64_t calls() const;

private:
    std::unique_ptr<internal::SearchWorkerImpl> impl_;
};

// One evaluator's pending leaves, in driver order. Workers must remain alive and
// unmoved from add_pending() through evaluate() or supply(); do not enqueue a worker twice.
// Reuse the buffers across rounds without sharing trees or evaluator groups.
// A failed evaluation aborts the driver; discard the batch after an exception.
class SearchEvaluationBatch {
public:
    explicit SearchEvaluationBatch(std::size_t capacity);

    void add_pending(SearchWorker& worker);
    bool empty() const;
    // Evaluates the pending leaves in one call, then supplies each worker its evaluation,
    // on `pool`'s threads when given (cppsml/common/task_pool.hpp); workers are
    // independent, so the result is the same.
    void evaluate(SearchEvaluator& evaluator, TaskPool* pool = nullptr);
    // evaluate() in two steps, so a driver can request several batches concurrently from
    // distinct evaluators and supply them afterwards. A nonempty batch only.
    std::vector<SearchEvaluation> request(SearchEvaluator& evaluator) const;
    void supply(std::vector<SearchEvaluation> evaluations, TaskPool* pool = nullptr);

private:
    std::vector<SearchWorker*> workers_;
    // `workers_[i]`'s leaves are `inputs_[offsets_[i], offsets_[i + 1])`.
    std::vector<std::size_t> offsets_{0};
    std::vector<SearchEvaluationInput> inputs_;
};

}  // namespace cppsml
