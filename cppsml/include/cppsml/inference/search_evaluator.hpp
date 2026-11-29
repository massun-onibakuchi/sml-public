#pragma once

#include "splendor/action_tree.hpp"
#include "cppsml/common/evaluator.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace cppsml {

// `requests` counts driver batches of pending leaves; `calls` counts actual inference
// Runs after width planning and provider row limits.
struct EvaluatorWork {
    std::uint64_t requests{};
    std::uint64_t calls{};
    std::uint64_t rows{};
    std::uint64_t candidates{};
    std::uint64_t padded_candidates{};
};

// Process-wide monotone counters, including all parallel evaluator workers.
EvaluatorWork evaluator_work();

class EatOnnxSearchEvaluator final : public SearchEvaluator {
public:
    // On CUDA, evaluate() extracts and packs rows on `cuda_feature_threads` threads (the
    // caller included) and runs one or more inference chunks. Calls on the same CUDA
    // evaluator must not run concurrently, as in one self-play or arena worker per CUDA
    // session. A CPU session may serve concurrent callers and works on the calling thread.
    // Thread counts never change the evaluations. `law` is the actor's policy law: every
    // evaluation's policy logits are its law logits (`write_law_logits`).
    EatOnnxSearchEvaluator(
        const std::string& graph_path,
        const std::string& runtime_library_path,
        std::string artifact_identity,
        PolicyLaw law,
        Catalog catalog,
        std::size_t cuda_feature_threads = 1);
    ~EatOnnxSearchEvaluator() override;

    std::vector<SearchEvaluation> evaluate(
        std::span<const SearchEvaluationInput> inputs) override;
    std::string identity() const override;
    bool uses_cuda() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cppsml
