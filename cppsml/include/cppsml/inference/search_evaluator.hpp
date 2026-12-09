#pragma once

#include "cppsml/common/evaluator.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace cppsml {

// `requests`: driver batches; `calls`: actual Runs after chunking.
struct EvaluatorWork {
    std::uint64_t requests{};
    std::uint64_t calls{};
    std::uint64_t rows{};
    std::uint64_t candidates{};
    std::uint64_t padded_candidates{};
};

// Process-wide monotone counters.
EvaluatorWork evaluator_work();

class EatOnnxSearchEvaluator final : public SearchEvaluator {
public:
    // CUDA: rows extracted on `cuda_feature_threads` (caller included); calls must not be
    // concurrent. CPU: concurrent callers ok; each Run uses `cpu_inference_threads` (caller
    // included). Thread counts never change results. Policy logits are `law` logits
    // (`write_law_logits`).
    EatOnnxSearchEvaluator(
        const std::string& graph_path,
        const std::string& runtime_library_path,
        std::string artifact_identity,
        PolicyLaw law,
        Catalog catalog,
        std::size_t cuda_feature_threads = 1,
        std::size_t cpu_inference_threads = 1);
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
