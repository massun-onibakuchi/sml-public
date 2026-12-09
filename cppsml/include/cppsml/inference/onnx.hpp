#pragma once

#include "cppsml/eat/evaluation.hpp"
#include "cppsml/eat/features.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cppsml {

class EatOnnxEvaluator {
public:
    // `pool_card_tokens`: `eat_pool_card_tokens`, bound into each session. CPU runs on
    // `cpu_threads` (caller included); GPU uses one.
    EatOnnxEvaluator(
        const std::string& graph_path,
        const std::string& runtime_library_path,
        const EatPoolCardTokens& pool_card_tokens,
        std::size_t cpu_threads = 1);
    ~EatOnnxEvaluator();

    EatOnnxEvaluator(EatOnnxEvaluator&&) noexcept;
    EatOnnxEvaluator& operator=(EatOnnxEvaluator&&) noexcept;
    EatOnnxEvaluator(const EatOnnxEvaluator&) = delete;
    EatOnnxEvaluator& operator=(const EatOnnxEvaluator&) = delete;

    EvaluationBatch evaluate(
        std::span<const EatFeatureRow* const> rows, const RowLoop& loop = {}) const;
    bool uses_cuda() const;
    // Dense CUDA graphs compute every padded candidate.
    bool uses_dense_cuda() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

struct TensorInterfaceSpec {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> dimensions;
    std::vector<std::string> symbols;
};

struct OnnxProviderSpec {
    std::string name;
    std::vector<std::pair<std::string, std::string>> options;
};

struct OnnxExecutionInfo {
    std::string resolved_provider;
    std::string configuration;
    // Ordered ORT chain for CPU/CUDA; empty for TensorRT (graph-keyed engine caches).
    std::vector<OnnxProviderSpec> provider_chain;
};

// No GPU initialization.
OnnxExecutionInfo onnx_execution_info(const std::string& runtime_library_path);

std::vector<TensorInterfaceSpec> eat_onnx_input_specs();
std::vector<TensorInterfaceSpec> onnx_output_specs();

// Fresh session; writes `[batch_size, candidate_width]` policy logits, `[batch_size, 3]` WDL
// logits, `[batch_size]` WDL values.
void evaluate_eat_onnx_tensors(
    const std::string& graph_path,
    const std::string& runtime_library_path,
    std::size_t batch_size,
    std::size_t candidate_width,
    const float* entity_tokens,
    const std::uint8_t* entity_masks,
    const float* candidate_action_tokens,
    const std::int64_t* entity_reference_indices,
    const std::uint8_t* action_masks,
    const float* decision_context,
    const std::uint8_t* eligible_nobles,
    const std::uint8_t* unknown_cards,
    const float* pool_card_tokens,
    float* policy_logits,
    float* wdl_logits,
    float* wdl_values);

}  // namespace cppsml
