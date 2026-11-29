#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace cppsml::internal {

// Execution cost of one batched ONNX call in padded candidate cells: a chunk costs
// `call_cost_cells` plus rows * widest-row cells. Row costs are partition-invariant.
struct EvaluationChunkPolicy {
    std::size_t call_cost_cells;
    // No chunk of two or more rows pads beyond this; a single wider row runs alone.
    std::size_t padded_cell_limit;
};

// Least-cost partition of rows, sorted stably by width, into contiguous padded chunks.
std::vector<std::vector<std::size_t>> plan_evaluation_chunks(
    std::span<const std::size_t> widths,
    const EvaluationChunkPolicy& policy);

std::vector<std::vector<std::size_t>> plan_gpu_chunks(
    std::span<const std::size_t> widths, bool dense_cuda);

}  // namespace cppsml::internal
