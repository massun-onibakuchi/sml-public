#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace cppsml::internal {

// Chunk cost in padded cells: `call_cost_cells` + rows * widest width.
struct EvaluationChunkPolicy {
    std::size_t call_cost_cells;
    // Multi-row chunks never exceed this; wider single rows run alone.
    std::size_t padded_cell_limit;
};

std::vector<std::vector<std::size_t>> plan_evaluation_chunks(
    std::span<const std::size_t> widths,
    const EvaluationChunkPolicy& policy);

std::vector<std::vector<std::size_t>> plan_gpu_chunks(
    std::span<const std::size_t> widths, bool dense_cuda);

}  // namespace cppsml::internal
