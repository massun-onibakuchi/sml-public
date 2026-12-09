#include "cppsml/inference/search_evaluator.hpp"

#include "cppsml/eat/evaluation.hpp"
#include "onnx_search_evaluator_internal.hpp"
#include "cppsml/common/task_pool.hpp"

#include "cppsml/inference/onnx.hpp"
#include "cppsml/policy/action_law.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cppsml {

namespace {
// Packed graph pads only the candidate grid and logits. Call cost (cells) is a tuning estimate;
// recalibrate with `CPPSML_BENCH_CALIBRATE=1 cppsml_inference_benchmark`.
constexpr internal::EvaluationChunkPolicy kCpuPackedChunkPolicy{412, 16384};
// 256-row width-sorted chunks beat 64/128/512 on L4 TensorRT for Gumbel steps (up to 2,048
// rows) and keep one call per one-leaf step (2026-10-02 self-play throughput report).
constexpr std::size_t kGpuChunkRows = 256;
constexpr std::size_t kDenseSplitSavings = 4096;

std::vector<std::vector<std::size_t>> whole_chunk(const std::size_t rows) {
    std::vector<std::vector<std::size_t>> chunks(1);
    chunks.front().resize(rows);
    std::iota(chunks.front().begin(), chunks.front().end(), std::size_t{0});
    return chunks;
}

// Ascending width, stable.
std::vector<std::size_t> width_order(const std::span<const std::size_t> widths) {
    std::vector<std::size_t> order(widths.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(
        order.begin(), order.end(),
        [&](const std::size_t left, const std::size_t right) {
            return widths[left] < widths[right];
        });
    return order;
}

std::atomic<std::uint64_t> work_requests{}, work_calls{}, work_rows{}, work_candidates{},
    work_padded{};
}

namespace internal {

std::vector<std::vector<std::size_t>> plan_evaluation_chunks(
    const std::span<const std::size_t> widths,
    const EvaluationChunkPolicy& policy) {
    if (policy.padded_cell_limit == 0) {
        throw std::invalid_argument("padded candidate cell limit must be positive");
    }
    const std::vector<std::size_t> order = width_order(widths);
    // cost[end]: least cost of chunking sorted rows [0, end); chunks pad to their widest row.
    const std::size_t count = order.size();
    std::vector<std::size_t> cost(count + 1, 0);
    std::vector<std::size_t> start(count + 1, 0);
    for (std::size_t end = 1; end <= count; ++end) {
        const std::size_t width = widths[order[end - 1]];
        cost[end] = std::numeric_limits<std::size_t>::max();
        for (std::size_t begin = end; begin-- > 0;) {
            const std::size_t cells = (end - begin) * width;
            if (begin + 1 < end && cells > policy.padded_cell_limit) break;
            const std::size_t candidate = cost[begin] + policy.call_cost_cells + cells;
            if (candidate < cost[end]) {
                cost[end] = candidate;
                start[end] = begin;
            }
        }
    }
    std::vector<std::vector<std::size_t>> chunks;
    for (std::size_t end = count; end > 0; end = start[end]) {
        chunks.emplace_back(order.begin() + start[end], order.begin() + end);
    }
    std::reverse(chunks.begin(), chunks.end());
    return chunks;
}

// Dense graphs pay on every padded cell. At most one extra Run per row-capped chunk; cutting
// after sorted row i saves (i + 1) * (widest - width[i]) cells.
std::vector<std::vector<std::size_t>> plan_gpu_chunks(
    const std::span<const std::size_t> widths, const bool dense_cuda) {
    if (widths.empty()) return {};
    const std::size_t count = (widths.size() - 1) / kGpuChunkRows + 1;
    if (count == 1) {
        if (!dense_cuda) return whole_chunk(widths.size());
        const auto widest = *std::max_element(widths.begin(), widths.end());
        const auto padding = widths.size() * widest
            - std::accumulate(widths.begin(), widths.end(), std::size_t{0});
        if (padding < kDenseSplitSavings) return whole_chunk(widths.size());
    }
    const std::vector<std::size_t> order = width_order(widths);
    std::vector<std::vector<std::size_t>> chunks;
    chunks.reserve(count);
    for (std::size_t chunk = 0; chunk < count; ++chunk) {
        auto first = order.begin() + static_cast<std::ptrdiff_t>(chunk * order.size() / count);
        const auto end = order.begin() + static_cast<std::ptrdiff_t>((chunk + 1) * order.size() / count);
        if (dense_cuda) {
            auto cut = first;
            std::size_t best = kDenseSplitSavings - 1;
            const auto widest = widths[*(end - 1)];
            for (auto it = first; it + 1 != end; ++it) {
                const auto saved = static_cast<std::size_t>(it + 1 - first) * (widest - widths[*it]);
                if (saved > best) {
                    best = saved;
                    cut = it + 1;
                }
            }
            if (cut != first) {
                chunks.emplace_back(first, cut);
                first = cut;
            }
        }
        chunks.emplace_back(first, end);
    }
    return chunks;
}

}

EvaluatorWork evaluator_work() {
    return {work_requests.load(), work_calls.load(), work_rows.load(), work_candidates.load(),
            work_padded.load()};
}

namespace {

// Writes row `i`'s `law` evaluation to `result[targets[i]]`.
void evaluate_chunk(
    const EatOnnxEvaluator& evaluator,
    const PolicyLaw law,
    const std::span<const EatFeatureRow* const> rows,
    const std::span<const SearchEvaluationInput> inputs,
    const std::span<const std::size_t> targets,
    const RowLoop& loop,
    std::vector<SearchEvaluation>& result) {
    std::size_t candidates = 0;
    for (const EatFeatureRow* row : rows) candidates += row->candidate_action_tokens.size();
    const EvaluationBatch outputs = evaluator.evaluate(rows, loop);
    work_calls.fetch_add(outputs.inference_calls, std::memory_order_relaxed);
    work_rows.fetch_add(rows.size(), std::memory_order_relaxed);
    work_padded.fetch_add(rows.size() * outputs.candidate_width, std::memory_order_relaxed);
    work_candidates.fetch_add(candidates, std::memory_order_relaxed);
    if (outputs.batch_size != rows.size()
        || outputs.wdl_logits.size() != rows.size()
        || outputs.policy_logits.size() != rows.size() * outputs.candidate_width) {
        throw std::runtime_error("ONNX evaluator returned an invalid batch shape");
    }
    const std::span<const float> policy(outputs.policy_logits);
    for (std::size_t index = 0; index < rows.size(); ++index) {
        decode_eat_evaluation(
            inputs[targets[index]],
            policy.subspan(index * outputs.candidate_width, outputs.candidate_width),
            outputs.wdl_logits[index], law, result[targets[index]]);
    }
}

}

class EatOnnxSearchEvaluator::Impl {
public:
    Impl(
        const std::string& graph_path,
        const std::string& runtime_library_path,
        std::string artifact_identity,
        const PolicyLaw law,
        Catalog catalog,
        const std::size_t cuda_feature_threads,
        const std::size_t cpu_inference_threads)
        : evaluator_(
              graph_path, runtime_library_path, eat_pool_card_tokens(catalog),
              cpu_inference_threads),
          identity_(std::move(artifact_identity)),
          law_(law),
          catalog_(std::move(catalog)),
          chunk_policy_(
              evaluator_.uses_cuda()
                  ? std::nullopt
                  : std::optional<internal::EvaluationChunkPolicy>(kCpuPackedChunkPolicy)),
          features_(
              evaluator_.uses_cuda() && cuda_feature_threads > 1
                  ? cuda_feature_threads - 1
                  : 0) {
        if (identity_.empty()) {
            throw std::invalid_argument("EAT ONNX artifact identity is empty");
        }
    }

    std::vector<SearchEvaluation> evaluate(
        const std::span<const SearchEvaluationInput> inputs) {
        if (inputs.empty()) {
            throw std::invalid_argument("EAT evaluator batch is empty");
        }
        const RowLoop loop = [this](
                                 const std::size_t count,
                                 const std::function<void(std::size_t)>& body) {
            features_.for_each(count, body);
        };
        // Per-thread (CPU evaluators serve concurrent callers); rows are reused in place and
        // hold one chunk. Pool helpers use the caller's buffer via `features`.
        thread_local std::vector<EatFeatureRow> buffer;
        thread_local std::vector<const EatFeatureRow*> rows;
        std::vector<EatFeatureRow>& features = buffer;
        std::vector<SearchEvaluation> result(inputs.size());
        work_requests.fetch_add(1, std::memory_order_relaxed);
        for (const std::vector<std::size_t>& chunk : plan(inputs)) {
            if (features.size() < chunk.size()) features.resize(chunk.size());
            features_.for_each(chunk.size(), [&](const std::size_t index) {
                const SearchEvaluationInput& input = inputs[chunk[index]];
                // Search inputs are valid by construction; skip revalidation.
                extract_produced_eat_features(
                    input.view, input.choices, catalog_, features[index]);
            });
            rows.clear();
            for (std::size_t index = 0; index < chunk.size(); ++index) {
                rows.push_back(&features[index]);
            }
            evaluate_chunk(evaluator_, law_, rows, inputs, chunk, loop, result);
        }
        return result;
    }

    std::string identity() const { return identity_; }
    bool uses_cuda() const { return evaluator_.uses_cuda(); }

private:
    EatOnnxEvaluator evaluator_;
    std::string identity_;
    PolicyLaw law_;
    Catalog catalog_;
    std::optional<internal::EvaluationChunkPolicy> chunk_policy_;
    TaskPool features_;

    // Plan first so the buffer holds one chunk.
    std::vector<std::vector<std::size_t>> plan(
        const std::span<const SearchEvaluationInput> inputs) const {
        if (inputs.size() == 1) return whole_chunk(1);
        const bool dense_cuda = evaluator_.uses_dense_cuda();
        if (!chunk_policy_ && !dense_cuda && inputs.size() <= kGpuChunkRows) {
            return whole_chunk(inputs.size());
        }
        std::vector<std::size_t> widths;
        widths.reserve(inputs.size());
        for (const SearchEvaluationInput& input : inputs) widths.push_back(input.choices.size());
        if (chunk_policy_) return internal::plan_evaluation_chunks(widths, *chunk_policy_);
        return internal::plan_gpu_chunks(widths, dense_cuda);
    }
};

EatOnnxSearchEvaluator::EatOnnxSearchEvaluator(
    const std::string& graph_path,
    const std::string& runtime_library_path,
    std::string artifact_identity,
    const PolicyLaw law,
    Catalog catalog,
    const std::size_t cuda_feature_threads,
    const std::size_t cpu_inference_threads)
    : impl_(std::make_unique<Impl>(
          graph_path,
          runtime_library_path,
          std::move(artifact_identity),
          law,
          std::move(catalog),
          cuda_feature_threads,
          cpu_inference_threads)) {}

EatOnnxSearchEvaluator::~EatOnnxSearchEvaluator() = default;

std::vector<SearchEvaluation> EatOnnxSearchEvaluator::evaluate(
    const std::span<const SearchEvaluationInput> inputs) {
    return impl_->evaluate(inputs);
}

std::string EatOnnxSearchEvaluator::identity() const {
    return impl_->identity();
}

bool EatOnnxSearchEvaluator::uses_cuda() const {
    return impl_->uses_cuda();
}

}  // namespace cppsml
