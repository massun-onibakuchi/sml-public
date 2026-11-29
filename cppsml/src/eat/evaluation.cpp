#include "cppsml/eat/evaluation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cppsml {
float wdl_scalar(const std::array<float, 3>& logits) {
    if (std::any_of(logits.begin(), logits.end(), [](const float value) {
            return !std::isfinite(value);
        })) {
        throw std::invalid_argument("WDL logits must be finite");
    }
    const float maximum = *std::max_element(logits.begin(), logits.end());
    std::array<double, 3> weights{};
    double total = 0.0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        weights[index] = std::exp(static_cast<double>(logits[index] - maximum));
        total += weights[index];
    }
    return static_cast<float>((weights[2] - weights[0]) / total);
}

void EatExternalBatch::pack(const std::span<const SearchEvaluationInput> leaves, const Catalog& catalog) {
    if (rows_.size() < leaves.size()) rows_.resize(leaves.size());
    row_pointers_.resize(leaves.size());
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        extract_produced_eat_features(leaves[i].view, leaves[i].choices, catalog, rows_[i]);
        row_pointers_[i] = &rows_[i];
    }
    pack_eat_batch(row_pointers_, {}, *this, [](std::size_t) {});
}

std::span<SearchEvaluation> EatExternalBatch::decode(
    const std::span<const SearchEvaluationInput> leaves, const PolicyLaw law,
    const std::span<const float> policy, const std::span<const float> wdl) {
    if (leaves.size() != batch_size || policy.size() != batch_size * candidate_width
        || wdl.size() != batch_size * 3) {
        throw std::invalid_argument("EAT outputs do not match the pending batch");
    }
    evaluations_.resize(batch_size);
    for (std::size_t i = 0; i < batch_size; ++i) {
        decode_eat_evaluation(leaves[i], policy.subspan(i * candidate_width, candidate_width),
                              {wdl[3 * i], wdl[3 * i + 1], wdl[3 * i + 2]}, law, evaluations_[i]);
    }
    return evaluations_;
}

}  // namespace cppsml
