#pragma once

#include "splendor/action_tree.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/eat/features.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/evaluator.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// The `sml-eat-onnx-interface-v4` batch of EAT feature rows and its outputs, independent of
// the runtime that evaluates it (native ONNX Runtime or a browser's).
namespace cppsml {

struct EvaluationBatch {
    std::size_t batch_size{};
    std::size_t candidate_width{};
    std::size_t inference_calls{};
    std::vector<float> policy_logits;
    std::vector<std::array<float, 3>> wdl_logits;
};

// Reusable buffers for a runtime that evaluates an EAT graph outside C++. Pack the
// pending decisions, then decode that same batch's padded scores and WDL logits.
struct EatExternalBatch {
    void pack(std::span<const SearchEvaluationInput> leaves, const Catalog& catalog);
    std::span<SearchEvaluation> decode(
        std::span<const SearchEvaluationInput> leaves, PolicyLaw law,
        std::span<const float> policy, std::span<const float> wdl);

    std::size_t batch_size{};
    std::size_t candidate_width{};
    std::vector<float> entity_tokens;
    std::vector<std::uint8_t> entity_masks;
    std::vector<float> candidate_action_tokens;
    std::vector<std::int64_t> entity_reference_indices;
    std::vector<std::uint8_t> action_masks;
    std::vector<float> decision_context;
    std::vector<std::uint8_t> eligible_nobles;
    std::vector<std::uint8_t> unknown_cards;

private:
    std::vector<EatFeatureRow> rows_;
    std::vector<const EatFeatureRow*> row_pointers_;
    std::vector<SearchEvaluation> evaluations_;
};

// Executes independent row work; an empty loop means sequential execution.
using RowLoop = std::function<void(std::size_t, const std::function<void(std::size_t)>&)>;

float wdl_scalar(const std::array<float, 3>& logits);

namespace internal {

// The product of `factors`, rejecting a `size_t` overflow of tensor `field`.
inline std::size_t checked_product(
    const std::initializer_list<std::size_t> factors,
    const char* field) {
    std::size_t value = 1;
    for (const std::size_t factor : factors) {
        if (factor != 0 && value > std::numeric_limits<std::size_t>::max() / factor) {
            throw std::invalid_argument(std::string(field) + " size overflows size_t");
        }
        value *= factor;
    }
    return value;
}

}  // namespace internal

// Packs `rows` into `batch`'s `sml-eat-onnx-interface-v4` tensors,
// row-major, padded to the widest row and reusing its buffers. A padded candidate has zero
// tokens, null references, no eligible noble and a false action mask. `loop` writes each
// row's slices, padding included, then calls `written(row)`, so rows may run concurrently.
//
// `Batch` holds `batch_size`, `candidate_width` and one resizable contiguous buffer per
// input tensor, named as the graph inputs.
template <typename Batch, typename Written>
void pack_eat_batch(
    const std::span<const EatFeatureRow* const> rows,
    const RowLoop& loop,
    Batch& batch,
    const Written& written) {
    using internal::checked_product;
    if (rows.empty()) {
        throw std::invalid_argument("EAT ONNX evaluation batch is empty");
    }
    std::size_t width = 0;
    for (const EatFeatureRow* row : rows) {
        if (row->candidate_action_tokens.empty()
            || row->candidate_action_tokens.size() != row->entity_reference_indices.size()
            || row->candidate_action_tokens.size() != row->eligible_nobles.size()) {
            throw std::invalid_argument("EAT feature row candidate alignment is invalid");
        }
        width = std::max(width, row->candidate_action_tokens.size());
    }
    const std::size_t count = rows.size();
    batch.batch_size = count;
    batch.candidate_width = width;
    batch.entity_tokens.resize(
        checked_product({count, kEatEntityCount, kEatEntityWidth}, "entity_tokens"));
    batch.entity_masks.resize(checked_product({count, kEatEntityCount}, "entity_masks"));
    batch.candidate_action_tokens.resize(
        checked_product({count, width, kEatCandidateWidth}, "candidate_action_tokens"));
    batch.entity_reference_indices.resize(
        checked_product({count, width, kEatReferenceWidth}, "entity_reference_indices"));
    batch.action_masks.resize(checked_product({count, width}, "action_masks"));
    batch.decision_context.resize(
        checked_product({count, kEatDecisionContextWidth}, "decision_context"));
    batch.eligible_nobles.resize(
        checked_product({count, width, kVisibleNobleCount}, "eligible_nobles"));
    batch.unknown_cards.resize(checked_product({count, kCardCount}, "unknown_cards"));
    const auto write = [&](const std::size_t index) {
        const EatFeatureRow& row = *rows[index];
        float* tokens = batch.entity_tokens.data() + index * kEatEntityCount * kEatEntityWidth;
        for (std::size_t entity = 0; entity < kEatEntityCount; ++entity) {
            std::copy(row.entity_tokens[entity].begin(), row.entity_tokens[entity].end(),
                      tokens + entity * kEatEntityWidth);
            batch.entity_masks[index * kEatEntityCount + entity] =
                row.entity_masks[entity] ? 1 : 0;
        }
        std::transform(row.unknown_cards.begin(), row.unknown_cards.end(),
                       batch.unknown_cards.begin() + index * kCardCount,
                       [](const bool present) { return std::uint8_t{present}; });
        std::copy(row.decision_context.begin(), row.decision_context.end(),
                  batch.decision_context.begin() + index * kEatDecisionContextWidth);
        const std::size_t candidates = row.candidate_action_tokens.size();
        for (std::size_t action = 0; action < width; ++action) {
            const std::size_t flat = index * width + action;
            float* action_tokens = batch.candidate_action_tokens.data() + flat * kEatCandidateWidth;
            std::int64_t* references =
                batch.entity_reference_indices.data() + flat * kEatReferenceWidth;
            std::uint8_t* eligible = batch.eligible_nobles.data() + flat * kVisibleNobleCount;
            if (action >= candidates) {
                std::fill_n(action_tokens, kEatCandidateWidth, 0.0F);
                std::fill_n(references, kEatReferenceWidth, kEatNullReference);
                std::fill_n(eligible, kVisibleNobleCount, std::uint8_t{0});
                batch.action_masks[flat] = 0;
                continue;
            }
            std::copy(row.candidate_action_tokens[action].begin(),
                      row.candidate_action_tokens[action].end(), action_tokens);
            std::copy(row.entity_reference_indices[action].begin(),
                      row.entity_reference_indices[action].end(), references);
            for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
                eligible[slot] = row.eligible_nobles[action][slot] ? 1 : 0;
            }
            batch.action_masks[flat] = 1;
        }
        written(index);
    };
    if (loop) {
        loop(count, write);
    } else {
        for (std::size_t index = 0; index < count; ++index) write(index);
    }
}

// The search evaluation of `input` from its row of an `sml-eat-onnx-interface-v4` batch's
// outputs: the leading `input.choices.size()` scores of its padded policy row as the
// actor's `law` logits (`write_law_logits` over the choices' action tree), and its
// actor-relative loss/draw/win logits as a scalar placed at the acting seat and negated
// for the other seat (two-player zero-sum). Search validates what it installs.
inline void decode_eat_evaluation(
    const SearchEvaluationInput& input,
    const std::span<const float> policy_row,
    const std::array<float, 3>& wdl_logits,
    const PolicyLaw law,
    SearchEvaluation& evaluation) {
    static_assert(kPlayerCount == 2, "scalar WDL heads require a two-seat EAT layout");
    const std::span<const float> logits = policy_row.first(input.choices.size());
    evaluation.policy_logits.assign(logits.begin(), logits.end());
    if (law != PolicyLaw::Leaf) {
        thread_local std::vector<ActionNode> nodes;
        action_tree(input.choices, nodes);
        write_law_logits(law, nodes, evaluation.policy_logits);
    }
    evaluation.utility = zero_sum_utility(input.view.actor(), wdl_scalar(wdl_logits));
}

}  // namespace cppsml
