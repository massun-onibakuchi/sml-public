#pragma once

#include "cppsml/nnue/network.hpp"
#include "cppsml/nnue/policy.hpp"
#include "cppsml/common/evaluator.hpp"

#include <string>
#include <vector>

namespace cppsml {

// docs/specs/nnue.md#actor. Utility `(N * share - 1) / (N - 1)`; logits are a leaf policy law.
// Each network runs only when needed. Stateless; thread-safe.
class NnueActorEvaluator final : public SearchEvaluator {
public:
    // Networks must share row layout and catalog.
    NnueActorEvaluator(NnueNetwork value, NnuePolicyNetwork policy, std::string identity);

    std::vector<SearchEvaluation> evaluate(std::span<const SearchEvaluationInput> inputs) override;
    bool state_only_value() const noexcept override { return true; }
    std::string identity() const override { return identity_; }

    const NnueNetwork& value() const noexcept { return value_; }
    const NnuePolicyNetwork& policy() const noexcept { return policy_; }

private:
    NnueNetwork value_;
    NnuePolicyNetwork policy_;
    std::string identity_;
};

}  // namespace cppsml
