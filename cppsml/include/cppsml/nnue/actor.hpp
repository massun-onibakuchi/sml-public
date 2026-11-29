#pragma once

#include "cppsml/nnue/network.hpp"
#include "cppsml/nnue/policy.hpp"
#include "cppsml/common/evaluator.hpp"

#include <string>
#include <vector>

namespace cppsml {

// The NNUE-form actor as a search evaluator (docs/specs/nnue.md#actor): one row extraction
// per decision serves the value network, whose win shares become each seat's utility
// under the engine's outcome law, `(N * share - 1) / (N - 1)`, and the policy network,
// whose logits are a leaf policy law over the supplied choices. Each network runs only
// when its input's need reads it, so a utility-only input defers its logits. Integer
// arithmetic, stateless, safe from any number of threads.
class NnueActorEvaluator final : public SearchEvaluator {
public:
    // Throws unless both networks index one row layout and one catalog.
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
