#pragma once

#include "splendor/action_tree.hpp"
#include "splendor/state.hpp"
#include "cppsml/common/game.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace cppsml {

// Reference measure: uniform over present families, a family's intents, an intent's parameters;
// except the null move holds `null_share` of the take family (all of it if alone).
struct StageReference {
    std::optional<double> null_share;
    bool operator==(const StageReference&) const = default;
};

ValidationResult validate_stage_reference(const StageReference& reference);

// Per-leaf natural-log reference masses by stage; sum = log product-measure mass.
struct StageLogMass {
    double family{};
    double intent{};
    double parameter{};
};

// Pre-validated `reference`.
void write_stage_reference_masses(
    std::span<const ActionNode> nodes,
    const StageReference& reference,
    std::span<StageLogMass> out);

// Exploration law q: the reference product measure; depends only on legal choices.
std::vector<double> exploration_law(
    std::span<const ActionNode> nodes,
    const StageReference& reference);

// docs/specs/model-training.md#policy-law. `Leaf`: softmax of scores. `Staged`: nested softmax,
// each group scored by its best member; invariant to member copies, and the argmax path holds
// the first maximum score.
enum class PolicyLaw : std::uint8_t { Leaf, Staged };

// `policy_law_named` throws `std::invalid_argument` on unknown names.
PolicyLaw policy_law_named(std::string_view name);

// Rewrites scores into logits whose softmax is `law` (identity for `Leaf`). Staged needs finite
// scores.
void write_law_logits(PolicyLaw law, std::span<const ActionNode> nodes, std::span<float> scores);

}  // namespace cppsml
