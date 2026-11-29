#pragma once

#include "splendor/action_tree.hpp"
#include "splendor/state.hpp"
#include "cppsml/common/game.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

// Laws over a decision's action tree (`splendor/action_tree.hpp`) that the AI layer uses:
// the declared stage reference behind exploration and the stage-wise regularizer, and the
// policy law that turns a model's leaf scores into the decision's joint law.
namespace cppsml {

// The declared reference measure over a decision's tree: uniform over the families
// present, uniform over a family's intents and uniform over an intent's parameters, except
// that the null move, when `null_share` is set, holds that share of the take family and the
// take family's other intents share the rest equally. The null of a take family with no
// other intent holds all of it.
struct StageReference {
    std::optional<double> null_share;
    bool operator==(const StageReference&) const = default;
};

// `null_share`, when set, lies in (0, 1).
ValidationResult validate_stage_reference(const StageReference& reference);

// One leaf's natural-log reference masses, stage by stage: of its family, of its intent
// within the family and of the leaf within its intent. Their sum is the log of the leaf's
// mass under the reference's product measure.
struct StageLogMass {
    double family{};
    double intent{};
    double parameter{};
};

// `stage_reference` of one decision's tree, aligned with `nodes`; `out` has its size.
void stage_reference(
    std::span<const ActionNode> nodes,
    const StageReference& reference,
    std::span<StageLogMass> out);

// The exploration law q of one decision: the reference's product measure over its leaves,
// aligned with `nodes`. Depends only on legal choices, never on card identities or
// strategic state.
std::vector<double> exploration_law(
    std::span<const ActionNode> nodes,
    const StageReference& reference);

// How a decision's leaf scores become its policy (docs/specs/model-training.md#policy-law).
// `Leaf`: the softmax of the scores. `Staged`: the tree's nested softmax with each group
// scored by its best member, `P_F = softmax_f max_{k∈f} s`, `P(g | f)` the softmax of the
// family's intents by their best scores, `r(p | g) = softmax_p s`. A group's mass is
// unchanged by splitting a member into copies or adding a member no better than its best,
// and the heaviest family, its heaviest intent and that intent's best leaf hold the
// first maximum score.
enum class PolicyLaw : std::uint8_t { Leaf, Staged };

// `leaf` or `staged`; `policy_law_named` throws `std::invalid_argument` on any other name.
std::string_view policy_law_name(PolicyLaw law);
PolicyLaw policy_law_named(std::string_view name);

// Rewrites one decision's leaf scores, aligned with `nodes`, into logits whose softmax is
// `law`: unchanged for `Leaf`; for `Staged`, each score less its leaf's label credit, the
// log-sum-exp less the maximum of its intent's scores plus that of its family's intents'
// best scores. A staged rewrite needs finite scores.
void write_law_logits(PolicyLaw law, std::span<const ActionNode> nodes, std::span<float> scores);

}  // namespace cppsml
