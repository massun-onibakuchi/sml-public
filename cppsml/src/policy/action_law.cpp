#include "cppsml/policy/action_law.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cppsml {
namespace {

// Per-thread counts of one decision's tree, reused across decisions.
struct TreeCounts {
    std::array<std::size_t, kActionFamilyCount> family_intents{};
    std::vector<std::size_t> intent_leaves;

    static TreeCounts& local() {
        thread_local TreeCounts counts;
        return counts;
    }
};

}  // namespace

ValidationResult validate_stage_reference(const StageReference& reference) {
    if (reference.null_share
        && !(std::isfinite(*reference.null_share) && *reference.null_share > 0.0
             && *reference.null_share < 1.0)) {
        return ValidationResult{false, "the reference's null share must lie in (0, 1)"};
    }
    return ValidationResult{true, {}};
}

void stage_reference(
    const std::span<const ActionNode> nodes,
    const StageReference& reference,
    const std::span<StageLogMass> out) {
    if (out.size() != nodes.size()) throw std::logic_error("stage reference is not aligned");
    if (const ValidationResult valid = validate_stage_reference(reference); !valid) {
        throw std::invalid_argument(valid.message);
    }
    TreeCounts& counts = TreeCounts::local();
    counts.family_intents.fill(0);
    counts.intent_leaves.assign(nodes.size(), 0);
    bool has_null = false;
    for (const ActionNode& node : nodes) {
        if (node.intent >= nodes.size()) throw std::logic_error("intent index exceeds the tree");
        if (counts.intent_leaves[node.intent]++ == 0) {
            ++counts.family_intents[static_cast<std::size_t>(node.family)];
        }
        has_null = has_null || node.null;
    }
    const auto families = static_cast<double>(std::count_if(
        counts.family_intents.begin(), counts.family_intents.end(),
        [](const std::size_t count) { return count != 0; }));
    const std::size_t takes = counts.family_intents[static_cast<std::size_t>(ActionFamily::Take)];
    const bool shared = reference.null_share && has_null && takes > 1;
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        const ActionNode& node = nodes[index];
        const auto members =
            static_cast<double>(counts.family_intents[static_cast<std::size_t>(node.family)]);
        double intent = -std::log(members);
        if (shared && node.family == ActionFamily::Take) {
            intent = node.null ? std::log(*reference.null_share)
                               : std::log1p(-*reference.null_share) - std::log(members - 1.0);
        }
        out[index] = StageLogMass{
            -std::log(families),
            intent,
            -std::log(static_cast<double>(counts.intent_leaves[node.intent])),
        };
    }
}

std::vector<double> exploration_law(
    const std::span<const ActionNode> nodes,
    const StageReference& reference) {
    thread_local std::vector<StageLogMass> masses;
    masses.resize(nodes.size());
    stage_reference(nodes, reference, masses);
    std::vector<double> law(nodes.size());
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        const StageLogMass& mass = masses[index];
        law[index] = std::exp(mass.family + mass.intent + mass.parameter);
    }
    return law;
}

std::string_view policy_law_name(const PolicyLaw law) {
    switch (law) {
        case PolicyLaw::Leaf: return "leaf";
        case PolicyLaw::Staged: return "staged";
    }
    return {};
}

PolicyLaw policy_law_named(const std::string_view name) {
    for (const PolicyLaw law : {PolicyLaw::Leaf, PolicyLaw::Staged}) {
        if (name == policy_law_name(law)) return law;
    }
    throw std::invalid_argument("unknown policy law: " + std::string(name));
}

void write_law_logits(
    const PolicyLaw law,
    const std::span<const ActionNode> nodes,
    const std::span<float> scores) {
    if (scores.size() != nodes.size()) throw std::logic_error("policy scores are not aligned");
    if (law == PolicyLaw::Leaf) return;
    constexpr double kAbsent = -std::numeric_limits<double>::infinity();
    // Per intent and per family: the best member and the log-sum-exp above it.
    thread_local std::vector<double> intent_best;
    thread_local std::vector<double> intent_credit;
    std::array<double, kActionFamilyCount> family_best;
    std::array<double, kActionFamilyCount> family_credit{};
    family_best.fill(kAbsent);
    intent_best.assign(nodes.size(), kAbsent);
    intent_credit.assign(nodes.size(), 0.0);
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        if (!std::isfinite(scores[index])) {
            throw std::invalid_argument("a staged policy law needs finite scores");
        }
        const std::size_t intent = nodes[index].intent;
        if (intent >= nodes.size()) throw std::logic_error("intent index exceeds the tree");
        intent_best[intent] = std::max(intent_best[intent], static_cast<double>(scores[index]));
    }
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        const std::size_t intent = nodes[index].intent;
        intent_credit[intent] += std::exp(static_cast<double>(scores[index]) - intent_best[intent]);
    }
    // An intent's members share its family, so each present intent is read once, at its
    // first member.
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        const std::size_t intent = nodes[index].intent;
        const auto family = static_cast<std::size_t>(nodes[index].family);
        family_best[family] = std::max(family_best[family], intent_best[intent]);
    }
    thread_local std::vector<bool> counted;
    counted.assign(nodes.size(), false);
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        const std::size_t intent = nodes[index].intent;
        if (counted[intent]) continue;
        counted[intent] = true;
        const auto family = static_cast<std::size_t>(nodes[index].family);
        family_credit[family] += std::exp(intent_best[intent] - family_best[family]);
    }
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        const std::size_t intent = nodes[index].intent;
        const auto family = static_cast<std::size_t>(nodes[index].family);
        scores[index] = static_cast<float>(
            static_cast<double>(scores[index]) - std::log(intent_credit[intent])
            - std::log(family_credit[family]));
    }
}

}  // namespace cppsml
