#include "raw_policy_internal.hpp"

#include "cppsml/common/categorical.hpp"
#include "cppsml/common/softmax.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/search/search.hpp"

#include "splendor/seed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace cppsml {

std::size_t select_stage_greedy(
    const std::span<const float> logits,
    const std::span<const ActionNode> nodes) {
    if (logits.empty() || logits.size() != nodes.size()) {
        throw std::logic_error("the action tree is not aligned to the policy logits");
    }
    // Unnormalized weights pick the same argmax.
    const float best = *std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(best)) throw std::logic_error("stage-greedy decoding needs a finite logit");
    constexpr std::size_t kAbsent = std::numeric_limits<std::size_t>::max();
    std::array<double, kActionFamilyCount> family_mass{};
    std::array<std::size_t, kActionFamilyCount> family_first;
    family_first.fill(kAbsent);
    thread_local std::vector<double> intent_mass;
    intent_mass.assign(logits.size(), 0.0);
    for (std::size_t index = 0; index < logits.size(); ++index) {
        const double weight = std::exp(static_cast<double>(logits[index] - best));
        const auto family = static_cast<std::size_t>(nodes[index].family);
        family_mass[family] += weight;
        intent_mass[nodes[index].intent] += weight;
        if (family_first[family] == kAbsent) family_first[family] = index;
    }
    std::size_t heaviest_family = kAbsent;
    for (std::size_t family = 0; family < kActionFamilyCount; ++family) {
        if (family_first[family] == kAbsent) continue;
        if (heaviest_family == kAbsent || family_mass[family] > family_mass[heaviest_family]
            || (family_mass[family] == family_mass[heaviest_family]
                && family_first[family] < family_first[heaviest_family])) {
            heaviest_family = family;
        }
    }
    // Strict comparison keeps the earlier of equal intents.
    std::size_t heaviest_intent = kAbsent;
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        if (static_cast<std::size_t>(nodes[index].family) != heaviest_family) continue;
        const std::size_t intent = nodes[index].intent;
        if (heaviest_intent == kAbsent || intent_mass[intent] > intent_mass[heaviest_intent]) {
            heaviest_intent = intent;
        }
    }
    std::size_t selected = kAbsent;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        if (nodes[index].intent == heaviest_intent
            && (selected == kAbsent || logits[index] > logits[selected])) {
            selected = index;
        }
    }
    return selected;
}

namespace {

std::size_t decode_greedy(
    const RawSelection selection, const std::span<const float> scored,
    const std::span<const ActionNode> nodes) {
    if (selection == RawSelection::StageGreedy) return select_stage_greedy(scored, nodes);
    return static_cast<std::size_t>(
        std::distance(scored.begin(), std::max_element(scored.begin(), scored.end())));
}

}  // namespace

std::pair<std::size_t, double> select_raw_choice(
    const ModelRawArenaPlayer& raw,
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const SearchEvaluation& output,
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    const std::span<const ActionNode> nodes,
    const std::uint64_t decision_seed) {
    if (output.policy_logits.size() != choices.size()) {
        throw std::logic_error("arena raw policy is not aligned to choices");
    }
    const auto& logits = output.policy_logits;
    if (raw.selection != RawSelection::Sampled) {
        if (raw.proof) {
            const std::size_t chosen = select_proven_choice(
                *raw.proof, catalog, max_game_plies, view, choices, logits,
                [&](const std::span<const float> scored) {
                    return decode_greedy(raw.selection, scored, nodes);
                });
            return {chosen, 0.0};
        }
        return {decode_greedy(raw.selection, logits, nodes), 0.0};
    }
    std::vector<double> weights;
    softmax(std::span<const float>(logits), weights);
    if (raw.exploration_floor > 0.0) {
        const std::vector<double> law = exploration_law(nodes, raw.exploration_reference);
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = (1.0 - raw.exploration_floor) * weights[i]
                + raw.exploration_floor * law[i];
        }
    }
    const std::size_t selected =
        sample_categorical(weights, derive64(decision_seed, "raw-policy"));
    return {selected, std::log(weights[selected])};
}

}  // namespace cppsml
