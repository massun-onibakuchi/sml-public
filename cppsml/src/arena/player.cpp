#include "player_internal.hpp"

#include "cppsml/common/categorical.hpp"
#include "cppsml/dfpn/proof.hpp"
#include "cppsml/policy/action_law.hpp"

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
    // Unnormalized softmax weights: the heaviest family and intent are the same either way.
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
    // Choice order visits each intent first at its first appearance, so a strict
    // comparison keeps the earlier of equally heavy intents.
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

PlayerRuntime::PlayerRuntime(
    ArenaPlayerConfig config,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::string runtime_library_path,
    const std::size_t cuda_worker_threads,
    const std::span<const PlayerRuntime> opened)
    : config_(std::move(config)),
      max_game_plies_(max_game_plies),
      catalog_(catalog),
      runtime_library_path_(std::move(runtime_library_path)),
      cuda_worker_threads_(cuda_worker_threads) {
    if (const ValidationResult result = validate_arena_player(config_); !result) {
        throw std::invalid_argument("invalid arena " + result.message);
    }
    if (const ActorSource* actor = model()) {
        // A different search or decoder does not change an NNUE network. Share
        // its immutable weights, but not a search tree or a scheduler batch.
        if (!actor_uses_onnx_runtime(*actor)) {
            for (const auto& prior : opened) {
                if (const auto* source = prior.model(); source && *source == *actor) {
                    evaluator_ = prior.evaluator_;
                    return;
                }
            }
        }
        OpenedActor loaded = open_actor(
            *actor, catalog_, ActorRuntime{runtime_library_path_, cuda_worker_threads_});
        evaluator_ = std::move(loaded.evaluator);
        exclusive_ = loaded.exclusive;
    }
}

const ActorSource* PlayerRuntime::model() const {
    if (const auto* search = std::get_if<ModelSearchArenaPlayer>(&config_)) return &search->actor;
    if (const auto* raw = std::get_if<ModelRawArenaPlayer>(&config_)) return &raw->actor;
    return nullptr;
}

PlayerRuntime PlayerRuntime::with_own_sessions() const {
    return PlayerRuntime{
        config_, max_game_plies_, catalog_, runtime_library_path_, cuda_worker_threads_};
}

std::unique_ptr<SearchWorker> PlayerRuntime::make_worker(
    const std::uint32_t leaf_batch, const bool clocked) const {
    if (const auto* searched = std::get_if<ModelSearchArenaPlayer>(&config_)) {
        return std::make_unique<SearchWorker>(
            searched->search, max_game_plies_, catalog_,
            clocked ? SearchUse::FullResult : SearchUse::SelectedAction,
            SearchWorkerOptions{.leaf_batch = leaf_batch, .state_only_value = evaluator_->state_only_value()});
    }
    return nullptr;
}

std::size_t PlayerRuntime::select_rule(
    const PlayerView& view,
    const std::span<const TurnChoice> choices,
    const std::uint64_t decision_seed) const {
    return select_rule_choice(
        std::get<RulePolicy>(config_), view, max_game_plies_, catalog_, choices, decision_seed);
}

std::vector<SearchEvaluation> PlayerRuntime::evaluate_raw(
    const std::span<const SearchEvaluationInput> inputs) const {
    if (!std::holds_alternative<ModelRawArenaPlayer>(config_)) {
        throw std::logic_error("arena raw evaluation requires a raw-policy player");
    }
    std::vector<SearchEvaluation> outputs = evaluator_->evaluate(inputs);
    if (outputs.size() != inputs.size()) {
        throw std::logic_error("arena raw policy returned an invalid batch size");
    }
    return outputs;
}

// The greedy decoders over `scored`, whose excluded choices carry -inf.
std::size_t PlayerRuntime::decode_greedy(
    const std::vector<float>& scored, const std::span<const ActionNode> nodes) const {
    const auto& raw = std::get<ModelRawArenaPlayer>(config_);
    if (raw.selection == RawSelection::StageGreedy) return select_stage_greedy(scored, nodes);
    return static_cast<std::size_t>(
        std::distance(scored.begin(), std::max_element(scored.begin(), scored.end())));
}

// A greedy decoder's choice under the sure-win proofs: the certified choice of the seat's
// own proven win; otherwise the decoder's choice over the choices not proven losing, each
// candidate verified within the root budget shared across reselections.
std::size_t PlayerRuntime::select_proven(
    const std::vector<float>& logits,
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    const std::span<const ActionNode> nodes) const {
    const SearchProofConfig& proof = *std::get<ModelRawArenaPlayer>(config_).proof;
    const SureWinResult win = prove_sure_win(
        view, SureWinQuery{proof.horizon_turns, proof.root_node_budget}, max_game_plies_,
        catalog_);
    if (win.status == SureWinStatus::WinProven) {
        const auto found = std::find(choices.begin(), choices.end(), *win.choice);
        if (found == choices.end()) throw std::logic_error("certified choice is not legal");
        return static_cast<std::size_t>(std::distance(choices.begin(), found));
    }
    std::vector<float> scored(logits.begin(), logits.end());
    std::size_t remaining = scored.size();
    const auto losing = [&](const std::size_t index, const std::uint64_t budget) {
        const SureWinQuery query{
            proof.horizon_turns,
            static_cast<std::uint32_t>(std::min<std::uint64_t>(
                budget, std::numeric_limits<std::uint32_t>::max()))};
        return prove_losing_choice(view, choices[index], query, max_game_plies_, catalog_);
    };
    if (proof.entry_node_budget != 0) {
        std::vector<bool> proven(scored.size(), false);
        std::size_t count = 0;
        for (std::size_t index = 0; index < scored.size(); ++index) {
            proven[index] = losing(index, proof.entry_node_budget).losing;
            count += proven[index];
        }
        if (count < scored.size()) {
            for (std::size_t index = 0; index < scored.size(); ++index) {
                if (proven[index]) scored[index] = -std::numeric_limits<float>::infinity();
            }
            remaining -= count;
        }
    }
    std::uint64_t allowance = proof.root_node_budget;
    std::size_t selected = decode_greedy(scored, nodes);
    while (allowance != 0 && remaining > 1) {
        const LosingChoiceResult verdict = losing(selected, allowance);
        allowance -= std::min(allowance, verdict.nodes);
        if (!verdict.losing) break;
        scored[selected] = -std::numeric_limits<float>::infinity();
        --remaining;
        selected = decode_greedy(scored, nodes);
    }
    return selected;
}

std::pair<std::size_t, double> PlayerRuntime::select_raw(
    const SearchEvaluation& output,
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    const std::span<const ActionNode> nodes,
    const std::uint64_t decision_seed) const {
    const auto& raw = std::get<ModelRawArenaPlayer>(config_);
    if (output.policy_logits.size() != choices.size()) {
        throw std::logic_error("arena raw policy is not aligned to choices");
    }
    const auto& logits = output.policy_logits;
    if (raw.selection != RawSelection::Sampled) {
        if (raw.proof) return {select_proven(logits, view, choices, nodes), 0.0};
        return {decode_greedy(logits, nodes), 0.0};
    }
    const auto best = std::max_element(logits.begin(), logits.end());
    std::vector<double> weights;
    weights.reserve(logits.size());
    double total = 0.0;
    for (const float logit : logits) {
        weights.push_back(std::exp(logit - *best));
        total += weights.back();
    }
    if (raw.exploration_floor > 0.0) {
        const std::vector<double> law = exploration_law(nodes, raw.exploration_reference);
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = (1.0 - raw.exploration_floor) * weights[i] / total
                + raw.exploration_floor * law[i];
        }
        total = 1.0;
    }
    const std::size_t selected =
        sample_categorical(weights, derive64(decision_seed, "raw-policy"));
    return {selected, std::log(weights[selected] / total)};
}

std::vector<SearchEvaluation> PlayerRuntime::request(const SearchEvaluationBatch& batch) const {
    if (!evaluator_) throw std::logic_error("arena direct player cannot evaluate search leaves");
    return batch.request(*evaluator_);
}

void PlayerRuntime::warm(const SearchEvaluationInput& input) const {
    if (evaluator_) evaluator_->evaluate(std::span<const SearchEvaluationInput>(&input, 1));
}

}  // namespace cppsml
