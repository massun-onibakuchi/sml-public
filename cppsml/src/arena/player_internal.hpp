#pragma once

#include "cppsml/arena/arena.hpp"
#include "cppsml/search/worker.hpp"

#include "splendor/action_tree.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cppsml {

// The stage-wise greedy choice over one evaluation's logits and the decision's
// `action_tree` (aligned with `logits`): the family of greatest total softmax mass, its
// intent of greatest total mass, then that intent's first maximum logit; the earlier
// family or intent in choice order on a tie. Excluded choices carry -inf and no mass.
std::size_t select_stage_greedy(
    std::span<const float> logits,
    std::span<const ActionNode> nodes);

// One arena player configuration made playable: its opened evaluator, if it plays a model,
// and its rule, raw-policy or search decisions. Calls are safe from any thread unless the
// evaluator is `exclusive` (a CUDA session serializes its Runs), which `with_own_sessions`
// reopens for each further worker that plays it.
class PlayerRuntime {
public:
    PlayerRuntime(
        ArenaPlayerConfig config,
        std::uint32_t max_game_plies,
        const Catalog& catalog,
        std::string runtime_library_path,
        std::size_t cuda_worker_threads,
        std::span<const PlayerRuntime> opened = {});

    // The same player with its own sessions, the evaluator opened again.
    PlayerRuntime with_own_sessions() const;
    bool exclusive() const { return exclusive_; }
    bool rule() const { return std::holds_alternative<RulePolicy>(config_); }

    // A searched player's worker for one game, descending `leaf_batch` simulations per
    // evaluator call: open-ended (full results) on the clock, else selected-action
    // searches. None for any other player.
    std::unique_ptr<SearchWorker> make_worker(std::uint32_t leaf_batch, bool clocked) const;

    // A rule player's choice at one of its seat's decisions, from its own view.
    std::size_t select_rule(
        const PlayerView& view,
        std::span<const TurnChoice> choices,
        std::uint64_t decision_seed) const;

    // A raw policy's evaluations of its pending decisions, one batched call per scheduler
    // step, so a raw seat costs a Run per step instead of one per decision.
    std::vector<SearchEvaluation> evaluate_raw(std::span<const SearchEvaluationInput> inputs) const;

    // The raw policy's choice index and its behavior log-probability from its evaluation of
    // `view`: 0 for either greedy selection; for sampled selection the behavior law's
    // log-probability (float32 logits, double softmax) mixed with the exploration law of
    // the decision's tree `nodes`.
    std::pair<std::size_t, double> select_raw(
        const SearchEvaluation& output,
        const PlayerView& view,
        const std::vector<TurnChoice>& choices,
        std::span<const ActionNode> nodes,
        std::uint64_t decision_seed) const;

    // A searched player's batched leaf request.
    std::vector<SearchEvaluation> request(const SearchEvaluationBatch& batch) const;

    // Pays for the evaluator's first call, if this player has one: a session is built on
    // it, and a TensorRT engine takes many seconds to build.
    void warm(const SearchEvaluationInput& input) const;

private:
    const ActorSource* model() const;
    std::size_t decode_greedy(
        const std::vector<float>& scored, std::span<const ActionNode> nodes) const;
    std::size_t select_proven(
        const std::vector<float>& logits,
        const PlayerView& view,
        const std::vector<TurnChoice>& choices,
        std::span<const ActionNode> nodes) const;

    ArenaPlayerConfig config_;
    std::uint32_t max_game_plies_;
    Catalog catalog_;
    std::string runtime_library_path_;
    std::size_t cuda_worker_threads_;
    std::shared_ptr<SearchEvaluator> evaluator_;
    bool exclusive_{};
};

}  // namespace cppsml
