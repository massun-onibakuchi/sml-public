#include "worker_internal.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

// Endgame proofs (docs/specs/search.md#endgame-proofs): the solver hands the tree only proven
// outcomes.
namespace cppsml {

std::size_t select_proven_choice(
    const SearchProofConfig& proof,
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const PlayerView& view,
    const std::span<const TurnChoice> choices,
    const std::span<const float> logits,
    const std::function<std::size_t(std::span<const float>)>& select) {
    ProofSession prover(max_game_plies, catalog, proof.horizon_turns);
    if (const auto choice = prover.root_choice(view, proof.root_node_budget)) {
        const auto found = std::find(choices.begin(), choices.end(), *choice);
        if (found == choices.end()) throw std::logic_error("certified choice is not legal");
        return static_cast<std::size_t>(found - choices.begin());
    }
    std::vector<float> scored(logits.begin(), logits.end());
    std::size_t remaining = scored.size();
    if (proof.entry_node_budget != 0) {
        std::vector<bool> proven(scored.size(), false);
        std::size_t count = 0;
        for (std::size_t index = 0; index < scored.size(); ++index) {
            proven[index] = prover.losing_choice(view, choices[index], proof.entry_node_budget).losing;
            count += proven[index];
        }
        if (count < scored.size()) {
            for (std::size_t index = 0; index < scored.size(); ++index) {
                if (proven[index]) scored[index] = -std::numeric_limits<float>::infinity();
            }
            remaining -= count;
        }
    }
    std::uint32_t allowance = proof.root_node_budget;
    std::size_t selected = select(scored);
    while (allowance != 0 && remaining > 1) {
        const auto verdict = prover.losing_choice(view, choices[selected], allowance);
        allowance -= static_cast<std::uint32_t>(std::min<std::uint64_t>(allowance, verdict.nodes));
        if (!verdict.losing) break;
        scored[selected] = -std::numeric_limits<float>::infinity();
        --remaining;
        selected = select(scored);
    }
    return selected;
}

namespace internal {

const SearchProofConfig* SearchWorkerImpl::proof_config() const {
    return std::visit(
        [](const auto& value) -> const SearchProofConfig* {
            return value.proof ? &*value.proof : nullptr;
        },
        config());
}

// Exact utility: the actor's sole win.
void SearchWorkerImpl::resolve_proven(InfoEntry& entry, const TurnChoice& choice) const {
    const auto found = std::find(entry.choices.begin(), entry.choices.end(), choice);
    if (found == entry.choices.end()) throw std::logic_error("a certified choice is not a choice");
    TerminalFacts win;
    win.player_count = entry.view->state.player_count;
    win.winners = static_cast<SeatMask>(1U << entry.actor());
    entry.resolved = InfoEntry::Resolution{
        to_utility(terminal_utilities(win)),
        static_cast<std::size_t>(found - entry.choices.begin()), true};
}

void SearchWorkerImpl::prove_entry(InfoEntry& entry) {
    const SearchProofConfig* proof = proof_config();
    if (!proof || proof->entry_node_budget == 0 || entry.resolved) return;
    if (auto choice = prover_->entry_choice(observe_actor(*entry.view), proof->entry_node_budget)) {
        resolve_proven(entry, *choice);
    }
}

void SearchWorkerImpl::prove_root() {
    const SearchProofConfig* proof = proof_config();
    if (resumes_root_ && proof) {
        // Deterministic for this view and configuration: certified losses persist, but a newly
        // selected choice gets full allowance.
        proof_allowance_ = 0;
        if (!root_->resolved) {
            refresh_exclusion();
            proof_allowance_ = proof->root_node_budget;
        }
        return;
    }
    losing_.assign(root_->edges.size(), false);
    excludes_losing_ = false;
    proof_allowance_ = 0;
    if (!proof || (root_->resolved && !root_->resolved->proven)) return;
    const auto view = observe_actor(*root_->view);
    if (auto choice = prover_->root_choice(view, proof->root_node_budget)) {
        resolve_proven(*root_, *choice);
        return;
    }
    for (std::size_t action = 0; proof->entry_node_budget != 0 && action < losing_.size(); ++action) {
        losing_[action] =
            prover_->losing_choice(view, root_->choices[action], proof->entry_node_budget).losing;
    }
    refresh_exclusion();
    proof_allowance_ = proof->root_node_budget;
}

void SearchWorkerImpl::refresh_exclusion() {
    const bool some = std::find(losing_.begin(), losing_.end(), true) != losing_.end();
    const bool has_alternative = std::find(losing_.begin(), losing_.end(), false) != losing_.end();
    excludes_losing_ = some && has_alternative;
    eligible_ = losing_;
    eligible_.flip();
}

// Exclude a proven-losing selection and reselect while some choice is not proven losing.
std::size_t SearchWorkerImpl::verify_selection(std::size_t selected) {
    if (!proof_config() || root_->resolved) return selected;
    const std::size_t original = selected;
    const std::vector<bool> searched = eligible_;
    const bool searched_excludes = excludes_losing_;
    while (true) {
        if (!losing_[selected]) {
            if (proof_allowance_ == 0) return selected;
            const auto result = prover_->losing_choice(
                observe_actor(*root_->view), root_->choices[selected], proof_allowance_);
            proof_allowance_ -=
                static_cast<std::uint32_t>(std::min<std::uint64_t>(proof_allowance_, result.nodes));
            losing_[selected] = result.losing;
            if (!losing_[selected]) return selected;
        }
        refresh_exclusion();
        if (!excludes_losing_) {
            eligible_ = searched;
            excludes_losing_ = searched_excludes;
            return original;
        }
        selected = select_root_action();
    }
}

}  // namespace internal
}  // namespace cppsml
