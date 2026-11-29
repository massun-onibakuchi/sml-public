#include "worker_internal.hpp"

#include <algorithm>
#include <stdexcept>

// Endgame proofs in the search (docs/specs/search.md#endgame-proofs): the solver runs
// beside the statistics and hands the tree only proven outcomes -- a resolution for an
// entry whose actor can force a win, and the root choices that let another seat force one.
// Every query is a function of the proving actor's own knowledge and the configuration.
namespace cppsml::internal {

const SearchProofConfig* SearchWorkerImpl::proof_config() const {
    return std::visit(
        [](const auto& value) -> const SearchProofConfig* {
            return value.proof ? &*value.proof : nullptr;
        },
        config());
}

// The certified choice wins for the entry's actor whatever every other seat and every draw
// does: its exact utility is the actor's sole win.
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
        // Proof queries are deterministic in this unchanged view/configuration.
        // Keep certified losses out of subsequent slices, but give verification of
        // a newly selected choice its full allowance. If every choice has since
        // been proven losing, the new slice searches all of them again.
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

// The choice actually played gets the root's remaining allowance: while the selected
// choice is proven losing and some choice is not, it leaves play and the root selects
// again. Should every choice turn out proven losing, the statistics' own selection
// stands under the exclusion the simulations ran with, whose estimates they hold.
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
            proof_allowance_ -= static_cast<std::uint32_t>(result.nodes);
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

}  // namespace cppsml::internal
