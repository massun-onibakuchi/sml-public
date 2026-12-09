#include "tree_internal.hpp"
#include "cppsml/common/public_state.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cppsml::internal {
namespace {

// Bounds what an idle pool thread keeps; see `EntryPool`.
constexpr std::size_t kSpareEntryLimit = 256;
constexpr std::size_t kSpareNodeLimit = 1024;
constexpr std::size_t kSpareSuccessorLimit = 1024;

std::size_t phase_index(const DecisionPhase phase) {
    return phase == DecisionPhase::Main ? 0 : 1;
}

std::unique_ptr<PublicNode> public_node(EntryPool& pool, Decision decision) {
    conceal_all(decision.state);
    auto node = pool.take_node();
    node->decision = std::move(decision);
    return node;
}

}  // namespace

void ChoiceEdges::reset(const std::size_t count) {
    if (count > UINT16_MAX) throw std::length_error("choice list exceeds action index range");
    slots_.assign(count, 0);
    traversed_.clear();
    selection_total_ = 0;
}

Edge& ChoiceEdges::materialize(const std::size_t action) {
    auto& slot = slots_[action];
    if (!slot) {
        traversed_.emplace_back();
        slot = static_cast<std::uint16_t>(traversed_.size());
    }
    return traversed_[slot - 1];
}

Utility to_utility(const std::array<double, kMaxPlayers>& utility) {
    Utility result{};
    std::copy_n(utility.begin(), kPlayerCount, result.begin());
    return result;
}

std::uint64_t progress(const Decision& decision) {
    return std::uint64_t{decision.state.game_ply} * 2
        + (decision.phase == DecisionPhase::Cleanup ? 1U : 0U);
}

EntrySlot& PublicNode::entry_at(const SeatType& type, const Layer layer) {
    if (!has_primary) {
        primary_type = type;
        has_primary = true;
        if (layer == Layer::Root) return primary_root;
        if (!overflow) overflow = std::make_unique<Overflow>();
        return overflow->primary_model;
    }
    if (primary_type == type) {
        if (layer == Layer::Root) return primary_root;
        if (!overflow) overflow = std::make_unique<Overflow>();
        return overflow->primary_model;
    }
    if (!overflow) overflow = std::make_unique<Overflow>();
    for (TypedEntries& typed : overflow->others) {
        if (typed.type == type) return typed.at(layer);
    }
    overflow->others.push_back(TypedEntries{type, {}, {}});
    return overflow->others.back().at(layer);
}

EntrySlot* PublicNode::find_entry_at(const SeatType& type, const Layer layer) noexcept {
    if (!has_primary) return nullptr;
    if (primary_type == type) {
        if (layer == Layer::Root) return &primary_root;
        return overflow ? &overflow->primary_model : nullptr;
    }
    if (!overflow) return nullptr;
    for (TypedEntries& typed : overflow->others) {
        if (typed.type == type) return &typed.at(layer);
    }
    return nullptr;
}

Successor* find_successor(PublicNode& node, const TurnChoice& choice) {
    for (const std::unique_ptr<Successor>& existing : node.successors) {
        if (existing->choice == choice) return existing.get();
    }
    return nullptr;
}

Successor& SuccessorBuilder::successor(PublicNode& node, const TurnChoice& choice, EntryPool& pool) const {
    if (Successor* existing = find_successor(node, choice)) return *existing;
    auto made = pool.take_successor();
    made->choice = choice;
    // Only buying a concealed reserve reads a hidden identity; the choice names it, so apply
    // where the actor holds it.
    const Decision* base = &node.decision;
    std::optional<Decision> revealed;
    if (choice.is_main() && choice.family() == PrimaryFamily::BuyReserved) {
        const std::uint8_t actor = node.actor();
        const std::uint8_t slot = *choice.reserve_slot();
        if (node.decision.state.players[actor].reserves[slot]->concealed) {
            revealed = node.decision;
            const std::uint16_t card = *choice.target_card_id();
            revealed->state.players[actor].reserves[slot]->card_id = card;
            revealed->state.unknown_card_ids.erase(card);
            base = &*revealed;
        }
    }
    if (choice.is_cleanup()) {
        TurnStep step = apply_cleanup(*base, choice, max_game_plies_, *catalog_);
        made->terminal = step.terminal;
        if (!step.terminal) made->next = public_node(pool, std::move(step.decision));
    } else {
        MainOutcome outcome = apply_main(*base, choice, max_game_plies_, *catalog_);
        if (outcome.terminal) {
            made->terminal = outcome.terminal;
        } else if (outcome.awaiting_draw()) {
            if (outcome.draw->kind == DrawKind::BlindReserve) {
                TurnStep step = resolve_main(
                    outcome, outcome.outcome_card_ids.front(), max_game_plies_, *catalog_);
                if (step.terminal) throw std::logic_error("a blind draw ended the game");
                made->next = public_node(pool, std::move(step.decision));
            }
            made->draw = std::make_unique<MainOutcome>(std::move(outcome));
        } else {
            TurnStep step = resolve_main(std::move(outcome), std::nullopt, max_game_plies_, *catalog_);
            if (step.terminal) throw std::logic_error("an undrawn forced turn ended late");
            made->next = public_node(pool, std::move(step.decision));
        }
    }
    node.successors.push_back(std::move(made));
    return *node.successors.back();
}

PublicNode& SuccessorBuilder::refill(Successor& successor, const std::uint16_t card, EntryPool& pool) const {
    for (OutcomeBranch& branch : successor.refills) {
        if (branch.card == card) return *branch.node;
    }
    TurnStep step = resolve_main(*successor.draw, card, max_game_plies_, *catalog_);
    // A forced cleanup that ends the game is adjudicated before any draw.
    if (step.terminal) throw std::logic_error("a refill outcome ended the game");
    successor.refills.push_back(OutcomeBranch{card, public_node(pool, std::move(step.decision))});
    return *successor.refills.back().node;
}

std::unique_ptr<PublicNode> extract_public(
    std::unique_ptr<PublicNode>& node, const Decision& observed) {
    if (!node) return nullptr;
    if (node->decision == observed) return std::move(node);
    if (progress(node->decision) >= progress(observed)) return nullptr;
    for (const std::unique_ptr<Successor>& successor : node->successors) {
        if (std::unique_ptr<PublicNode> found = extract_below(*successor, observed)) return found;
    }
    return nullptr;
}

std::unique_ptr<PublicNode> extract_below(Successor& successor, const Decision& observed) {
    if (std::unique_ptr<PublicNode> found = extract_public(successor.next, observed)) return found;
    for (OutcomeBranch& branch : successor.refills) {
        if (std::unique_ptr<PublicNode> found = extract_public(branch.node, observed)) return found;
    }
    return nullptr;
}

EntryPool& EntryPool::local() {
    thread_local EntryPool pool;
    return pool;
}

std::unique_ptr<InfoEntry> EntryPool::take(const DecisionPhase phase) {
    std::vector<std::unique_ptr<InfoEntry>>& spare = spare_[phase_index(phase)];
    if (spare.empty()) return std::make_unique<InfoEntry>();
    std::unique_ptr<InfoEntry> entry = std::move(spare.back());
    spare.pop_back();
    return entry;
}

std::unique_ptr<PublicNode> EntryPool::take_node() {
    if (spare_nodes_.empty()) return std::make_unique<PublicNode>();
    std::unique_ptr<PublicNode> node = std::move(spare_nodes_.back());
    spare_nodes_.pop_back();
    return node;
}

std::unique_ptr<Successor> EntryPool::take_successor() {
    if (spare_successors_.empty()) return std::make_unique<Successor>();
    std::unique_ptr<Successor> succ = std::move(spare_successors_.back());
    spare_successors_.pop_back();
    return succ;
}

void EntryPool::release(std::unique_ptr<InfoEntry> entry) {
    if (!entry) return;
    entry->edges.reset(0);
    entry->logits.reset();
    std::vector<std::unique_ptr<InfoEntry>>& spare = spare_[phase_index(entry->view->phase)];
    entry->view = nullptr;
    if (spare.size() < kSpareEntryLimit) spare.push_back(std::move(entry));
}

void EntryPool::release(std::unique_ptr<PublicNode> root) {
    if (!root) return;
    stack_.push_back(std::move(root));
    while (!stack_.empty()) {
        std::unique_ptr<PublicNode> node = std::move(stack_.back());
        stack_.pop_back();
        if (auto active = node->primary_root.take_expanded()) release(std::move(active));
        node->primary_root.reset();
        node->has_primary = false;
        if (node->overflow) {
            if (auto active = node->overflow->primary_model.take_expanded()) release(std::move(active));
            for (TypedEntries& typed : node->overflow->others) {
                if (auto active = typed.root.take_expanded()) release(std::move(active));
                if (auto active = typed.model.take_expanded()) release(std::move(active));
            }
            node->overflow.reset();
        }
        for (std::unique_ptr<Successor>& successor : node->successors) {
            if (successor->next) stack_.push_back(std::move(successor->next));
            for (OutcomeBranch& branch : successor->refills) {
                if (branch.node) stack_.push_back(std::move(branch.node));
            }
            if (spare_successors_.size() < kSpareSuccessorLimit) {
                successor->terminal.reset();
                successor->draw.reset();
                successor->refills.clear();
                spare_successors_.push_back(std::move(successor));
            }
        }
        node->successors.clear();
        if (spare_nodes_.size() < kSpareNodeLimit) {
            spare_nodes_.push_back(std::move(node));
        }
    }
}

}  // namespace cppsml::internal
