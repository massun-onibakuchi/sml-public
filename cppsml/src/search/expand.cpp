#include "worker_internal.hpp"
#include "cppsml/common/turn_outcome.hpp"

#include "cppsml/common/contracts.hpp"
#include "splendor/detail/turn.hpp"
#include "cppsml/common/game.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

// Expanding an information entry: the entry's view and choices, its exact outcomes and
// resolution, its evaluation from the memo, and installing a supplied evaluation.
namespace cppsml::internal {

const Utility& leaf_utility(const InfoEntry& entry) {
    return entry.resolved ? entry.resolved->utility : entry.evaluator_utility;
}

// Expands the `layer` entry of `node` for the type its actor holds in the simulation's
// world: by its resolution, from the memo, or by leaving its view pending in the
// simulation's leaf. Every evaluation is asked for utilities alone, so a deferring
// evaluator scores an entry's choices only once a descent selects among them (`primed`).
// The invocation's `root` is installed at once and readied (`ready_root`), even when
// resolved: its result reports its evaluator priors and value. An entry the memo
// completes below the root is held in the leaf like one awaiting evaluation, its outcome
// known, and installed when the round settles: within a round a memo hit is then
// indistinguishable from an evaluation, so no simulation's path depends on what earlier
// invocations happened to evaluate. Returns whether the entry is installed (the root:
// ready). Every view reaching here belongs to the validated root, a transition's
// successor of a legal choice, or a world drawn from one: valid by construction.
bool SearchWorkerImpl::expand(
    PublicNode& node, Simulation& simulation, const Layer layer, const bool root) {
    const std::uint8_t actor = node.actor();
    const SeatType type = seat_type(simulation.world, actor);
    auto entry = new_entry(node, type);
    const Decision& view = *entry->view;
    const auto* proof = proof_config();
    const auto& state = view.state;
    const bool may_end = state.game_ply + 1 >= max_game_plies_
        || (closes_round(state) && (state.endgame_triggered
            || state.players[actor].prestige + max_turn_prestige_ >= kTargetPrestige));
    if (root || !state_only_value_ || may_end || (proof && proof->entry_node_budget != 0)) {
        materialize_choices(*entry);
        if (may_end) mark_resolved(*entry);
    }
    if (root) {
        node.entries_of(type).at(layer) = std::move(entry);
        return ready_root(simulation);
    }
    prove_entry(*entry);
    if (entry->resolved) {
        simulation.outcome = entry->resolved->utility;
        node.entries_of(type).at(layer) = std::move(entry);
        return true;
    }
    const ViewKey key(view);
    if (complete_from_memo(*entry, key)) {
        simulation.outcome = leaf_utility(*entry);
        simulation.leaf = PendingLeaf{
            std::move(entry), &node, type, layer, std::nullopt, key, EvaluationNeed::Utility};
        return false;
    }
    simulation.leaf = PendingLeaf{
        std::move(entry), &node, type, layer,
        observe(view, actor), key,
        EvaluationNeed::Utility};
    return false;
}

// Whether the root seat's installed root entry holds an evaluation and its priors, which
// this invocation's result reports. A fresh root holds neither; a reused one may have been
// resolved below an earlier root, so never evaluated, or evaluated as a leaf whose priors
// were deferred. Completes what it lacks from the memo, or leaves the first thing it still
// lacks pending in the root simulation's leaf, keeping inherited statistics either way.
bool SearchWorkerImpl::ready_root(Simulation& simulation) {
    const SeatType type = seat_type(secrets_, root_seat_);
    InfoEntry& entry = *std::get<Expanded>(tree_->entries_of(type).root);
    if (entry.evaluated && entry.has_priors()) return true;
    const ViewKey key(*entry.view);
    if (!entry.evaluated && complete_from_memo(entry, key) && entry.has_priors()) return true;
    simulation.leaf = PendingLeaf{
        nullptr, tree_.get(), type, Layer::Root, observe(*entry.view, root_seat_), key,
        entry.evaluated ? EvaluationNeed::Policy : EvaluationNeed::Utility};
    return false;
}

// Pooled entries may come from another node or information layer.
std::unique_ptr<InfoEntry> SearchWorkerImpl::new_entry(const PublicNode& node, const SeatType& type) {
    auto entry = entry_pool().take(node.decision.phase);
    entry->view = &node.decision;
    if (type != kNoConcealedCard) {
        if (!entry->private_view) entry->private_view = std::make_unique<Decision>();
        seat_view(node.decision, type, *entry->private_view);
        entry->view = entry->private_view.get();
    } else {
        entry->private_view.reset();
    }
    entry->choices.clear();
    entry->logits.reset();
    entry->priors.clear();
    entry->tempered_priors.clear();
    entry->evaluator_utility = {};
    entry->evaluator_value = 0.0F;
    entry->evaluated = false;
    entry->exact.clear();
    entry->resolved.reset();
    return entry;
}

// Inflate an unresolved frontier only on first selection or promotion to the root.
// Its exact checks did not resolve it and its edges have never been visited.
InfoEntry* SearchWorkerImpl::promote(EntrySlot& slot, PublicNode& node, const SeatType& type) {
    auto entry = new_entry(node, type);
    materialize_choices(*entry);
    const auto& value = std::get<Frontier>(slot);
    std::copy(value.begin(), value.end(), entry->evaluator_utility.begin());
    entry->evaluator_value = value[node.actor()];
    entry->evaluated = true;
    InfoEntry* result = entry.get();
    slot = std::move(entry);
    return result;
}

void SearchWorkerImpl::materialize_choices(InfoEntry& entry) {
    detail::legal_choices(*entry.view, catalog_, entry.choices);
    entry.edges.reset(entry.choices.size());
}

// Completes `entry` from the memo exactly as the memoized utility-only evaluation did:
// its utilities, and its logits when the evaluator returned them unasked. False when the
// memo holds no evaluation of the view.
bool SearchWorkerImpl::complete_from_memo(InfoEntry& entry, const ViewKey& key) {
    const MemoizedEvaluation* found = memo_.find(key);
    if (!found) return false;
    complete_value(entry, found->utility);
    if (found->logits) {
        entry.logits = found->logits;
        complete_priors(entry);
    }
    return true;
}

void SearchWorkerImpl::complete_value(
    InfoEntry& entry, const std::span<const float, kPlayerCount> utility) const {
    std::copy(utility.begin(), utility.end(), entry.evaluator_utility.begin());
    entry.evaluator_value = utility[entry.actor()];
    entry.evaluated = true;
}

void SearchWorkerImpl::complete_priors(InfoEntry& entry) const {
    softmax(*entry.logits, entry.priors);
    const auto* puct = std::get_if<PuctSearchConfig>(&config());
    double temperature = puct ? puct->prior_temperature : 1.0;
    if (puct && puct->prior_opening
        && entry.view->state.game_ply < puct->prior_opening->before_game_ply) {
        temperature = puct->prior_opening->temperature;
    }
    if (temperature != 1.0) {
        // The node's own public ply makes this invariant under re-rooting.
        softmax(*entry.logits, entry.tempered_priors, temperature);
    }
}

// The exact terminal utilities of `action` when its turn ends the game regardless of the
// draw, from the entry's own view.
std::optional<Utility> SearchWorkerImpl::exact_outcome(
    const InfoEntry& entry, const std::size_t action) const {
    const std::optional<std::array<double, kMaxPlayers>> seats =
        exact_turn_outcome(*entry.view, entry.choices[action], max_game_plies_, catalog_);
    if (!seats) return std::nullopt;
    return to_utility(*seats);
}

// The exact outcome of `action`, checked once. Before the cap only the round's closing seat
// can end the game, by completing a triggered round or by reaching the target; a choice
// whose card and best visible noble leave the actor below the target in an untriggered
// round continues without a transition.
std::optional<Utility> SearchWorkerImpl::immediate_outcome(
    InfoEntry& entry, const std::size_t action) const {
    const State& state = entry.view->state;
    const std::uint8_t actor = state.current_player;
    const bool capped = state.game_ply + 1 >= max_game_plies_;
    if (!closes_round(state) && !capped) return std::nullopt;
    if (!state.endgame_triggered && !capped) {
        const TurnChoice& choice = entry.choices[action];
        std::uint32_t reachable = state.players[actor].prestige;
        if (entry.view->phase == DecisionPhase::Main) {
            std::uint32_t noble_prestige = 0;
            for (const auto& id : state.noble_ids) {
                if (id) {
                    noble_prestige =
                        std::max<std::uint32_t>(noble_prestige, catalog_.noble(*id).prestige);
                }
            }
            const Primary& primary = choice.primary;
            const bool buys = primary.family == PrimaryFamily::BuyVisible
                || primary.family == PrimaryFamily::BuyReserved;
            reachable += noble_prestige
                + (buys ? catalog_.card(*primary.target_card_id).prestige : 0U);
        } else if (choice.noble_slot) {
            reachable += catalog_.noble(*state.noble_ids[*choice.noble_slot]).prestige;
        }
        if (reachable < kTargetPrestige) return std::nullopt;
    }
    if (entry.exact.empty()) entry.exact.resize(entry.choices.size());
    ExactOutcome& exact = entry.exact[action];
    if (!exact.checked) {
        exact.checked = true;
        exact.utility = exact_outcome(entry, action);
    }
    return exact.utility;
}

// An entry is final when every choice ends the game: the closing seat completes a
// triggered round, or the next ply reaches the cap. A final entry takes its best outcome;
// any entry takes an immediate win, since no action beats one.
void SearchWorkerImpl::mark_resolved(InfoEntry& entry) const {
    const std::uint8_t actor = entry.actor();
    bool final = true;
    std::optional<InfoEntry::Resolution> best;
    for (std::size_t action = 0; action < entry.edges.size(); ++action) {
        const std::optional<Utility> outcome = immediate_outcome(entry, action);
        if (!outcome) {
            final = false;
            continue;
        }
        if ((*outcome)[actor] == 1.0) {
            entry.resolved = InfoEntry::Resolution{*outcome, action};
            return;
        }
        if (!best || (*outcome)[actor] > best->utility[actor]) {
            best = InfoEntry::Resolution{*outcome, action};
        }
    }
    if (final) entry.resolved = best;
}

// Completes `simulation`'s pending leaf with a utility-only evaluation, its logits present
// or deferred, and returns the utilities it backs up. A new entry below the root is held
// in the leaf, like one the memo completed, until the round settles: a simulation the
// round's later calls resume waits on it, as on any entry the round is still expanding.
const Utility& SearchWorkerImpl::install(Simulation& simulation, SearchEvaluation evaluation) {
    PendingLeaf& pending = *simulation.leaf;
    InfoEntry& entry = pending.target();
    // Seated seats carry a utility in [-1, 1]; an unseated entry is zero.
    const std::uint8_t seats = entry.view->state.player_count;
    bool valid_utility = true;
    for (std::size_t seat = 0; seat < kMaxPlayers; ++seat) {
        const float value = evaluation.utility[seat];
        valid_utility = valid_utility
            && (seat < seats ? std::isfinite(value) && value >= -1.0F && value <= 1.0F
                             : value == 0.0F);
    }
    const bool deferred = evaluation.policy_logits.empty();
    if ((!deferred && evaluation.policy_logits.size() != entry.choices.size()) || !valid_utility) {
        throw std::invalid_argument("evaluator returned an invalid search result");
    }
    // The memo and every entry that hits it share the unmodified eager policy. Each
    // can outlive the other (re-root, eviction, pool reuse). Deferred leaves own none.
    if (!deferred) {
        entry.logits = std::make_shared<const std::vector<float>>(std::move(evaluation.policy_logits));
    }
    memo_.insert(pending.key, entry.logits, evaluation.utility);
    complete_value(entry, std::span(evaluation.utility).first<kPlayerCount>());
    if (!deferred) complete_priors(entry);
    if (pending.entry) {
        pending.view.reset();
    } else {
        simulation.leaf.reset();
    }
    return leaf_utility(entry);
}

// Completes the deferred priors `simulation`'s pending leaf requested for an installed
// entry. A descent below the root resumes at that entry once every pending leaf is in.
void SearchWorkerImpl::install_priors(Simulation& simulation, SearchEvaluation evaluation) {
    PendingLeaf& pending = *simulation.leaf;
    InfoEntry& entry = pending.target();
    if (evaluation.policy_logits.size() != entry.choices.size()) {
        throw std::invalid_argument("evaluator returned an invalid search result");
    }
    entry.logits = std::make_shared<const std::vector<float>>(std::move(evaluation.policy_logits));
    complete_priors(entry);
    PublicNode* const node = pending.node;
    simulation.leaf.reset();
    if (stage_ != Stage::Root) simulation.awaits_priors = node;
}

}  // namespace cppsml::internal
