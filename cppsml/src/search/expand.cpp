#include "worker_internal.hpp"
#include "cppsml/common/turn_outcome.hpp"

#include "cppsml/common/contracts.hpp"
#include "splendor/detail/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/softmax.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace cppsml::internal {
namespace {

// Checked once, before the tree or memo owns it. Single-allocation control block + floats.
SharedLogits checked_policy(const std::vector<float>& logits, const std::size_t choices) {
    if (logits.size() != choices) {
        throw std::invalid_argument("evaluator returned an invalid search result");
    }
    if (std::any_of(logits.begin(), logits.end(), [](float x) { return !std::isfinite(x); })) {
        throw std::invalid_argument("policy logits must be finite");
    }
    auto buffer = std::make_shared_for_overwrite<float[]>(choices);
    std::memcpy(buffer.get(), logits.data(), choices * sizeof(float));
    return SharedLogits{std::move(buffer), static_cast<std::uint32_t>(choices)};
}

void check_utility(const SeatUtilities& utility, const std::uint8_t seats) {
    for (std::size_t seat = 0; seat < utility.size(); ++seat) {
        const float value = utility[seat];
        if (seat < seats ? !(value >= -1.0F && value <= 1.0F) : value != 0.0F) {
            throw std::invalid_argument("evaluator returned an invalid search result");
        }
    }
}

}  // namespace

const Utility& leaf_utility(const InfoEntry& entry) {
    return entry.resolved ? entry.resolved->utility : entry.evaluator_utility;
}

// By resolution, from the memo, or left pending; evaluations ask for utilities only. The root
// is installed and readied at once, even resolved. Below-root memo hits are held until the
// round settles, so no path depends on earlier invocations. Returns whether installed (root:
// ready).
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
    if (root || may_end || (proof && proof->entry_node_budget != 0)) {
        materialize_choices(*entry);
        if (may_end) mark_resolved(*entry);
    }
    if (root) {
        node.entry_at(type, layer).set_expanded(std::move(entry));
        return ready_root(simulation);
    }
    prove_entry(*entry);
    if (entry->resolved) {
        simulation.outcome = entry->resolved->utility;
        node.entry_at(type, layer).set_expanded(std::move(entry));
        return true;
    }
    // World utility, memoized under the world; priors still read the actor view.
    const bool world = world_valued(simulation, actor);
    Decision revealed;
    if (world) {
        const auto* puct = std::get_if<PuctSearchConfig>(&config());
        const bool clear_other_concealed = puct && puct->world_leaves == WorldLeaves::OwnKnown;
        world_view(node.decision, simulation.world, revealed, clear_other_concealed);
    }
    const ViewKey key(world ? revealed : view);
    const bool hit = complete_from_memo(*entry, key);
    if (hit) simulation.outcome = leaf_utility(*entry);
    InfoEntry* const target_entry = entry.get();
    auto& leaf = simulation.leaf.emplace(PendingLeaf{
        std::move(entry), target_entry, &node, type, layer, std::nullopt, key,
        EvaluationNeed::Utility, world});
    if (!hit) leaf.view = world ? reveal(std::move(revealed)) : observe(view, actor);
    if (world) {
        leaf.entry->logits.reset();
        if (prefetch_world_policy_ && !memo_.find(ViewKey(view))) {
            leaf.actor_row = std::make_unique<PlayerView>(observe(view, actor));
        }
    }
    if (!state_only_value_ && (!hit || leaf.actor_row) && leaf.entry->choices.empty()) {
        detail::legal_choices(view, catalog_, leaf.entry->choices);
    }
    return false;
}

// Root simulation: actor lacks a root-seat card (`Own`), or the root leaf lacks the world's
// other cards (`All`). Model simulations keep actor views.
bool SearchWorkerImpl::world_valued(const Simulation& simulation, const std::uint8_t actor) const {
    const auto* puct = std::get_if<PuctSearchConfig>(&config());
    if (!puct || puct->world_leaves == WorldLeaves::None || simulation.model) return false;
    if (actor != root_seat_) return holds_fixed(simulation.world);
    return puct->world_leaves == WorldLeaves::All
        && std::any_of(simulation.world.begin(), simulation.world.end(),
                       [actor](const HiddenCard& hidden) { return hidden.seat != actor; });
}

// Completes the root's reported evaluation and priors from the memo, or leaves the first gap
// pending.
bool SearchWorkerImpl::ready_root(Simulation& simulation) {
    const SeatType type = seat_type(secrets_, root_seat_);
    InfoEntry& entry = *tree_->entry_at(type, Layer::Root).expanded();
    if (entry.evaluated && entry.has_priors()) return true;
    const ViewKey key(*entry.view);
    if (!entry.evaluated) {
        complete_from_memo(entry, key);
    } else if (const auto* actor = memo_.find(key)) {
        entry.logits = actor->logits;
    }
    if (entry.logits) {
        complete_priors(entry);
        return true;
    }
    simulation.leaf = PendingLeaf{
        nullptr, &entry, tree_.get(), type, Layer::Root, observe(*entry.view, root_seat_), key,
        entry.evaluated ? EvaluationNeed::Policy : EvaluationNeed::Utility};
    return false;
}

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

// Inflate a frontier only on first selection or promotion to the root.
InfoEntry* SearchWorkerImpl::promote(EntrySlot& slot, PublicNode& node, const SeatType& type) {
    auto entry = new_entry(node, type);
    materialize_choices(*entry);
    complete_value(*entry, slot.frontier());
    if (slot.is_policy_frontier()) {
        entry->logits = slot.take_logits();
        complete_priors(*entry);
    }
    InfoEntry* result = entry.get();
    slot.set_expanded(std::move(entry));
    return result;
}

void SearchWorkerImpl::materialize_choices(InfoEntry& entry) {
    detail::legal_choices(*entry.view, catalog_, entry.choices);
    entry.edges.reset(entry.choices.size());
}

// Logits too if returned unasked. False on miss.
bool SearchWorkerImpl::complete_from_memo(InfoEntry& entry, const ViewKey& key) {
    const MemoizedEvaluation* found = memo_.find(key);
    if (!found) return false;
    complete_value(entry, found->utility);
    entry.logits = found->logits;
    return true;
}

std::span<const float> SearchWorkerImpl::recalled_policy(const PlayerView& view) const {
    const MemoizedEvaluation* found = memo_.find(ViewKey(view.decision()));
    return found && found->logits ? found->logits.span() : std::span<const float>{};
}

void SearchWorkerImpl::complete_value(
    InfoEntry& entry, const std::span<const float, kPlayerCount> utility) const {
    std::copy(utility.begin(), utility.end(), entry.evaluator_utility.begin());
    entry.evaluator_value = utility[entry.actor()];
    entry.evaluated = true;
}

void SearchWorkerImpl::complete_priors(InfoEntry& entry) const {
    softmax(entry.logits.span(), entry.priors);
    const auto* puct = std::get_if<PuctSearchConfig>(&config());
    double temperature = puct ? puct->prior_temperature : 1.0;
    if (puct && puct->prior_opening
        && entry.view->state.game_ply < puct->prior_opening->before_game_ply) {
        temperature = puct->prior_opening->temperature;
    }
    if (temperature != 1.0) {
        // Node's public ply: invariant under re-rooting.
        softmax(entry.logits.span(), entry.tempered_priors, temperature);
    }
}

std::optional<Utility> SearchWorkerImpl::exact_outcome(
    const InfoEntry& entry, const std::size_t action) const {
    const std::optional<std::array<double, kMaxPlayers>> seats =
        exact_turn_outcome(*entry.view, entry.choices[action], max_game_plies_, catalog_);
    if (!seats) return std::nullopt;
    return to_utility(*seats);
}

// Before the cap only the closing seat can end the game.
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
            const PrimaryFamily family = choice.family();
            const bool buys = family == PrimaryFamily::BuyVisible
                || family == PrimaryFamily::BuyReserved;
            reachable += noble_prestige
                + (buys ? catalog_.card(*choice.target_card_id()).prestige : 0U);
        } else if (const auto noble = choice.noble_slot()) {
            reachable += catalog_.noble(*state.noble_ids[*noble]).prestige;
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

// Final entries take their best outcome; any entry takes an immediate win.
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

// New below-root entries are held until the round settles, like memo hits.
const Utility& SearchWorkerImpl::install(Simulation& simulation, SearchEvaluation evaluation) {
    PendingLeaf& pending = *simulation.leaf;
    InfoEntry& entry = pending.target();
    check_utility(evaluation.utility, entry.view->state.player_count);
    if (!pending.world && !evaluation.policy_logits.empty()) {
        entry.logits = checked_policy(evaluation.policy_logits, entry.choices.size());
    }
    memo_.insert(pending.key, entry.logits, evaluation.utility);
    complete_value(entry, std::span(evaluation.utility).first<kPlayerCount>());
    if (entry.logits && !pending.entry) complete_priors(entry);
    if (pending.entry) {
        pending.view.reset();
    } else {
        simulation.leaf.reset();
    }
    return leaf_utility(entry);
}

// Second row for the same leaf. Do not promote the policy yet: later descents must respect the
// deferred-prior barrier.
void SearchWorkerImpl::install_actor_row(PendingLeaf& leaf, SearchEvaluation evaluation) {
    auto& entry = *leaf.entry;
    check_utility(evaluation.utility, entry.view->state.player_count);
    const SharedLogits logits = evaluation.policy_logits.empty() ? SharedLogits{}
        : checked_policy(evaluation.policy_logits, entry.choices.size());
    memo_.insert(ViewKey(*entry.view), logits, evaluation.utility);
    leaf.actor_row.reset();
}

void SearchWorkerImpl::install_priors(Simulation& simulation, SearchEvaluation evaluation) {
    PendingLeaf& pending = *simulation.leaf;
    InfoEntry& entry = pending.target();
    entry.logits = checked_policy(evaluation.policy_logits, entry.choices.size());
    finish_priors(simulation);
}

void SearchWorkerImpl::finish_priors(Simulation& simulation) {
    complete_priors(simulation.leaf->target());
    PublicNode* const node = simulation.leaf->node;
    simulation.leaf.reset();
    if (stage_ != Stage::Root) simulation.awaits_priors = node;
}

}  // namespace cppsml::internal
