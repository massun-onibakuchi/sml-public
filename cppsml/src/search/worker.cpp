#include "worker_internal.hpp"
#include "cppsml/common/public_state.hpp"

#include "cppsml/common/contracts.hpp"
#include "splendor/seed.hpp"
#include "splendor/detail/turn.hpp"
#include "cppsml/common/game.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace cppsml::internal {
namespace {

// The additive recurrence that spreads model simulations' root identities evenly over
// their enumeration at every prefix length.
constexpr double kGoldenStride = 0.6180339887498949;

}  // namespace

SearchWorkerImpl::SearchWorkerImpl(
    SearchConfig config,
    const std::uint32_t max_game_plies,
    Catalog catalog,
    const SearchUse use,
    SearchWorkerOptions options)
    : full_config_(std::move(config)),
      active_config_(&full_config_),
      max_game_plies_(max_game_plies),
      catalog_(std::move(catalog)),
      use_(use),
      leaf_batch_(options.leaf_batch),
      successors_(max_game_plies_, catalog_),
      state_only_value_(options.state_only_value) {
    if (const ValidationResult result = validate_search_config(full_config_); !result) {
        throw std::invalid_argument("invalid search configuration: " + result.message);
    }
    unsigned card_max = 0, noble_max = 0;
    for (const Card& c : catalog_.cards()) card_max = std::max<unsigned>(card_max, c.prestige);
    for (const Noble& n : catalog_.nobles()) noble_max = std::max<unsigned>(noble_max, n.prestige);
    max_turn_prestige_ = card_max + noble_max;
    if (leaf_batch_ == 0) throw std::invalid_argument("leaf_batch must be positive");
    if (std::optional<PuctSearchConfig>& fast = options.fast_search) {
        const auto* full = std::get_if<PuctSearchConfig>(&full_config_);
        if (!full || fast->c_puct != full->c_puct
            || fast->prior_temperature != full->prior_temperature
            || fast->prior_opening != full->prior_opening
            || fast->fpu_reduction != full->fpu_reduction
            || fast->move_selection != full->move_selection
            || fast->reuse_tree != full->reuse_tree || fast->proof != full->proof) {
            throw std::invalid_argument(
                "a fast search differs from the worker's PUCT configuration only in budget, "
                "model simulations, CLEANUP allocation and root noise");
        }
        if (const ValidationResult result = validate_search_config(*fast); !result) {
            throw std::invalid_argument("invalid fast search configuration: " + result.message);
        }
        fast_config_.emplace(std::move(*fast));
    }
    if (max_game_plies_ == 0) throw std::invalid_argument("max_game_plies must be positive");
    if (const auto* proof = proof_config()) {
        prover_.emplace(max_game_plies_, catalog_, proof->horizon_turns);
    }
}

void SearchWorkerImpl::begin(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal) {
    stop_ = nullptr;
    active_config_ = &full_config_;
    start_invocation(root, decision_seed, turn_ordinal);
}

void SearchWorkerImpl::begin_fast(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal) {
    if (!fast_config_) throw std::logic_error("the worker has no fast search");
    stop_ = nullptr;
    active_config_ = &*fast_config_;
    start_invocation(root, decision_seed, turn_ordinal);
}

void SearchWorkerImpl::begin_open_ended(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal,
    const SearchStop& stop,
    const std::uint32_t root_visit_limit,
    SearchLimit* const limit) {
    active_config_ = &full_config_;
    if (const ValidationResult result = validate_open_ended_search(config()); !result) {
        throw std::invalid_argument(result.message);
    }
    if (use_ != SearchUse::FullResult) {
        throw std::logic_error("an open-ended search returns a full result");
    }
    if (root_visit_limit == 0) throw std::invalid_argument("root_visit_limit must be positive");
    stop_ = &stop;
    root_visit_limit_ = root_visit_limit;
    limit_ = limit;
    limit_due_ = false;
    start_invocation(root, decision_seed, turn_ordinal);
}

void SearchWorkerImpl::start_invocation(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal) {
    if (!root.acting()) throw std::invalid_argument("a search root is the acting seat's own view");
    const Decision& decision = root.decision();
    require_player_count(decision.state);
    if (const ValidationResult result = validate_decision(decision, max_game_plies_, catalog_);
        !result) {
        throw std::invalid_argument("invalid search decision: " + result.message);
    }
    decision_seed_ = decision_seed;
    turn_ordinal_ = turn_ordinal;
    completed_ = 0;
    model_completed_ = 0;
    evaluations_ = 0;
    calls_ = 0;
    reused_ = false;
    resumes_root_ = stop_ && proof_config() && retains_whole_tree_
        && root_ && *root_->view == decision;
    cleanup_root_.reset();
    if (const auto* puct = std::get_if<PuctSearchConfig>(&config());
        puct && puct->cleanup && decision.phase == DecisionPhase::Cleanup) {
        cleanup_root_ = *puct->cleanup;
    }
    budget_ = std::visit([](const auto& value) { return value.simulation_budget; }, config());
    stops_when_decided_ = selection_can_stop_early();
    discard_simulations();
    root_seat_ = root.actor();
    own_secrets(decision, root_seat_, secrets_);
    Decision public_root = decision;
    conceal_all(public_root.state);
    others_conceal_ = false;
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        if (seat == root_seat_) continue;
        for (const auto& reserve : public_root.state.players[seat].reserves) {
            others_conceal_ = others_conceal_ || (reserve && reserve->concealed);
        }
    }
    stratum_offset_ = u01(derive64(decision_seed_, "stratum-offset"));
    keys_ = DrawKeys{
        derive64(decision_seed_, "chance"),
        derive64(decision_seed_, "belief"),
        derive64(decision_seed_, "model-policy"),
        derive64(decision_seed_, "model-chance"),
        derive64(decision_seed_, "public-belief")};
    adopt_tree(public_root);
    memo_.discard_before(progress(decision));
    TypedEntries& typed = tree_->entries_of(seat_type(secrets_, root_seat_));
    Simulation& first = start_simulations(1, false);
    first.world = secrets_;
    reused_ = activate(typed.root, *tree_, typed.type) != nullptr;
    if (reused_ ? ready_root(first) : expand(*tree_, first, Layer::Root, true)) {
        root_ = std::get<Expanded>(typed.root).get();
        start_algorithm();
        return;
    }
    collect_pending();
    stage_ = Stage::Root;
}

// Re-roots the previous invocation's tree at `public_root` when its statistics may serve
// this one, else starts a fresh tree. A fixed-budget invocation re-roots below the action
// it selected; an open-ended one selected nothing that was necessarily played, so its
// whole tree, root included, may hold the root. Statistics a seat's root simulations
// wrote depend on its concealed cards, so another seat inherits only a tree whose root
// seat concealed nothing.
void SearchWorkerImpl::adopt_tree(const Decision& public_root) {
    std::unique_ptr<PublicNode> kept;
    const bool shareable = tree_seat_ == root_seat_ || !tree_private_;
    if (reuse_enabled() && tree_ && shareable && (selected_action_ || retains_whole_tree_)) {
        if (!selected_action_) {
            kept = extract_public(tree_, public_root);
        } else if (root_ && *selected_action_ < root_->edges.size()) {
            Successor* below = root_->edges[*selected_action_].successor;
            if (!below) below = find_successor(*tree_, root_->choices[*selected_action_]);
            if (below) kept = extract_below(*below, public_root);
        }
    }
    entry_pool().release(std::move(tree_));
    retains_whole_tree_ = false;
    selected_action_.reset();
    root_ = nullptr;
    if (!kept) {
        kept = std::make_unique<PublicNode>();
        kept->decision = public_root;
        // No earlier draw lives in a fresh tree, so its addresses restart as a new worker's.
        chance_address_base_ = 0;
        model_address_base_ = 0;
    }
    tree_ = std::move(kept);
    tree_seat_ = root_seat_;
    tree_private_ = !secrets_.empty();
}

bool SearchWorkerImpl::reuse_enabled() const {
    return std::visit([](const auto& value) { return value.reuse_tree; }, config());
}

double SearchWorkerImpl::puct_temperature() const {
    const auto& selection = std::get<PuctSearchConfig>(config()).move_selection;
    if (selection.opening && turn_ordinal_ < selection.opening->turns) {
        return selection.opening->temperature;
    }
    return selection.temperature;
}

// A zero-temperature, noise-free PUCT selection is the lowest-index maximum of raw root
// visits, which no later simulation can revise once the budget left is too small. A
// CLEANUP-allocation root selects by Q, which any later simulation can revise, and a
// proof verifying the selection may exclude the leader, exposing unsettled runners-up.
bool SearchWorkerImpl::selection_can_stop_early() const {
    if (use_ != SearchUse::SelectedAction || reuse_enabled() || cleanup_root_ || proof_config()) {
        return false;
    }
    const auto* puct = std::get_if<PuctSearchConfig>(&config());
    return puct && !puct->root_noise && puct_temperature() == 0.0;
}

// Decided when no other action, given every remaining simulation, can exceed the
// leader's visits or tie it from a lower canonical index. Early stop excludes reuse,
// CLEANUP allocation and proofs, so no credit, forced overshoot or exclusion enters it.
bool SearchWorkerImpl::selection_decided() const {
    if (!stops_when_decided_ || completed_ == 0) return false;
    const ChoiceEdges& edges = root_->edges;
    std::size_t leader = 0;
    for (std::size_t action = 1; action < edges.size(); ++action) {
        if (edges[action].visits > edges[leader].visits) leader = action;
    }
    const std::uint64_t remaining = budget() - completed_;
    for (std::size_t action = 0; action < edges.size(); ++action) {
        if (action == leader) continue;
        const std::uint64_t reachable = edges[action].visits + remaining + (action < leader ? 1 : 0);
        if (reachable > edges[leader].visits) return false;
    }
    return true;
}

void SearchWorkerImpl::require_complete() const {
    if (stage_ != Stage::Complete) throw std::logic_error("search invocation is not complete");
}

SearchResult SearchWorkerImpl::take_result() {
    require_complete();
    if (use_ != SearchUse::FullResult) {
        throw std::logic_error("a selected-action search returns no full result");
    }
    if (!result_) throw std::logic_error("search result already taken");
    auto result = std::move(*result_);
    result_.reset();
    return result;
}

const TurnChoice& SearchWorkerImpl::selected_choice() const {
    require_complete();
    return selected_choice_;
}

std::uint32_t SearchWorkerImpl::completed_simulations() const {
    require_complete();
    return completed_;
}

std::uint64_t SearchWorkerImpl::evaluations() const {
    require_complete();
    return evaluations_;
}

std::uint64_t SearchWorkerImpl::calls() const {
    require_complete();
    return calls_;
}

// A simulation's address among its population's draws: its ordinal, after every draw
// earlier open-ended invocations addressed in the current tree.
std::uint64_t SearchWorkerImpl::address(const Simulation& simulation) const {
    const std::uint64_t base =
        stop_ ? (simulation.model ? model_address_base_ : chance_address_base_) : 0;
    return base + simulation.ordinal;
}

// The draws of `simulation` under `key`: each population addresses its draws by its own
// simulation ordinal and one shared within-simulation draw ordinal.
DrawCursor SearchWorkerImpl::draws(Simulation& simulation, const std::uint64_t key) const {
    return DrawCursor{key, address(simulation), &simulation.draw_ordinal};
}

// The simulation's hidden world. A root simulation holds the root seat's own cards and
// draws every other concealed card from the root seat's belief; a model simulation draws
// every concealed card, the root seat's included, from the public belief, the root seat's
// joint identity stratified across model simulations.
void SearchWorkerImpl::draw_world(Simulation& simulation) const {
    if (simulation.model) {
        const double stride = static_cast<double>(address(simulation)) * kGoldenStride;
        const double quantile = std::fmod(stratum_offset_ + stride, 1.0);
        draw_public_world(
            tree_->decision, root_seat_, quantile, draws(simulation, keys_.public_belief),
            catalog_, simulation.world);
        return;
    }
    if (!others_conceal_) {
        simulation.world = secrets_;
        return;
    }
    draw_root_world(
        tree_->decision, secrets_, draws(simulation, keys_.belief), catalog_, simulation.world);
}

std::size_t SearchWorkerImpl::select(
    InfoEntry& entry, Simulation& simulation, std::optional<std::size_t>& forced) {
    if (entry.resolved) {
        forced.reset();
        return entry.resolved->action;
    }
    if (forced) {
        const std::size_t action = *forced;
        forced.reset();
        return action;
    }
    if (const auto* puct = std::get_if<PuctSearchConfig>(&config())) {
        if (&entry != root_) return select_puct(entry, *puct, nullptr);
        // Proven-losing choices out of play are never selected.
        const std::size_t action = select_puct(entry, *puct, &selection_priors_, root_mask());
        // Uniform CLEANUP priors replace the evaluator's rather than perturb them, so no
        // visit there is noise-attributed.
        if (puct->root_noise && !cleanup_root_ && action != select_puct(entry, *puct, nullptr, root_mask())) {
            simulation.noise_action = action;
        }
        return action;
    }
    return select_non_root_gumbel(
        entry, std::get<GumbelSearchConfig>(config()).improvement_scale, gumbel_scratch_);
}

// A draw from the world's deck among the owed tier's public unknown cards, uniform under
// the simulation's next chance draw.
std::uint16_t SearchWorkerImpl::draw_card(Simulation& simulation, const MainOutcome& outcome) {
    const auto deck = world_deck(outcome.outcome_card_ids, simulation.world);
    const std::size_t count = deck.size();
    const std::size_t index = std::min<std::size_t>(
        count - 1,
        static_cast<std::size_t>(
            static_cast<double>(count)
            * u01(draws(simulation, simulation.model ? keys_.model_chance : keys_.chance).next())));
    return deck[index];
}

// Whether an in-flight simulation of the round holds the `layer` entry of `type` at
// `node` as its pending leaf.
bool SearchWorkerImpl::expanding(
    const PublicNode& node, const SeatType& type, const Layer layer) const {
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        const std::optional<PendingLeaf>& leaf = simulations_[index].leaf;
        if (leaf && leaf->node == &node && leaf->type == type && leaf->layer == layer) return true;
    }
    return false;
}

// Whether an earlier simulation of the round awaits the deferred priors of an entry at
// `node`, of any type: everything below `node` is reached through it. Free while no
// priors are pending, as always under an evaluator that defers nothing.
bool SearchWorkerImpl::priming(const PublicNode& node) const {
    if (pending_priors_ == 0) return false;
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        const std::optional<PendingLeaf>& leaf = simulations_[index].leaf;
        if (leaf && leaf->need == EvaluationNeed::Policy && leaf->node == &node) return true;
    }
    return false;
}

// Whether the priors of `entry`, the `layer` entry of `type` at `node`, are installed;
// otherwise the simulation requests them and suspends at `node` until the round's next
// call supplies them. Nothing of the descent below `node` has happened yet, no draw
// included, so the resumed descent is the one it would have made had the priors been
// there.
bool SearchWorkerImpl::primed(
    InfoEntry& entry, PublicNode& node, Simulation& simulation, const SeatType& type,
    const Layer layer) {
    if (entry.has_priors()) return true;
    simulation.leaf = PendingLeaf{
        nullptr, &node, type, layer, observe(*entry.view, node.actor()),
        ViewKey(*entry.view), EvaluationNeed::Policy};
    ++pending_priors_;
    return false;
}

// Descends from the root to one unexpanded entry or terminal.
void SearchWorkerImpl::descend(Simulation& simulation) {
    draw_world(simulation);
    descend_from(simulation, tree_.get(), simulation.forced);
}

// Descends from `node`, with the simulation's world as it stands there, to one unexpanded
// entry or terminal. A root simulation writes the root seat's entries and every entry
// whose actor misses none of the root seat's own cards; an entry whose actor lacks one of
// them is hidden-sensitive, and the simulation only samples its actor's model policy
// there. A model simulation writes model entries. Each written step takes its edge in
// flight until the backup. The descent ends on a leaf awaiting evaluation, or with the
// outcome the simulation backs up when the round settles; an entry an earlier simulation
// of the round is expanding is not expanded twice: the simulation waits at its node and
// resumes here once the entry is installed. A descent that must select among an entry's
// choices before its deferred priors are in suspends there (`primed`), and a later one
// reaching that public node awaits it, whatever its type: the round's call installs the
// priors and the two resume in simulation order, so every simulation sees the same
// virtual visits as had the priors been there all along.
void SearchWorkerImpl::descend_from(
    Simulation& simulation, PublicNode* node, std::optional<std::size_t> forced) {
    simulation.waits = nullptr;
    while (true) {
        if (priming(*node)) {
            simulation.awaits_priors = node;
            return;
        }
        const std::uint8_t actor = node->actor();
        TypedEntries& typed = node->entries_of(seat_type(simulation.world, actor));
        const bool writes =
            simulation.model || actor == root_seat_ || !holds_fixed(simulation.world);
        Successor* successor = nullptr;
        if (writes) {
            const Layer layer = simulation.model ? Layer::Model : Layer::Root;
            InfoEntry* slot = activate(typed.at(layer), *node, typed.type);
            if (!slot) {
                if (expanding(*node, typed.type, layer)) {
                    simulation.waits = node;
                } else {
                    expand(*node, simulation, layer, false);
                }
                return;
            }
            InfoEntry& entry = *slot;
            if (!entry.resolved && !primed(entry, *node, simulation, typed.type, layer)) return;
            const std::size_t action = select(entry, simulation, forced);
            Edge& edge = entry.edges.materialize(action);
            simulation.path.push_back(PathStep{&entry, action});
            entry.edges.start(edge);
            // A proven resolution is exact past its choice.
            if (entry.resolved && entry.resolved->proven) {
                simulation.outcome = entry.resolved->utility;
                return;
            }
            if (!edge.successor) edge.successor = &successors_.successor(*node, entry.choices[action]);
            successor = edge.successor;
        } else {
            // Hidden-sensitive: the entry is only read, its writer's successor cache included.
            InfoEntry* const model = activate(typed.model, *node, typed.type);
            InfoEntry* const entry = model ? model : activate(typed.root, *node, typed.type);
            if (!entry) {
                if (expanding(*node, typed.type, Layer::Root)) {
                    simulation.waits = node;
                } else {
                    expand(*node, simulation, Layer::Root, false);
                }
                return;
            }
            if (!entry->resolved
                && !primed(*entry, *node, simulation, typed.type, model ? Layer::Model : Layer::Root)) {
                return;
            }
            const std::size_t action = entry->resolved
                ? entry->resolved->action
                : sample_model_policy(
                    *entry, model, draws(simulation, keys_.model_policy).next(), policy_scratch_);
            if (entry->resolved && entry->resolved->proven) {
                simulation.outcome = entry->resolved->utility;
                return;
            }
            successor = entry->edges[action].successor;
            if (!successor) successor = &successors_.successor(*node, entry->choices[action]);
        }
        if (successor->terminal) {
            simulation.outcome = to_utility(terminal_utilities(*successor->terminal));
            return;
        }
        const TurnChoice& choice = successor->choice;
        if (choice.phase == DecisionPhase::Main
            && choice.primary.family == PrimaryFamily::BuyReserved) {
            reveal(simulation.world, actor, *choice.primary.reserve_slot);
        }
        if (!successor->draw) {
            node = successor->next.get();
            continue;
        }
        const MainOutcome& outcome = *successor->draw;
        const std::uint16_t card = draw_card(simulation, outcome);
        if (outcome.draw->kind == DrawKind::Refill) {
            node = &successors_.refill(*successor, card);
        } else {
            simulation.world.push_back(
                HiddenCard{outcome.draw->owner, outcome.draw->slot, card, false});
            node = successor->next.get();
        }
    }
}

// Adds each written step's acting-seat component of `utility` to the edge it took and
// releases the step's virtual visit. A CLEANUP successor keeps the actor and a completed
// turn changes it; neither negates anything, since every seat reads its own component.
void SearchWorkerImpl::backup(Simulation& simulation, const Utility& utility) {
    for (std::size_t level = simulation.path.size(); level-- > 0;) {
        const PathStep& step = simulation.path[level];
        step.entry->edges.backup(step.action, utility[step.entry->actor()]);
    }
    simulation.path.clear();
}

}  // namespace cppsml::internal
