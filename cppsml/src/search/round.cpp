#include "worker_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

// Rounds of simulations: how much root work an invocation still owes, how many
// simulations a round starts and when model simulations run, and how a round suspends on
// its leaves and deferred priors, settles and closes; a simulation that waited on an entry
// another one was expanding carries over into the next round
// (docs/specs/search.md#leaf-batches).
namespace cppsml::internal {

// Installs the evaluations, then advances. The root, once evaluated, may still await its
// deferred priors. Below it, simulations that awaited deferred priors descend on within
// the round, and once no leaf awaits evaluation the round settles, every simulation
// backing up in simulation order, and the next round starts, with the simulations that
// waited on an entry one of them expanded resumed below it.
void SearchWorkerImpl::supply(const std::span<SearchEvaluation> evaluations) {
    if (pending_simulations_.empty()) {
        throw std::logic_error("search worker has no pending evaluation");
    }
    if (evaluations.size() != pending_simulations_.size()) {
        throw std::logic_error("evaluations do not match the pending leaves");
    }
    for (std::size_t index = 0; index < evaluations.size(); ++index) {
        Simulation& simulation = simulations_[pending_simulations_[index]];
        if (simulation.leaf->need == EvaluationNeed::Policy) {
            install_priors(simulation, std::move(evaluations[index]));
            continue;
        }
        const Utility& utility = install(simulation, std::move(evaluations[index]));
        if (stage_ != Stage::Root) simulation.outcome = utility;
    }
    pending_inputs_.clear();
    pending_simulations_.clear();
    pending_priors_ = 0;
    if (stage_ == Stage::Root) {
        if (!ready_root(simulations_.front())) {
            collect_pending();
            return;
        }
        root_ = std::get<Expanded>(tree_->entries_of(seat_type(secrets_, root_seat_)).root).get();
        start_algorithm();
        return;
    }
    resume_primed();
    advance();
}

// The in-flight simulations of one population: carried over from earlier rounds, so
// started but not completed. Their work is spent and their ordinals taken.
std::size_t SearchWorkerImpl::in_flight(const bool model) const {
    std::size_t count = 0;
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        count += simulations_[index].model == model ? 1 : 0;
    }
    return count;
}

// The simulations a PUCT round may still start: the leaf batch bounds the simulations in
// flight, carried ones included, so a batch never holds more leaves than the setting.
// At least one is free: the carried simulations waited on a leaf that has settled since.
std::size_t SearchWorkerImpl::round_room() const { return leaf_batch_ - simulation_count_; }

// The root simulations the invocation may still start, zero once it starts no more. A
// fixed-budget invocation owes its uncredited remainder, or, past it, the coverage a
// CLEANUP-allocation root still lacks: an uneven inherited allocation can leave a choice
// short of its minimum however many visits it credits; a decided selection owes nothing.
// An open-ended invocation owes its distance to the visit limit, or whatever its root still
// needs to produce a result, which is all a requested stop or a due limit lets it start.
// Simulations in flight are spent: they count as their edges' selection visits and never
// start again.
std::uint64_t SearchWorkerImpl::root_work() {
    if (!stop_) {
        if (selection_decided()) return 0;
        const std::uint64_t spent = std::uint64_t{completed_} + inherited_visits_ + in_flight(false);
        const std::uint64_t remaining = spent < budget() ? budget() - spent : 0;
        return std::max(remaining, cleanup_coverage_deficit());
    }
    if (stop_->requested() || limit_due_) return readiness_deficit();
    const std::uint64_t remaining = visit_headroom();
    if (limit_ && limit_->due(Progress(*this, remaining))) {
        limit_due_ = true;
        return readiness_deficit();
    }
    // Readiness can never owe more than one visit per root choice.
    return remaining >= root_->edges.size() ? remaining : std::max(remaining, readiness_deficit());
}

// The root visits an open-ended invocation may still add before its visit limit.
std::uint64_t SearchWorkerImpl::visit_headroom() const {
    // Includes inherited visits and outstanding descents that actually selected
    // a root edge. Neither a pending unselected path nor a model visit spends it.
    const std::uint64_t visits = root_->edges.selection_total();
    return visits < root_visit_limit_ ? root_visit_limit_ - visits : 0;
}

SearchWorkerImpl::Progress::Progress(const SearchWorkerImpl& worker, const std::uint64_t remaining)
    : worker_(worker) {
    simulations = worker.completed_;
    model_simulations = worker.model_completed_;
    evaluations = worker.evaluations_;
    calls = worker.calls_;
    in_flight = worker.in_flight(false);
    headroom = remaining;
    resolved = worker.root_->resolved.has_value();
    selects_by_visits =
        worker.is_puct() && !worker.cleanup_root_ && worker.puct_temperature() == 0.0;
}

RootStanding SearchWorkerImpl::Progress::standing(const double support) const {
    const ChoiceEdges& edges = worker_.root_->edges;
    RootStanding standing;
    std::optional<std::size_t> leader;
    for (std::size_t action = 0; action < edges.size(); ++action) {
        if (worker_.excluded(action)) continue;
        const std::uint64_t visits = edges[action].visits;
        if (!leader || visits > standing.leader_visits) {
            if (leader) standing.runner_up_visits = standing.leader_visits;
            leader = action;
            standing.leader_visits = visits;
        } else if (visits > standing.runner_up_visits) {
            standing.runner_up_visits = visits;
        }
    }
    if (!leader || standing.leader_visits == 0) return standing;
    const auto value = [&](const std::size_t action) {
        return edges[action].value_total / static_cast<double>(edges[action].visits);
    };
    const double leader_value = value(*leader);
    const double supported =
        std::max(4.0, support * static_cast<double>(standing.leader_visits));
    for (std::size_t action = 0; action < edges.size() && !standing.challenged; ++action) {
        if (action == *leader || worker_.excluded(action)) continue;
        standing.challenged = static_cast<double>(edges[action].visits) >= supported
            && value(action) > leader_value;
    }
    return standing;
}

// The root simulations the root still needs before it can produce a result: none when
// resolved; one visit per choice in play of a CLEANUP-allocation root, which selects by
// visited Q; one visit anywhere for any other PUCT root, which selects by its visits. A
// simulation in flight counts: it lands before the invocation ends.
std::uint64_t SearchWorkerImpl::readiness_deficit() const {
    if (root_->resolved) return 0;
    if (cleanup_root_) {
        std::uint64_t deficit = 0;
        for (std::size_t action = 0; action < root_->edges.size(); ++action) {
            if (!excluded(action) && root_->edges[action].selection_visits() == 0) ++deficit;
        }
        return deficit;
    }
    return root_->edges.selection_total() == 0 ? 1 : 0;
}

// How many of the `owed` root simulations run together. PUCT descends a leaf batch: up to
// `leaf_batch_` simulations in flight, the ones carried over from the last round included,
// each selecting under the virtual visits of the ones before it and all evaluated in one
// batch. A Gumbel round is the rest of a phase's current round,
// which gives each active root choice one forced simulation in canonical order, ending
// before any root simulation a further model simulation must precede: those simulations
// descend disjoint subtrees below distinct root edges, address their draws by their own
// ordinals, read model statistics no simulation of the round writes, and change nothing
// another one reads before the phase closes, so their result is the sequential one; only
// evaluator batching and per-worker memo hits can differ. Any other Gumbel simulation
// reads the statistics its predecessor backed up, so it runs alone.
std::size_t SearchWorkerImpl::round_size(const std::uint64_t owed) const {
    if (is_puct()) return static_cast<std::size_t>(std::min<std::uint64_t>(round_room(), owed));
    if (schedule_.exhaustive || schedule_.remainder) return 1;
    std::size_t count = schedule_.active.size() - schedule_.cursor;
    while (count > 1 && models_due(std::uint64_t{completed_} + count) != 0) --count;
    return count;
}

// The model simulations to run together before root simulation `root_simulation`
// (counting from one) may start. Model simulations run only while the root seat conceals a
// card, interleaved with the root simulations: before the `k`-th root simulation starts,
// `min(model_simulations, ceil(model_simulations * k / B))` have started, `B` being the
// invocation's root budget, and a fixed-budget invocation whose credited root simulations
// end early runs the rest afterwards, so only a selected-action early stop runs fewer than
// `model_simulations`. An open-ended invocation paces them by `simulation_budget`,
// uncapped. A PUCT worker paces by leaf batch windows of `leaf_batch_` consecutive root
// ordinals, the last window ending at the invocation's own bound on root simulations (a
// fixed budget, or an open-ended invocation's visit limit, which also keeps the count
// within its counter): before a window's first root simulation, the model simulations due
// before its last have started, at most a leaf batch of them per round. A Gumbel worker
// runs one model simulation at a time, before each root simulation it must precede. The
// schedule reads only ordinals, the batch size and that invocation parameter, never the
// concealed identities or the credit, coverage or readiness they shaped, so neither does
// any model statistic a root simulation reads.
std::size_t SearchWorkerImpl::models_due(const std::uint64_t root_simulation) const {
    if (secrets_.empty()) return 0;
    std::uint64_t through = root_simulation;
    if (is_puct()) {
        through = (root_simulation + leaf_batch_ - 1) / leaf_batch_ * leaf_batch_;
        through = std::min<std::uint64_t>(through, stop_ ? root_visit_limit_ : budget());
    }
    const std::uint64_t model =
        std::visit([](const auto& value) { return value.model_simulations; }, config());
    const std::uint64_t pace = stop_
        ? std::visit([](const auto& value) { return value.simulation_budget; }, config())
        : budget();
    const std::uint64_t due = (model * through + pace - 1) / pace;
    const std::uint64_t required = stop_ ? due : std::min(model, due);
    const std::uint64_t started = std::uint64_t{model_completed_} + in_flight(true);
    const std::uint64_t remaining = required > started ? required - started : 0;
    return static_cast<std::size_t>(std::min<std::uint64_t>(remaining, is_puct() ? round_room() : 1));
}

// Starts `count` simulations of a round after the ones in flight, keeping the vector's
// capacity. A simulation's ordinal is its population's count of started simulations, so
// the ordinals of one invocation are consecutive in start order.
Simulation& SearchWorkerImpl::start_simulations(const std::size_t count, const bool model) {
    const std::size_t first = simulation_count_;
    const std::uint64_t started = std::uint64_t{model ? model_completed_ : completed_} + in_flight(model);
    if (simulations_.size() < first + count) simulations_.resize(first + count);
    simulation_count_ = first + count;
    for (std::size_t index = 0; index < count; ++index) {
        Simulation& simulation = simulations_[first + index];
        simulation.path.clear();
        simulation.model = model;
        simulation.ordinal = started + index;
        simulation.draw_ordinal = 0;
        simulation.forced.reset();
        simulation.noise_action.reset();
        simulation.leaf.reset();
        simulation.waits = nullptr;
        simulation.awaits_priors = nullptr;
        simulation.outcome.reset();
        simulation.world.clear();
    }
    return simulations_[first];
}

// Discards the root simulation once the root entry is installed: it expanded the root
// itself, so it holds no path and backs up nothing.
void SearchWorkerImpl::drop_root_simulation() { simulation_count_ = 0; }

// Abandons the in-flight simulations, e.g. after a failed evaluation: their pending
// entries return to the pool and their paths release the virtual visits they hold, so a
// retained tree keeps only backed-up statistics.
void SearchWorkerImpl::discard_simulations() {
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        Simulation& simulation = simulations_[index];
        for (const PathStep& step : simulation.path) step.entry->edges.cancel(step.action);
        simulation.path.clear();
        if (simulation.leaf) entry_pool().release(std::move(simulation.leaf->entry));
        simulation.leaf.reset();
        simulation.waits = nullptr;
        simulation.awaits_priors = nullptr;
        simulation.outcome.reset();
    }
    simulation_count_ = 0;
    pending_inputs_.clear();
    pending_simulations_.clear();
    pending_priors_ = 0;
}

// Exposes the in-flight simulations' unevaluated leaves and deferred priors, in
// simulation order; a leaf the memo completed waits for the settlement that installs it.
bool SearchWorkerImpl::collect_pending() {
    pending_inputs_.clear();
    pending_simulations_.clear();
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        const std::optional<PendingLeaf>& leaf = simulations_[index].leaf;
        if (!leaf || !leaf->view) continue;
        pending_inputs_.push_back(SearchEvaluationInput{*leaf->view, leaf->target().choices, leaf->need});
        pending_simulations_.push_back(index);
    }
    if (pending_simulations_.empty()) return false;
    evaluations_ += pending_simulations_.size();
    ++calls_;
    return true;
}

// Settles the round, with no leaf awaiting evaluation: the entries the memo completed are
// installed and every simulation holding an outcome backs up, in simulation order, then
// the simulations waiting on an entry just installed resume below it. A resumed
// simulation carries over into the next round: it suspends on a leaf of its own, holds an
// outcome or waits again, and settles with that round, seen by its new simulations only
// as a virtual visit.
void SearchWorkerImpl::settle() {
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        Simulation& simulation = simulations_[index];
        if (simulation.leaf) {
            PendingLeaf& held = *simulation.leaf;
            EntrySlot& slot = held.node->entries_of(held.type).at(held.layer);
            if (held.entry->has_priors()) {
                slot = std::move(held.entry);
            } else {
                Frontier value;
                std::copy_n(held.entry->evaluator_utility.begin(), value.size(), value.begin());
                slot = value;
                entry_pool().release(std::move(held.entry));
            }
            simulation.leaf.reset();
        }
        if (!simulation.outcome) continue;
        backup(simulation, *simulation.outcome);
        simulation.outcome.reset();
    }
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        Simulation& simulation = simulations_[index];
        if (simulation.waits) descend_from(simulation, simulation.waits, std::nullopt);
    }
}

// Resumes, in simulation order, every simulation whose awaited priors the last call
// installed. Each descends on below that entry within the round, seen by the later ones
// as virtual visits, as if the priors had been there; it may suspend again, on a leaf or
// on deeper priors, which the round's next call supplies.
void SearchWorkerImpl::resume_primed() {
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        Simulation& simulation = simulations_[index];
        if (PublicNode* const node = simulation.awaits_priors) {
            simulation.awaits_priors = nullptr;
            descend_from(simulation, node, std::nullopt);
        }
    }
}

// Runs rounds until one suspends on unevaluated leaves or the invocation ends. Each turn
// of the loop settles the simulations whose evaluations arrived, closes them, and starts
// the next round beside the carried ones: the model simulations due before a round's
// root simulations run first, in rounds of their own. Once a fixed-budget invocation's
// root simulations are spent, its remaining model simulations run. A decided selection
// ends the invocation at once, abandoning the simulations still in flight (their
// evaluations could change nothing); an open-ended stop lets them settle first.
void SearchWorkerImpl::advance() {
    while (true) {
        if (collect_pending()) {
            stage_ = Stage::Leaf;
            return;
        }
        settle();
        close_settled();
        const std::uint64_t owed = root_work();
        if (owed == 0 && (stop_ || selection_decided())) {
            if (!stop_) discard_simulations();
            if (simulation_count_ == 0) break;
            continue;
        }
        const std::uint64_t next_root = std::uint64_t{completed_} + in_flight(false) + 1;
        const std::size_t models = models_due(owed != 0 ? next_root : budget());
        if (models != 0) {
            const std::size_t first = simulation_count_;
            start_simulations(models, true);
            for (std::size_t index = 0; index < models; ++index) descend(simulations_[first + index]);
        } else if (owed != 0) {
            const std::size_t first = simulation_count_;
            const std::size_t count = round_size(owed);
            start_simulations(count, false);
            for (std::size_t index = 0; index < count; ++index) {
                Simulation& simulation = simulations_[first + index];
                simulation.forced = is_puct()
                    ? next_cleanup_forced_action()
                    : std::optional<std::size_t>(next_forced_action());
                descend(simulation);
            }
        } else if (simulation_count_ == 0) {
            break;
        }
    }
    finalize();
}

// Counts the settled simulations in order and keeps the ones still in flight, in order,
// for the next round: the simulations that waited and resumed. A complete Gumbel phase
// then closes, halving ranks on statistics every simulation of the phase has backed up;
// its rounds never wait, so nothing is in flight by then.
void SearchWorkerImpl::close_settled() {
    bool root_closed = false;
    std::size_t kept = 0;
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        Simulation& simulation = simulations_[index];
        if (!simulation.path.empty() || simulation.leaf || simulation.waits
            || simulation.awaits_priors || simulation.outcome) {
            if (kept != index) std::swap(simulations_[kept], simulation);
            ++kept;
            continue;
        }
        if (simulation.model) {
            ++model_completed_;
            continue;
        }
        root_closed = true;
        if (simulation.noise_action) ++noise_visit_counts_[*simulation.noise_action];
        ++completed_;
        if (!is_puct()) ++schedule_.local[*simulation.forced];
    }
    simulation_count_ = kept;
    if (root_closed && !is_puct()) close_completed_phase();
}

}  // namespace cppsml::internal
