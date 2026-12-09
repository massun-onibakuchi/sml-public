#include "worker_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

// Rounds of simulations: owed root work, round sizing, model scheduling, suspend/settle/close
// (docs/specs/search.md#leaf-batches).
namespace cppsml::internal {

namespace {

void calibrate_world_outcome(
    Utility& utility, const State& state, std::uint8_t actor, const PuctSearchConfig& config) {
    const auto& calibration = config.world_leaf_calibration;
    if (!calibration || *calibration == WorldLeafCalibration{}) return;
    const double share = std::clamp((1.0 + utility[actor]) * 0.5, 1e-6, 1.0 - 1e-6);
    const double logit = std::log(share / (1.0 - share));
    double shift = calibration->bias;
    if (calibration->two_plus_bias != 0.0) {
        std::size_t concealed_others = 0;
        for (std::uint8_t seat = 0; seat < state.player_count; ++seat) {
            if (seat == actor) continue;
            for (const auto& reserve : state.players[seat].reserves) {
                if (reserve && reserve->concealed) ++concealed_others;
            }
        }
        if (concealed_others >= 2) shift += calibration->two_plus_bias;
    }
    if (calibration->progress_bias != 0.0) {
        std::uint16_t leader = 0;
        for (std::uint8_t seat = 0; seat < state.player_count; ++seat) {
            leader = std::max(leader, state.players[seat].prestige);
        }
        const double progress = std::min(
            1.0, static_cast<double>(leader) / static_cast<double>(kTargetPrestige));
        shift += calibration->progress_bias * progress;
    }
    // 2 sigmoid(x) - 1 = tanh(x/2); keep the two-seat evaluation zero-sum.
    static_assert(kPlayerCount == 2);
    utility[actor] = std::tanh(0.5 * std::fma(calibration->scale, logit, shift));
    utility[1 - actor] = -utility[actor];
}

}  // namespace

// Installs evaluations, then advances; settled simulations back up in simulation order.
void SearchWorkerImpl::supply(const std::span<SearchEvaluation> evaluations) {
    if (pending_simulations_.empty()) {
        throw std::logic_error("search worker has no pending evaluation");
    }
    if (evaluations.size() != pending_inputs_.size()) {
        throw std::logic_error("evaluations do not match the pending leaves");
    }
    std::size_t row = 0;
    for (const auto index : pending_simulations_) {
        Simulation& simulation = simulations_[index];
        if (simulation.leaf->actor_row) {
            install_actor_row(*simulation.leaf, std::move(evaluations[row++]));
        }
        if (!simulation.leaf->view) continue;  // world utility already in the memo
        if (simulation.leaf->need == EvaluationNeed::Policy) {
            install_priors(simulation, std::move(evaluations[row++]));
        } else {
            const Utility& utility = install(simulation, std::move(evaluations[row++]));
            if (stage_ != Stage::Root) simulation.outcome = utility;
        }
    }
    pending_inputs_.clear();
    pending_simulations_.clear();
    pending_priors_ = 0;
    if (stage_ == Stage::Root) {
        if (!ready_root(simulations_.front())) {
            collect_pending();
            return;
        }
        root_ = tree_->entry_at(seat_type(secrets_, root_seat_), Layer::Root).expanded();
        start_algorithm();
        return;
    }
    resume_primed();
    advance();
}

// Carried-over simulations: started, not completed; work spent and ordinals taken.
std::size_t SearchWorkerImpl::in_flight(const bool model) const {
    std::size_t count = 0;
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        count += simulations_[index].model == model ? 1 : 0;
    }
    return count;
}

// Leaf batch bounds in-flight simulations, carried included; always >= 1 free since carried
// ones waited on a now-settled leaf.
std::size_t SearchWorkerImpl::round_room() const { return leaf_batch_ - simulation_count_; }

// Root simulations still startable; zero once done. Fixed budget: uncredited remainder, then
// CLEANUP coverage still lacking (uneven inherited allocation can leave a choice short);
// decided selection owes nothing. Open-ended: distance to visit limit, or only readiness once
// stopped/due. In-flight simulations are spent.
std::uint64_t SearchWorkerImpl::root_work() {
    if (!stop_) {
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
    // Readiness owes at most one visit per root choice.
    return remaining >= root_->edges.size() ? remaining : std::max(remaining, readiness_deficit());
}

std::uint64_t SearchWorkerImpl::visit_headroom() const {
    // Includes inherited visits and in-flight descents that selected a root edge; model visits
    // excluded.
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

// None when resolved; one visit per in-play choice for a CLEANUP-allocation root (selects by
// Q); else one visit anywhere. In-flight simulations count.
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

// PUCT: up to `leaf_batch_` in flight, carried included, under virtual visits. Gumbel: the rest
// of a phase's forced round, stopping before a due model simulation; those descend disjoint
// subtrees and read nothing the round writes, so results equal sequential (only batching and
// memo hits differ). Other Gumbel simulations run alone.
std::size_t SearchWorkerImpl::round_size(const std::uint64_t owed) const {
    if (is_puct()) return static_cast<std::size_t>(std::min<std::uint64_t>(round_room(), owed));
    if (schedule_.exhaustive || schedule_.remainder) return 1;
    std::size_t count = schedule_.active.size() - schedule_.cursor;
    while (count > 1 && models_due(std::uint64_t{completed_} + count) != 0) --count;
    return count;
}

// Model simulations due before root simulation `root_simulation` (1-based); only while the root
// conceals a card. Before the k-th root simulation `min(M, ceil(M * k / B))` have started (B:
// root budget); fixed budgets ending early run the rest afterwards. Open-ended paces by
// `simulation_budget`, uncapped. PUCT paces per `leaf_batch_` window up to the invocation's
// root bound, at most a leaf batch per round; Gumbel one at a time. Reads only ordinals, batch
// size and that parameter, never concealed identities or credit/coverage/readiness.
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

// Keeps vector capacity. Ordinals are per-population start counts, consecutive in start order.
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

// The root simulation expanded the root itself: no path, no backup.
void SearchWorkerImpl::drop_root_simulation() { simulation_count_ = 0; }

// E.g. after a failed evaluation: pending entries return to the pool and virtual visits are
// released, so a retained tree keeps only backed-up statistics.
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

// In simulation order; memo-completed leaves wait for settlement.
bool SearchWorkerImpl::collect_pending() {
    pending_inputs_.clear();
    pending_simulations_.clear();
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        const std::optional<PendingLeaf>& leaf = simulations_[index].leaf;
        if (!leaf || (!leaf->view && !leaf->actor_row)) continue;
        if (leaf->actor_row) {
            pending_inputs_.push_back({*leaf->actor_row, leaf->entry->choices, EvaluationNeed::Utility});
        }
        if (leaf->view) pending_inputs_.push_back({*leaf->view, leaf->target().choices, leaf->need});
        pending_simulations_.push_back(index);
    }
    if (pending_simulations_.empty()) return false;
    evaluations_ += pending_inputs_.size();
    ++calls_;
    return true;
}

// Installs memo-completed entries, backs up outcomes in simulation order, then resumes waiters
// below new entries; resumed ones carry into the next round.
void SearchWorkerImpl::settle() {
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        Simulation& simulation = simulations_[index];
        if (simulation.leaf) {
            PendingLeaf& held = *simulation.leaf;
            EntrySlot& slot = held.node->entry_at(held.type, held.layer);
            // Calibrate only the backup, after either a world evaluation or a world memo hit;
            // the memo, frontier and any separately evaluated actor row keep raw utilities.
            if (held.world) {
                calibrate_world_outcome(
                    *simulation.outcome, held.entry->view->state, held.entry->actor(),
                    std::get<PuctSearchConfig>(config()));
            }
            Frontier value;
            std::copy_n(held.entry->evaluator_utility.begin(), value.size(), value.begin());
            if (held.entry->logits) {
                slot.set_policy_frontier(value, std::move(held.entry->logits));
            } else {
                slot.set_frontier(value);
            }
            entry_pool().release(std::move(held.entry));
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

// In simulation order; each descends as if the priors had been there and may suspend again.
void SearchWorkerImpl::resume_primed() {
    for (std::size_t index = 0; index < simulation_count_; ++index) {
        Simulation& simulation = simulations_[index];
        if (PublicNode* const node = simulation.awaits_priors) {
            simulation.awaits_priors = nullptr;
            descend_from(simulation, node, std::nullopt);
        }
    }
}

// A first revisit still suspends at its public node even with a prefetched actor row; resume
// the whole policy wave in simulation order as supply() would. Exposing priors during the
// original descent could reorder virtual visits between carried and new simulations.
bool SearchWorkerImpl::resume_cached_priors() {
    for (std::size_t i = 0; i < simulation_count_; ++i) {
        const auto& leaf = simulations_[i].leaf;
        if (!leaf || leaf->need != EvaluationNeed::Policy) continue;
        const auto* scored = memo_.find(leaf->key);
        if (!scored || !scored->logits) return false;
        leaf->target().logits = scored->logits;
    }
    for (std::size_t i = 0; i < simulation_count_; ++i) {
        auto& sim = simulations_[i];
        if (sim.leaf && sim.leaf->need == EvaluationNeed::Policy) finish_priors(sim);
    }
    pending_priors_ = 0;
    resume_primed();
    return true;
}

// Runs rounds until a suspend or the end. Due model simulations run first in their own rounds;
// leftover ones after a fixed budget. A decided selection abandons in-flight simulations; an
// open-ended stop lets them settle.
void SearchWorkerImpl::advance() {
    while (true) {
        if (pending_priors_ && !state_only_value_ && resume_cached_priors()) continue;
        if (collect_pending()) return;
        settle();
        close_settled();
        if (selection_decided()) {
            discard_simulations();
            break;
        }
        const std::uint64_t owed = root_work();
        if (owed == 0 && stop_) {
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

// Keeps in-flight (resumed) simulations in order. A complete Gumbel phase then halves ranks;
// its rounds never wait, so nothing is in flight.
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
