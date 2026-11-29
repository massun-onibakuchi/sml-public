#include "worker_internal.hpp"

#include "cppsml/common/contracts.hpp"
#include "splendor/seed.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/game.hpp"
#include "draw_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

// The root seat's own entry: its exploration, allocation, selection, target and value.
namespace cppsml::internal {

// A fixed-budget PUCT invocation counts the root entry's inherited visits toward its
// budget, so a reused root runs only the simulations its predecessor left; Gumbel's
// sequential halving allocates the invocation's own simulations and takes no credit. The
// root's proofs come first: they may resolve it or exclude choices from play.
void SearchWorkerImpl::start_algorithm() {
    drop_root_simulation();
    prove_root();
    inherited_visits_ = 0;
    if (const auto* puct = std::get_if<PuctSearchConfig>(&config())) {
        inherited_visits_ = root_->edges.selection_total();  // no simulations in flight
        noise_visit_counts_.assign(root_->edges.size(), 0);
        if (cleanup_root_) {
            start_cleanup_allocation();
        } else {
            selection_priors_ = noisy_root_priors(*root_, *puct, decision_seed_);
        }
    } else {
        start_gumbel(std::get<GumbelSearchConfig>(config()));
    }
    advance();
}

// Uniform root priors with no Dirichlet draw, and the budget its K choices imply, which
// configuration validation bounds within uint32.
void SearchWorkerImpl::start_cleanup_allocation() {
    const std::uint64_t count = root_->edges.size();
    budget_ = static_cast<std::uint32_t>(
        cleanup_root_->minimum_visits * count + cleanup_root_->additional_simulations);
    selection_priors_.assign(count, 1.0 / static_cast<double>(count));
}

// The forced phase of an unresolved CLEANUP-allocation root visits the lowest-index
// least-visited choice below `minimum_visits` aggregate visits, so a fresh root visits its
// choices in canonical round robin and a reused root continues its inherited allocation.
// A leaf batch's in-flight simulations count, so a round covers distinct choices.
std::optional<std::size_t> SearchWorkerImpl::next_cleanup_forced_action() const {
    if (!cleanup_root_ || root_->resolved) return std::nullopt;
    std::optional<std::size_t> least;
    for (std::size_t action = 0; action < root_->edges.size(); ++action) {
        if (excluded(action)) continue;
        const std::uint64_t visits = root_->edges[action].selection_visits();
        if (visits < cleanup_root_->minimum_visits
            && (!least || visits < root_->edges[*least].selection_visits())) {
            least = action;
        }
    }
    return least;
}

// The forced simulations an unresolved CLEANUP-allocation root still owes its choices in
// play, which a fixed budget's credit never covers.
std::uint64_t SearchWorkerImpl::cleanup_coverage_deficit() const {
    if (!cleanup_root_ || root_->resolved) return 0;
    std::uint64_t deficit = 0;
    for (std::size_t action = 0; action < root_->edges.size(); ++action) {
        if (excluded(action)) continue;
        const std::uint64_t visits = root_->edges[action].selection_visits();
        if (visits < cleanup_root_->minimum_visits) deficit += cleanup_root_->minimum_visits - visits;
    }
    return deficit;
}

void SearchWorkerImpl::start_gumbel(const GumbelSearchConfig& config) {
    const std::size_t count = root_->edges.size();
    std::size_t eligible = count;
    for (std::size_t action = 0; action < count; ++action) eligible -= excluded(action) ? 1 : 0;
    // A resolved root considers only its resolved candidate; proven-losing choices are
    // never considered.
    const std::size_t considered = root_->resolved
        ? 1
        : std::min<std::size_t>({eligible, config.max_considered_candidates, config.simulation_budget});
    schedule_ = GumbelSchedule{};
    schedule_.z.resize(count);
    schedule_.local.assign(count, 0);
    std::vector<std::size_t> ranking(count);
    std::iota(ranking.begin(), ranking.end(), 0);
    const std::uint64_t key = derive64(decision_seed_, "gumbel");
    for (std::size_t action = 0; action < count; ++action) {
        const double uniform = u01(addressed_draw(key, 0, action));
        schedule_.z[action] = (*root_->logits)[action] - std::log(-std::log(uniform));
    }
    if (root_->resolved) {
        ranking = {root_->resolved->action};
    } else {
        std::erase_if(ranking, [&](const std::size_t action) { return excluded(action); });
        std::stable_sort(ranking.begin(), ranking.end(), [&](const auto left, const auto right) {
            return schedule_.z[left] > schedule_.z[right];
        });
        ranking.resize(considered);
    }
    schedule_.active = ranking;
    std::sort(schedule_.active.begin(), schedule_.active.end());
    for (std::size_t size = 1; size < considered; size *= 2) ++schedule_.phases;
    if (considered == 1) schedule_.phases = 0;
    if (schedule_.active.size() == 1) {
        schedule_.exhaustive = true;
        return;
    }
    begin_phase();
}

void SearchWorkerImpl::begin_phase() {
    const auto active = static_cast<std::uint32_t>(schedule_.active.size());
    schedule_.allocation = std::max<std::uint32_t>(1, budget() / (schedule_.phases * active));
    const std::uint64_t phase_total = static_cast<std::uint64_t>(schedule_.allocation) * active;
    if (phase_total > budget() - completed_) {
        schedule_.remainder = true;
        return;
    }
    schedule_.cursor = 0;
    schedule_.repetition = 0;
}

void SearchWorkerImpl::halve() {
    const std::vector<double> scores = halving_scores(
        *root_, schedule_.z, std::get<GumbelSearchConfig>(config()).improvement_scale, root_mask());
    std::stable_sort(
        schedule_.active.begin(), schedule_.active.end(), [&](const auto left, const auto right) {
            return scores[left] > scores[right];
        });
    schedule_.active.resize((schedule_.active.size() + 1) / 2);
    std::sort(schedule_.active.begin(), schedule_.active.end());
}

std::size_t SearchWorkerImpl::remainder_action() const {
    const std::vector<double> scores = halving_scores(
        *root_, schedule_.z, std::get<GumbelSearchConfig>(config()).improvement_scale, root_mask());
    std::uint32_t fewest = UINT32_MAX;
    for (const std::size_t action : schedule_.active) {
        fewest = std::min(fewest, schedule_.local[action]);
    }
    std::size_t best = schedule_.active.front();
    double best_score = -std::numeric_limits<double>::infinity();
    for (const std::size_t action : schedule_.active) {
        if (schedule_.local[action] != fewest) continue;
        if (scores[action] > best_score) {
            best = action;
            best_score = scores[action];
        }
    }
    return best;
}

std::size_t SearchWorkerImpl::next_forced_action() {
    if (schedule_.exhaustive) return schedule_.active.front();
    if (schedule_.remainder) return remainder_action();
    const std::size_t action = schedule_.active[schedule_.cursor];
    ++schedule_.cursor;
    if (schedule_.cursor == schedule_.active.size()) {
        schedule_.cursor = 0;
        ++schedule_.repetition;
    }
    return action;
}

// A complete allocation ends its phase. Halving happens here, once the phase's final
// backup has landed, so the retained set is ranked on the same statistics a synchronous
// implementation would see -- and so the last phase still halves when its allocation
// exactly spends the budget.
void SearchWorkerImpl::close_completed_phase() {
    if (schedule_.exhaustive || schedule_.remainder) return;
    if (schedule_.repetition != schedule_.allocation) return;
    halve();
    if (schedule_.active.size() == 1) {
        schedule_.exhaustive = true;
        return;
    }
    if (completed_ >= budget()) return;
    ++schedule_.phase;
    if (schedule_.phase >= schedule_.phases) {
        throw std::logic_error("Gumbel search did not spend its simulation budget");
    }
    begin_phase();
}

void SearchWorkerImpl::finalize() {
    // A resolved root's selection and value need no prior-weighted estimate, which a
    // resolved candidate with an underflowed prior would leave undefined.
    const std::size_t selected =
        root_->resolved ? root_->resolved->action : verify_selection(select_root_action());
    selected_choice_ = root_->choices[selected];
    if (use_ == SearchUse::FullResult) result_ = make_result(selected);
    selected_action_ = selected;
    stage_ = Stage::Complete;
    if (stop_) {
        chance_address_base_ += completed_;
        model_address_base_ += model_completed_;
        retains_whole_tree_ = true;
        selected_action_.reset();
        if (limit_) limit_->closed(Progress(*this, visit_headroom()));
        limit_ = nullptr;
        stop_ = nullptr;
    }
    if (!reuse_enabled()) {
        entry_pool().release(std::move(tree_));
        root_ = nullptr;
        selected_action_.reset();
    }
}

// An unresolved root's selection; a choice excluded as proven losing is never selected.
std::size_t SearchWorkerImpl::select_root_action() const {
    if (!cleanup_root_) return is_puct() ? select_puct_action() : select_gumbel_action();
    return greatest_index(visited_q(*root_, root_mask()));
}

// Should no eligible choice have a visit, the one the evaluator prefers (greatest logit)
// is selected.
std::size_t SearchWorkerImpl::select_puct_action() const {
    std::vector<std::uint64_t> counts = effective_puct_counts(*root_, noise_visit_counts_);
    if (excludes_losing_) {
        std::optional<std::size_t> preferred;
        bool visited = false;
        for (std::size_t action = 0; action < counts.size(); ++action) {
            if (excluded(action)) {
                counts[action] = 0;
                continue;
            }
            visited = visited || counts[action] != 0;
            if (!preferred || (*root_->logits)[action] > (*root_->logits)[*preferred]) preferred = action;
        }
        if (!visited) return *preferred;
    }
    const double temperature = puct_temperature();
    const std::vector<double> distribution = tempered_counts(counts, temperature);
    if (temperature == 0.0) return greatest_index(distribution);
    return sample_categorical(distribution, derive64(decision_seed_, "visit-selection"));
}

// The greatest halving score among active choices tied for most invocation-local visits;
// with every active choice excluded, the greatest halving score among the rest.
std::size_t SearchWorkerImpl::select_gumbel_action() const {
    const std::vector<double> scores = halving_scores(
        *root_, schedule_.z, std::get<GumbelSearchConfig>(config()).improvement_scale, root_mask());
    std::optional<std::uint32_t> greatest_visits;
    for (const std::size_t action : schedule_.active) {
        if (excluded(action)) continue;
        greatest_visits = std::max(greatest_visits.value_or(0), schedule_.local[action]);
    }
    std::optional<std::size_t> selected;
    for (std::size_t action = 0; action < root_->edges.size(); ++action) {
        if (excluded(action)) continue;
        const bool active =
            std::binary_search(schedule_.active.begin(), schedule_.active.end(), action);
        if (greatest_visits && (!active || schedule_.local[action] != *greatest_visits)) continue;
        if (!selected || scores[action] > scores[*selected]) selected = action;
    }
    return *selected;
}

// A resolved root's target marks every candidate attaining its exact value, which
// `policy_distribution` spreads evenly: each is optimal, the completed-Q transform would
// otherwise credit every unvisited candidate with that value, and a canonical favourite
// would teach an arbitrary order. A proven root teaches its certified choice, the one win
// its proof establishes. An unresolved PUCT root teaches every root visit, noise-attributed
// ones included; effective counts govern only behavior and the value. Excluded
// proven-losing choices get no mass.
std::vector<double> SearchWorkerImpl::root_target() const {
    if (root_->resolved) {
        std::vector<double> target(root_->edges.size());
        if (root_->resolved->proven) {
            target[root_->resolved->action] = 1.0;
            return target;
        }
        const std::uint8_t actor = root_->actor();
        const double exact = root_->resolved_value();
        for (std::size_t action = 0; action < target.size(); ++action) {
            const std::optional<Utility> outcome = immediate_outcome(*root_, action);
            if (outcome && (*outcome)[actor] == exact) target[action] = 1.0;
        }
        return target;
    }
    std::vector<double> target;
    if (cleanup_root_) return cleanup_target(*root_, root_mask());
    if (!is_puct()) {
        improved_policy(
            *root_, std::get<GumbelSearchConfig>(config()).improvement_scale, target, root_mask());
        return target;
    }
    std::vector<std::uint64_t> visits;
    visits.reserve(root_->edges.size());
    for (std::size_t action = 0; action < root_->edges.size(); ++action) {
        visits.push_back(excluded(action) ? 0 : root_->edges[action].visits);
    }
    // Excluded choices may hold every visit: the remaining choices then share the target.
    if (std::all_of(visits.begin(), visits.end(), [](const std::uint64_t count) { return count == 0; })) {
        for (std::size_t action = 0; action < visits.size(); ++action) {
            target.push_back(excluded(action) ? 0.0 : 1.0);
        }
        return target;
    }
    return normalized_counts(visits);
}

SearchResult SearchWorkerImpl::make_result(const std::size_t selected) const {
    SearchResult result;
    result.algorithm_contract = is_puct() ? std::string(kPuctContract) : std::string(kGumbelContract);
    result.policy_target = policy_distribution(root_target());
    result.selected_choice = root_->choices[selected];
    result.completed_simulations = completed_;
    result.model_simulations = model_completed_;
    result.reused_tree = reused_;
    result.resolved = root_->resolved.has_value();
    result.root_evaluator_value = root_->evaluator_value;
    result.root_priors.assign(root_->priors.begin(), root_->priors.end());
    result.candidate_keys.reserve(root_->edges.size());
    result.visit_counts.reserve(root_->edges.size());
    result.noise_visit_counts.reserve(root_->edges.size());
    result.mean_action_values.reserve(root_->edges.size());
    for (std::size_t action = 0; action < root_->edges.size(); ++action) {
        const Edge& edge = root_->edges[action];
        result.candidate_keys.push_back(choice_key(root_->choices[action]));
        result.visit_counts.push_back(edge.visits);
        result.noise_visit_counts.push_back(is_puct() ? noise_visit_counts_[action] : 0);
        result.mean_action_values.push_back(
            edge.visits == 0 ? std::nullopt : std::optional<double>(edge.value_total / edge.visits));
    }
    result.proven_losing = losing_;
    if (root_->resolved) {
        result.root_value = static_cast<float>(root_->resolved_value());
    } else if (cleanup_root_) {
        const std::vector<double> q = visited_q(*root_, root_mask());
        double value = 0.0;
        for (std::size_t action = 0; action < q.size(); ++action) {
            if (!excluded(action)) value += result.policy_target[action] * q[action];
        }
        result.root_value = static_cast<float>(value);
    } else if (is_puct()) {
        const std::vector<std::uint64_t> counts = effective_puct_counts(*root_, noise_visit_counts_);
        double value = 0.0;
        std::uint64_t total = 0;
        for (std::size_t action = 0; action < root_->edges.size(); ++action) {
            if (counts[action] == 0 || excluded(action)) continue;
            value += static_cast<double>(counts[action]) * root_->edges[action].value_total
                / root_->edges[action].visits;
            total += counts[action];
        }
        // Excluded choices may hold every visit; the evaluator then values the root.
        result.root_value = total == 0 ? root_->evaluator_value
                                       : static_cast<float>(value / static_cast<double>(total));
    } else {
        std::vector<double> q;
        completed_q(*root_, q, root_mask());
        double value = 0.0;
        for (std::size_t action = 0; action < q.size(); ++action) {
            value += result.policy_target[action] * q[action];
        }
        result.root_value = static_cast<float>(value);
    }
    return result;
}

}  // namespace cppsml::internal
