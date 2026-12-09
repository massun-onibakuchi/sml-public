#include "cppsml/search/search.hpp"

#include "cppsml/common/task_pool.hpp"
#include "cppsml/dfpn/proof.hpp"
#include "cppsml/search/worker.hpp"

#include "worker_internal.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace cppsml {
namespace {

ValidationResult invalid(std::string message) {
    return ValidationResult{false, std::move(message)};
}

bool finite_positive(const double value) {
    return std::isfinite(value) && value > 0.0;
}

}  // namespace

// The horizon limit is the solver's; budgets are uint32 by construction.
ValidationResult validate_proof_config(const std::optional<SearchProofConfig>& proof) {
    if (!proof) return ValidationResult{true, {}};
    if (proof->root_node_budget == 0) return invalid("proof root_node_budget must be positive");
    if (const ValidationResult result = validate_sure_win_query(
            SureWinQuery{proof->horizon_turns, proof->root_node_budget});
        !result) {
        return invalid("proof " + result.message);
    }
    if (proof->entry_node_budget > proof->root_node_budget) {
        return invalid("proof entry_node_budget must not exceed root_node_budget");
    }
    return ValidationResult{true, {}};
}

ValidationResult validate_search_config(const SearchConfig& config) {
    if (const auto* puct = std::get_if<PuctSearchConfig>(&config)) {
        if (puct->simulation_budget == 0) return invalid("simulation_budget must be positive");
        if (!finite_positive(puct->c_puct)) return invalid("c_puct must be finite and positive");
        if (!finite_positive(puct->prior_temperature)) {
            return invalid("prior_temperature must be finite and positive");
        }
        if (puct->prior_opening
            && (puct->prior_opening->before_game_ply == 0
                || !finite_positive(puct->prior_opening->temperature))) {
            return invalid("prior_opening requires a positive cutoff and temperature");
        }
        if (const auto& calibration = puct->world_leaf_calibration) {
            if (puct->world_leaves == WorldLeaves::None) {
                return invalid("world_leaf_calibration requires world_leaves");
            }
            if (!std::isfinite(calibration->scale) || !std::isfinite(calibration->bias)
                || !std::isfinite(calibration->two_plus_bias)
                || !std::isfinite(calibration->progress_bias)) {
                return invalid("world_leaf_calibration requires finite coefficients");
            }
        }
        if (!std::isfinite(puct->fpu_reduction)) return invalid("fpu_reduction must be finite");
        if (!std::isfinite(puct->move_selection.temperature)
            || puct->move_selection.temperature < 0.0) {
            return invalid("move-selection temperature must be finite and non-negative");
        }
        if (puct->move_selection.opening
            && (puct->move_selection.opening->turns == 0
                || !finite_positive(puct->move_selection.opening->temperature))) {
            return invalid("opening move selection is invalid");
        }
        if (puct->root_noise
            && (!finite_positive(puct->root_noise->alpha)
                || !std::isfinite(puct->root_noise->epsilon)
                || puct->root_noise->epsilon <= 0.0
                || puct->root_noise->epsilon > 1.0)) {
            return invalid("root noise parameters are invalid");
        }
        if (puct->cleanup && puct->cleanup->minimum_visits == 0) {
            return invalid("cleanup minimum_visits must be positive");
        }
        // At most `uint16` choices, so this fits a uint32 budget.
        if (puct->cleanup
            && std::uint64_t{puct->cleanup->minimum_visits}
                        * std::numeric_limits<std::uint16_t>::max()
                    + puct->cleanup->additional_simulations
                > std::numeric_limits<std::uint32_t>::max()) {
            return invalid("cleanup allocation must fit a uint32 simulation budget");
        }
        return validate_proof_config(puct->proof);
    }
    const auto& gumbel = std::get<GumbelSearchConfig>(config);
    if (gumbel.simulation_budget == 0) return invalid("simulation_budget must be positive");
    if (!finite_positive(gumbel.improvement_scale)) {
        return invalid("improvement_scale must be finite and positive");
    }
    if (gumbel.max_considered_candidates == 0) {
        return invalid("max_considered_candidates must be positive");
    }
    return validate_proof_config(gumbel.proof);
}

ValidationResult validate_open_ended_search(const SearchConfig& config) {
    if (const ValidationResult result = validate_search_config(config); !result) return result;
    const auto* puct = std::get_if<PuctSearchConfig>(&config);
    if (!puct || puct->root_noise || !puct->reuse_tree) {
        return invalid("an open-ended search needs noise-free PUCT with tree reuse");
    }
    // Keeps the model count within the root count for any open-ended length.
    if (puct->model_simulations > puct->simulation_budget) {
        return invalid("an open-ended search runs at most one model simulation per root simulation");
    }
    return ValidationResult{true, {}};
}

SearchWorker::SearchWorker(
    SearchConfig config,
    const std::uint32_t max_game_plies,
    Catalog catalog,
    const SearchUse use,
    SearchWorkerOptions options)
    : impl_(std::make_unique<internal::SearchWorkerImpl>(
          std::move(config), max_game_plies, std::move(catalog), use, std::move(options))) {}

SearchWorker::~SearchWorker() = default;
SearchWorker::SearchWorker(SearchWorker&&) noexcept = default;
SearchWorker& SearchWorker::operator=(SearchWorker&&) noexcept = default;

void SearchWorker::begin(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal) {
    impl_->begin(root, decision_seed, turn_ordinal);
}

void SearchWorker::begin_fast(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal) {
    impl_->begin_fast(root, decision_seed, turn_ordinal);
}

void SearchWorker::begin_open_ended(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal,
    const SearchStop& stop,
    const std::uint32_t root_visit_limit,
    SearchLimit* const limit) {
    impl_->begin_open_ended(root, decision_seed, turn_ordinal, stop, root_visit_limit, limit);
}

void SearchWorker::set_belief(std::vector<ConcealedBelief> belief) {
    impl_->set_belief(std::move(belief));
}

std::span<const SearchEvaluationInput> SearchWorker::pending() const {
    return impl_->pending();
}

std::span<const float> SearchWorker::recalled_policy(const PlayerView& view) const {
    return impl_->recalled_policy(view);
}

void SearchWorker::supply(const std::span<SearchEvaluation> evaluations) {
    impl_->supply(evaluations);
}

bool SearchWorker::complete() const { return impl_->complete(); }

SearchResult SearchWorker::take_result() { return impl_->take_result(); }

const TurnChoice& SearchWorker::selected_choice() const { return impl_->selected_choice(); }

std::uint32_t SearchWorker::completed_simulations() const {
    return impl_->completed_simulations();
}

std::uint64_t SearchWorker::evaluations() const { return impl_->evaluations(); }

std::uint64_t SearchWorker::calls() const { return impl_->calls(); }

SearchEvaluationBatch::SearchEvaluationBatch(const std::size_t capacity) {
    workers_.reserve(capacity);
    offsets_.reserve(capacity);
    inputs_.reserve(capacity);
}

void SearchEvaluationBatch::add_pending(SearchWorker& worker) {
    const std::span<const SearchEvaluationInput> pending = worker.pending();
    if (pending.empty()) return;
    workers_.push_back(&worker);
    offsets_.push_back(add(pending));
}

std::size_t SearchEvaluationBatch::add(const std::span<const SearchEvaluationInput> inputs) {
    const auto begin = inputs_.size();
    for (const auto& input : inputs) inputs_.push_back(input);
    return begin;
}

bool SearchEvaluationBatch::empty() const { return inputs_.empty(); }

void SearchEvaluationBatch::evaluate(SearchEvaluator& evaluator, TaskPool* pool) {
    if (empty()) return;
    supply(request(evaluator), pool);
}

std::vector<SearchEvaluation> SearchEvaluationBatch::request(SearchEvaluator& evaluator) const {
    std::vector<SearchEvaluation> evaluations = evaluator.evaluate(inputs_);
    if (evaluations.size() != inputs_.size()) {
        throw std::runtime_error("evaluator returned an invalid batch size");
    }
    return evaluations;
}

void SearchEvaluationBatch::supply(std::vector<SearchEvaluation> evaluations, TaskPool* pool) {
    if (evaluations.size() != inputs_.size()) {
        throw std::logic_error("evaluations do not match the pending batch");
    }
    const auto install = [&](const std::size_t worker) {
        workers_[worker]->supply(std::span<SearchEvaluation>(evaluations).subspan(
            offsets_[worker], workers_[worker]->pending().size()));
    };
    if (pool) {
        pool->for_each(workers_.size(), install);
    } else {
        for (std::size_t worker = 0; worker < workers_.size(); ++worker) install(worker);
    }
    workers_.clear();
    offsets_.clear();
    inputs_.clear();
}

class SearchSession::Impl {
public:
    Impl(
        SearchConfig config,
        std::shared_ptr<SearchEvaluator> evaluator,
        const std::uint32_t max_game_plies,
        Catalog catalog,
        const std::uint32_t leaf_batch)
        : evaluator_(std::move(evaluator)),
          worker_(std::move(config), max_game_plies, std::move(catalog),
                  SearchUse::FullResult, {.leaf_batch = leaf_batch,
                    .state_only_value = evaluator_ && evaluator_->state_only_value()}) {
        if (!evaluator_) throw std::invalid_argument("search evaluator is null");
        evaluator_identity_ = evaluator_->identity();
        if (evaluator_identity_.empty()) {
            throw std::invalid_argument("search evaluator identity is empty");
        }
    }

    SearchResult run(
        const PlayerView& root,
        const std::uint64_t decision_seed,
        const std::uint32_t turn_ordinal) {
        require_evaluator();
        worker_.begin(root, decision_seed, turn_ordinal);
        return drive();
    }

    SearchResult run_open_ended(
        const PlayerView& root,
        const std::uint64_t decision_seed,
        const std::uint32_t turn_ordinal,
        const SearchStop& stop,
        const std::uint32_t root_visit_limit,
        SearchLimit* const limit) {
        require_evaluator();
        worker_.begin_open_ended(
            root, decision_seed, turn_ordinal, stop, root_visit_limit, limit);
        return drive();
    }

private:
    void require_evaluator() const {
        if (evaluator_->identity() != evaluator_identity_) {
            throw std::invalid_argument("search evaluator identity changed");
        }
    }

    SearchResult drive() {
        while (!worker_.pending().empty()) {
            const std::span<const SearchEvaluationInput> inputs = worker_.pending();
            std::vector<SearchEvaluation> evaluations = evaluator_->evaluate(inputs);
            if (evaluations.size() != inputs.size()) {
                throw std::invalid_argument("evaluator returned an invalid batch size");
            }
            worker_.supply(evaluations);
        }
        return worker_.take_result();
    }

    std::shared_ptr<SearchEvaluator> evaluator_;
    std::string evaluator_identity_;
    SearchWorker worker_;
};

SearchSession::SearchSession(
    SearchConfig config,
    std::shared_ptr<SearchEvaluator> evaluator,
    const std::uint32_t max_game_plies,
    Catalog catalog,
    const std::uint32_t leaf_batch)
    : impl_(std::make_unique<Impl>(
          std::move(config), std::move(evaluator), max_game_plies, std::move(catalog),
          leaf_batch)) {}

SearchSession::~SearchSession() = default;
SearchSession::SearchSession(SearchSession&&) noexcept = default;
SearchSession& SearchSession::operator=(SearchSession&&) noexcept = default;

SearchResult SearchSession::run(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal) {
    if (!impl_) throw std::logic_error("search session was moved from");
    return impl_->run(root, decision_seed, turn_ordinal);
}

SearchResult SearchSession::run_open_ended(
    const PlayerView& root,
    const std::uint64_t decision_seed,
    const std::uint32_t turn_ordinal,
    const SearchStop& stop,
    const std::uint32_t root_visit_limit,
    SearchLimit* const limit) {
    if (!impl_) throw std::logic_error("search session was moved from");
    return impl_->run_open_ended(
        root, decision_seed, turn_ordinal, stop, root_visit_limit, limit);
}

}  // namespace cppsml
