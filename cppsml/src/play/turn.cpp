#include "cppsml/play/turn.hpp"

#include "cppsml/common/public_state.hpp"
#include "cppsml/search/belief_tracker.hpp"
#include "cppsml/search/worker.hpp"

#include "splendor/json.hpp"
#include "splendor/play/render.hpp"

#include <algorithm>
#include <deque>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

namespace cppsml {

namespace {

TurnSearchReport report_of(SearchResult result, const TurnSearchRoot& root) {
    const auto selected = std::find(root.choices.begin(), root.choices.end(), result.selected_choice);
    if (selected == root.choices.end() || result.visit_counts.size() != root.choices.size()) {
        throw std::logic_error("a search's candidates are not its root's choices");
    }
    return TurnSearchReport{
        static_cast<std::size_t>(selected - root.choices.begin()),
        std::move(result.visit_counts), std::move(result.policy_target),
        std::move(result.mean_action_values), result.root_evaluator_value,
        result.root_value, result.completed_simulations, result.reused_tree,
    };
}

}  // namespace

TurnSearchRoot turn_search_root(const TurnEpisode& episode) {
    if (episode.is_terminal()) throw std::logic_error("a finished episode has no decision");
    const std::uint8_t actor = episode.current_player();
    TurnSearchRoot root{
        episode.view(actor).decision(),
        episode.legal_choices(),
        episode.decision_seed(),
        episode.game_ply(),
        {},
    };
    root.history.reserve(episode.decided());
    for (std::size_t index = 0; index < episode.decided(); ++index) {
        Decision decision = episode.decided_view(index, actor).decision();
        internal::conceal_all(decision.state);
        root.history.push_back({std::move(decision), episode.decided_choice(index)});
    }
    return root;
}

class TurnSearchDriver::Impl {
public:
    Impl(Catalog catalog, const std::uint32_t max_game_plies, const std::uint8_t seat,
         const SearchConfig& search, const std::optional<SearchBeliefConfig>& belief,
         const std::uint32_t leaf_batch, const bool state_only_value)
        : catalog_(std::move(catalog)),
          seat_(seat),
          belief_(belief),
          worker_(search, max_game_plies, catalog_, SearchUse::FullResult,
                  {.leaf_batch = leaf_batch, .state_only_value = state_only_value}) {
        if (belief_) tracker_.emplace(catalog_, max_game_plies, belief_->temperature, belief_->max_concealed);
    }

    void begin(
        const TurnSearchRoot& root, const std::uint32_t root_visit_limit,
        SearchLimit* const limit) {
        if (running()) throw std::logic_error("the previous search is still running");
        // The worker reads the stop until its invocation completes.
        stop_ = std::make_unique<SearchStop>();
        root_ = TurnSearchRoot{root.decision, root.choices, root.decision_seed, root.turn_ordinal, {}};
        root_visit_limit_ = root_visit_limit;
        limit_ = limit;
        reported_ = false;
        if (tracker_) queue_unfolded(root.history);
        advance();
    }

    void stop() const {
        if (stop_) stop_->request();
    }

    bool running() const { return !pending().empty(); }

    std::span<const SearchEvaluationInput> pending() const {
        if (!rows_.empty()) return rows_;
        return searching_ ? worker_.pending() : std::span<const SearchEvaluationInput>{};
    }

    void supply(const std::span<SearchEvaluation> evaluations) {
        if (rows_.empty()) {
            worker_.supply(evaluations);
            finish_if_ready();
            return;
        }
        tracker_->update(evaluations);
        rows_ = {};
        folded_.push_back(std::move(unfolded_.front()));
        unfolded_.pop_front();
        advance();
    }

    const TurnSearchReport& report() const {
        if (!reported_) throw std::logic_error("no completed search to report");
        return report_;
    }

    std::string summary(const std::uint8_t seat) const {
        return report_summary(report(), *root_, seat, catalog_);
    }

    const Catalog& catalog() const noexcept { return catalog_; }

private:
    // A history that does not extend the folded one (a reviewed position, another game) starts
    // the posterior again.
    void queue_unfolded(const std::vector<PublicChoice>& history) {
        if (history.size() < folded_.size()
            || !std::equal(folded_.begin(), folded_.end(), history.begin())) {
            tracker_->reset();
            folded_.clear();
        }
        unfolded_.assign(history.begin() + static_cast<std::ptrdiff_t>(folded_.size()), history.end());
    }

    // Folds other seats' choices until one needs evaluations, then searches. Policies the memo
    // holds are borrowed: the worker does not advance before the fold.
    void advance() {
        searching_ = false;
        while (!unfolded_.empty()) {
            const PublicChoice& step = unfolded_.front();
            if (step.decision.state.current_player != seat_) {
                rows_ = tracker_->observe(step.decision, step.choice, worker_);
                if (!rows_.empty()) return;
            }
            folded_.push_back(std::move(unfolded_.front()));
            unfolded_.pop_front();
        }
        if (tracker_) {
            worker_.set_belief(tracker_->belief(
                root_->decision, root_->decision.state.current_player, belief_->floor));
        }
        worker_.begin_open_ended(
            observe_actor(root_->decision), root_->decision_seed, root_->turn_ordinal, *stop_,
            root_visit_limit_, limit_);
        searching_ = true;
        finish_if_ready();
    }

    void finish_if_ready() {
        if (!worker_.pending().empty()) return;
        report_ = report_of(worker_.take_result(), *root_);
        searching_ = false;
        reported_ = true;
    }

    Catalog catalog_;
    std::uint8_t seat_;
    std::optional<SearchBeliefConfig> belief_;
    SearchWorker worker_;
    std::optional<BeliefTracker> tracker_;
    // The history folded so far, and the root's history beyond it.
    std::vector<PublicChoice> folded_;
    std::deque<PublicChoice> unfolded_;
    std::span<const SearchEvaluationInput> rows_;
    std::unique_ptr<SearchStop> stop_;
    std::optional<TurnSearchRoot> root_;
    std::uint32_t root_visit_limit_{};
    SearchLimit* limit_{};
    bool searching_{};
    bool reported_{};
    TurnSearchReport report_;
};

TurnSearchDriver::TurnSearchDriver(
    Catalog catalog,
    const std::uint32_t max_game_plies,
    const std::uint8_t seat,
    const SearchConfig& search,
    const std::optional<SearchBeliefConfig>& belief,
    const std::uint32_t leaf_batch, const bool state_only_value) {
    if (const ValidationResult result = validate_open_ended_search(search); !result) {
        throw std::invalid_argument("invalid play search: " + result.message);
    }
    if (belief) {
        if (const ValidationResult result = validate_search_belief(*belief); !result) {
            throw std::invalid_argument("invalid play belief: " + result.message);
        }
    }
    if (seat >= kPlayerCount) throw std::invalid_argument("search seat is out of range");
    impl_ = std::make_unique<Impl>(
        std::move(catalog), max_game_plies, seat, search, belief, leaf_batch, state_only_value);
}

TurnSearchDriver::~TurnSearchDriver() = default;

void TurnSearchDriver::begin(
    const TurnSearchRoot& root, const std::uint32_t root_visit_limit, SearchLimit* const limit) {
    impl_->begin(root, root_visit_limit, limit);
}

void TurnSearchDriver::stop() { impl_->stop(); }
bool TurnSearchDriver::running() const { return impl_->running(); }
std::span<const SearchEvaluationInput> TurnSearchDriver::pending() const { return impl_->pending(); }
void TurnSearchDriver::supply(const std::span<SearchEvaluation> evaluations) { impl_->supply(evaluations); }

const TurnSearchReport& TurnSearchDriver::report() const { return impl_->report(); }
std::string TurnSearchDriver::summary(const std::uint8_t seat) const { return impl_->summary(seat); }
const Catalog& TurnSearchDriver::catalog() const noexcept { return impl_->catalog(); }

std::uint64_t root_visits(const TurnSearchReport& report) {
    return std::accumulate(report.visit_counts.begin(), report.visit_counts.end(), std::uint64_t{0});
}

std::string report_summary(
    const TurnSearchReport& report, const TurnSearchRoot& root, const std::uint8_t seat,
    const Catalog& catalog) {
    using splendor::Json;
    const Decision& decision = root.decision;
    const double sign = decision.state.current_player == seat ? 1.0 : -1.0;
    std::vector<std::size_t> order(root.choices.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    // Most visited first; equal visits keep key order.
    std::stable_sort(order.begin(), order.end(), [&](const std::size_t left, const std::size_t right) {
        return report.visit_counts[left] > report.visit_counts[right];
    });
    Json candidates = Json::array();
    for (std::size_t rank = 0; rank < std::min(order.size(), kReportedCandidates); ++rank) {
        const std::size_t index = order[rank];
        const TurnChoice& choice = root.choices[index];
        const std::optional<double>& q = report.mean_action_values[index];
        candidates.push(Json(Json::Object{
            {"action_key", Json(choice_key(choice))},
            {"visits", Json(report.visit_counts[index])},
            {"policy", Json(report.policy_target[index])},
            {"q", q ? Json(*q) : Json()},
            {"seat_value", q ? Json(sign * *q) : Json()},
            {"text", Json(splendor::play::choice_text(choice, catalog, decision.state.noble_ids))},
        }));
    }
    return Json(Json::Object{
        {"selected_key", Json(choice_key(root.choices[report.selected_index]))},
        {"root_value", Json(static_cast<double>(report.root_value))},
        {"root_evaluator_value", Json(static_cast<double>(report.root_evaluator_value))},
        {"seat_value", Json(sign * report.root_value)},
        {"root_visits", Json(root_visits(report))},
        {"reused_tree", Json(report.reused_tree)},
        {"candidate_count", Json(static_cast<std::uint64_t>(root.choices.size()))},
        {"top_candidates", std::move(candidates)},
    }).dump();
}

}  // namespace cppsml
