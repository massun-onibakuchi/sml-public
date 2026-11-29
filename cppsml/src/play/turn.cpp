#include "cppsml/play/turn.hpp"

#include "cppsml/eat/features.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/search/worker.hpp"
#include "turn_report_internal.hpp"

#include "splendor/play/json.hpp"
#include "splendor/play/render.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <span>
#include <stdexcept>

namespace cppsml {

namespace {

TurnFeatures flatten(const EatFeatureRow& row, const std::size_t candidates, const Catalog& catalog) {
    TurnFeatures features;
    for (std::size_t entity = 0; entity < kEatEntityCount; ++entity) {
        features.entity_tokens.insert(
            features.entity_tokens.end(),
            row.entity_tokens[entity].begin(), row.entity_tokens[entity].end());
        features.entity_masks.push_back(row.entity_masks[entity] ? 1 : 0);
    }
    features.unknown_cards.assign(row.unknown_cards.begin(), row.unknown_cards.end());
    for (const auto& card : eat_pool_card_tokens(catalog)) {
        features.pool_card_tokens.insert(features.pool_card_tokens.end(), card.begin(), card.end());
    }
    features.decision_context.assign(row.decision_context.begin(), row.decision_context.end());
    for (std::size_t index = 0; index < candidates; ++index) {
        const auto& tokens = row.candidate_action_tokens[index];
        const auto& references = row.entity_reference_indices[index];
        features.candidate_action_tokens.insert(
            features.candidate_action_tokens.end(), tokens.begin(), tokens.end());
        features.entity_reference_indices.insert(
            features.entity_reference_indices.end(), references.begin(), references.end());
        for (const bool eligible : row.eligible_nobles[index]) {
            features.eligible_nobles.push_back(eligible ? 1 : 0);
        }
    }
    return features;
}

}  // namespace

TurnFeatures turn_features(const TurnEpisode& episode, const bool privileged) {
    if (episode.is_terminal()) throw std::logic_error("a finished episode has no decision");
    EatFeatureRow row;
    const PlayerView view = privileged ? reveal(episode.world())
                                      : episode.view(episode.current_player());
    extract_eat_features(
        view, episode.legal_choices(), episode.max_game_plies(), episode.catalog(), row);
    return flatten(row, episode.legal_choices().size(), episode.catalog());
}

std::vector<double> turn_exploration_law(
    const TurnEpisode& episode, const StageReference& reference) {
    if (episode.is_terminal()) throw std::logic_error("a finished episode has no decision");
    return cppsml::exploration_law(splendor::action_tree(episode.legal_choices()), reference);
}

TurnSearchRoot turn_search_root(const TurnEpisode& episode) {
    if (episode.is_terminal()) throw std::logic_error("a finished episode has no decision");
    return TurnSearchRoot{
        episode.view(episode.current_player()).decision(),
        episode.legal_choices(),
        episode.decision_seed(),
        episode.game_ply(),
    };
}

class TurnSearchDriver::Impl {
public:
    Impl(const std::string& catalog_path, const std::uint32_t max_game_plies,
         const SearchConfig& search, const std::uint32_t leaf_batch, const bool state_only_value)
        : catalog_(Catalog::load(catalog_path)),
          worker_(search, max_game_plies, catalog_, SearchUse::FullResult,
                  {.leaf_batch = leaf_batch, .state_only_value = state_only_value}) {}

    void begin(
        const TurnSearchRoot& root, const std::uint32_t root_visit_limit,
        SearchLimit* const limit) {
        if (running()) throw std::logic_error("the previous search is still running");
        // A fresh stop per search: the worker reads it until its invocation completes.
        stop_ = std::make_unique<SearchStop>();
        root_ = root;
        worker_.begin_open_ended(
            observe_actor(root.decision), root.decision_seed, root.turn_ordinal, *stop_,
            root_visit_limit, limit);
        finish_if_ready();
    }

    void stop() const {
        if (stop_) stop_->request();
    }

    bool running() const { return !worker_.pending().empty(); }
    std::span<const SearchEvaluationInput> pending() const { return worker_.pending(); }

    void supply(const std::span<SearchEvaluation> evaluations) {
        worker_.supply(evaluations);
        finish_if_ready();
    }

    const TurnSearchReport& report() const {
        if (running() || !stop_) throw std::logic_error("no completed search to report");
        return report_;
    }

    std::string summary(const std::uint8_t seat) const {
        return report_summary(report(), *root_, seat, catalog_);
    }

private:
    void finish_if_ready() {
        if (!running()) report_ = play_internal::report_of(worker_.take_result(), *root_);
    }

    Catalog catalog_;
    SearchWorker worker_;
    std::unique_ptr<SearchStop> stop_;
    std::optional<TurnSearchRoot> root_;
    TurnSearchReport report_;
};

TurnSearchDriver::TurnSearchDriver(
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const SearchConfig& search,
    const std::uint32_t leaf_batch, const bool state_only_value) {
    play_internal::require_valid(search);
    impl_ = std::make_unique<Impl>(catalog_path, max_game_plies, search, leaf_batch, state_only_value);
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

std::uint64_t root_visits(const TurnSearchReport& report) {
    return std::accumulate(report.visit_counts.begin(), report.visit_counts.end(), std::uint64_t{0});
}

std::string report_summary(
    const TurnSearchReport& report, const TurnSearchRoot& root, const std::uint8_t seat,
    const Catalog& catalog) {
    using splendor::play::Json;
    const Decision& decision = root.decision;
    // Two seats are zero-sum: the other seat's root value is the negation of this one's.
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
