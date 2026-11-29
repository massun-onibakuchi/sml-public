#pragma once

#include "cppsml/actor/actor.hpp"
#include "splendor/action_tree.hpp"
#include "splendor/episode.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// Board play: actor-view features, detached search roots, display reports, and searches
// driven by a published actor or by an external evaluator such as a browser runtime.
namespace cppsml {

// One staged decision's `sml-eat-semantic-v5` row, flattened row-major for an external
// runtime (Python), with the pool table its batch carries.
struct TurnFeatures {
    std::vector<float> entity_tokens;                    // [27, 45]
    std::vector<std::uint8_t> entity_masks;              // [27]
    std::vector<std::uint8_t> unknown_cards;             // [90]
    std::vector<float> pool_card_tokens;                 // [90, 45]
    std::vector<float> decision_context;                 // [2]
    std::vector<float> candidate_action_tokens;          // [K, 9]
    std::vector<std::int64_t> entity_reference_indices;  // [K, 2]
    std::vector<std::uint8_t> eligible_nobles;           // [K, 3]
};

// A detached copy of the current decision as its actor sees it, with its legal choices and
// seeds: the owned copy outlives the episode so a search can run while the episode stays
// untouched. `observe_actor(root.decision)` is its search root.
struct TurnSearchRoot {
    Decision decision;
    std::vector<TurnChoice> choices;
    std::uint64_t decision_seed{};
    std::uint32_t turn_ordinal{};
};

// AI adapters consume the episode's native views and legal-choice buffers directly.
TurnFeatures turn_features(const TurnEpisode& episode, bool privileged = false);
std::vector<double> turn_exploration_law(
    const TurnEpisode& episode, const StageReference& reference);
TurnSearchRoot turn_search_root(const TurnEpisode& episode);

// One search over a detached root, reported for display: candidates in key order.
struct TurnSearchReport {
    std::size_t selected_index{};
    std::vector<std::uint64_t> visit_counts;
    std::vector<double> policy_target;
    std::vector<std::optional<double>> mean_action_values;
    float root_evaluator_value{};
    float root_value{};
    std::uint32_t completed_simulations{};
    bool reused_tree{};
};

// A board keeps this many of a report's most-visited candidates.
inline constexpr std::size_t kReportedCandidates = 8;

// `report` of a search of `root` for display, as JSON text: values in `seat`'s perspective
// (`seat_value`), aggregate root visits, and the most-visited candidates with their visits,
// policy target, mean value and choice text. A two-seat game's values are zero-sum, so the
// other seat's root values are negated.
std::string report_summary(
    const TurnSearchReport& report, const TurnSearchRoot& root, std::uint8_t seat, const Catalog& catalog);

// Aggregate root visits of a report.
std::uint64_t root_visits(const TurnSearchReport& report);

// A published actor searching staged decisions under one noise-free PUCT configuration
// with tree reuse, one open-ended search at a time: each search runs until its stop is
// requested or its limit, if any, is due (a model's own move passes its `TurnTimer`),
// keeps its tree, and the next one re-roots into it, whichever player's decision was
// searched. `leaf_batch` simulations descend per evaluator call (`SearchSession`).
class TurnSearchPlayer {
public:
    TurnSearchPlayer(
        const std::string& catalog_path,
        std::uint32_t max_game_plies,
        const ActorSource& actor,
        const std::string& runtime_library_path,
        const SearchConfig& search,
        std::uint32_t leaf_batch);
    ~TurnSearchPlayer();

    TurnSearchReport search(
        const TurnSearchRoot& root,
        const SearchStop& stop,
        std::uint32_t root_visit_limit,
        SearchLimit* limit = nullptr);

    // Evaluates `root` once, outside any search: the model's first evaluation builds its
    // session (a TensorRT engine takes many seconds), which a clocked match pays for
    // before its clock runs.
    void warm(const TurnSearchRoot& root);
    const Catalog& catalog() const noexcept { return catalog_; }

private:
    Catalog catalog_;
    std::shared_ptr<SearchEvaluator> evaluator_;
    std::unique_ptr<SearchSession> session_;
};

// Cooperative board search: each round yields native decision views for one evaluator.
// Supply its seat-indexed evaluations in pending order. Feed one model for the driver's
// lifetime: its tree and evaluation memo survive completed invocations. Stop requests
// still require pending leaves to be supplied until the root can produce a result.
class TurnSearchDriver {
public:
    TurnSearchDriver(
        const std::string& catalog_path,
        std::uint32_t max_game_plies,
        const SearchConfig& search,
        std::uint32_t leaf_batch,
        bool state_only_value = false);
    ~TurnSearchDriver();

    // `limit`, if any, must outlive the search.
    void begin(
        const TurnSearchRoot& root, std::uint32_t root_visit_limit, SearchLimit* limit = nullptr);
    // Ends the running search once its root can produce a result.
    void stop();
    // Whether leaves await evaluation; borrowed inputs stay valid until supply().
    bool running() const;
    std::span<const SearchEvaluationInput> pending() const;
    void supply(std::span<SearchEvaluation> evaluations);
    // The completed search; borrowed until the next begin().
    const TurnSearchReport& report() const;
    // The completed search's report for display (`report_summary`) of `seat`.
    std::string summary(std::uint8_t seat) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cppsml
