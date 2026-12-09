#pragma once

#include "splendor/episode.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cppsml {

// A decision before the root as every seat knows it (every concealed reserve hidden) and the
// choice its actor made there: the public history a belief folds.
struct PublicChoice {
    Decision decision;
    TurnChoice choice;
    bool operator==(const PublicChoice&) const = default;
};

// Owned copy of the current decision (actor view, choices, seeds) and the game's public history
// before it, so a search can run while the episode stays untouched.
struct TurnSearchRoot {
    Decision decision;
    std::vector<TurnChoice> choices;
    std::uint64_t decision_seed{};
    std::uint32_t turn_ordinal{};
    std::vector<PublicChoice> history;
};

TurnSearchRoot turn_search_root(const TurnEpisode& episode);

// Candidates in key order.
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

inline constexpr std::size_t kReportedCandidates = 8;

// JSON display summary in `seat`'s perspective; two-seat values are zero-sum.
std::string report_summary(
    const TurnSearchReport& report, const TurnSearchRoot& root, std::uint8_t seat, const Catalog& catalog);

std::uint64_t root_visits(const TurnSearchReport& report);

// One agent seat's search in practical play (docs/specs/versus.md#agent-search), for any
// evaluator: the caller evaluates pending() in order and supplies the results, one model for
// the driver's lifetime (tree, memo and belief persist). A root is searched by noise-free
// open-ended PUCT with tree reuse, whichever seat's decision it is. With a `belief`, the driver
// first folds every other seat's choices of the root's history it has not folded
// (docs/specs/search.md#belief-tracking), borrowing policies its memo holds, and the search
// draws their concealed reserves from that posterior; a history that does not extend the folded
// one starts the posterior again. After stop, pending rows must still be supplied until the root
// can produce a result.
class TurnSearchDriver {
public:
    TurnSearchDriver(
        Catalog catalog,
        std::uint32_t max_game_plies,
        std::uint8_t seat,
        const SearchConfig& search,
        const std::optional<SearchBeliefConfig>& belief,
        std::uint32_t leaf_batch,
        bool state_only_value = false);
    ~TurnSearchDriver();

    // `limit`, if any, must outlive the search.
    void begin(
        const TurnSearchRoot& root, std::uint32_t root_visit_limit, SearchLimit* limit = nullptr);
    void stop();
    // Borrowed inputs stay valid until supply().
    bool running() const;
    std::span<const SearchEvaluationInput> pending() const;
    void supply(std::span<SearchEvaluation> evaluations);
    // Borrowed until the next begin().
    const TurnSearchReport& report() const;
    std::string summary(std::uint8_t seat) const;
    const Catalog& catalog() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cppsml
