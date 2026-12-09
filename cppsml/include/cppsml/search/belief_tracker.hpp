#pragma once

#include "cppsml/search/search.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

// Public posterior over concealed reserves (docs/specs/search.md#belief-tracking).
namespace cppsml {

class SearchWorker;

// While a seat conceals reserves, each choice `a` multiplies candidate c's weight by
// `π(a | view with c in that reserve) ^ temperature` (π: self-model policy). Views use public
// projections only, so posteriors may enter any seat's search.
//
// Driver: `observe` every exposed decision in play order, evaluate the views, pass them to
// `update`.
class BeliefTracker {
public:
    BeliefTracker(Catalog catalog, std::uint32_t max_game_plies, double temperature,
                  std::uint8_t max_concealed = 1);

    void reset();

    // One view per candidate hypothesis when `selected` keeps the actor's concealed reserves
    // (1..max_concealed) concealed, else none. Valid until the next call.
    std::span<const SearchEvaluationInput> observe(const Decision& decision, const TurnChoice& selected);
    // Borrows policies already in `worker`'s memo; folds at once when none are missing, else
    // returns only the missing inputs for `update`.
    std::span<const SearchEvaluationInput> observe(
        const Decision& decision, const TurnChoice& selected, const SearchWorker& worker);

    // One evaluation per pending observe() input, in order.
    void update(std::span<const SearchEvaluation> evaluations);
    // The same update when some policies are borrowed from the search memo.
    void update_policies(std::span<const std::span<const float>> policies);

    // Other seats' concealed reserves (newly concealed: uniform), mixed with `floor` of
    // uniform.
    std::vector<ConcealedBelief> belief(const Decision& decision, std::uint8_t observer, double floor);

    // Up to a constant (-inf when ruled out); null if untracked.
    const std::array<double, kCardCount>* log_likelihood(std::uint8_t seat, std::uint8_t slot) const;

    double temperature() const { return temperature_; }
    std::uint8_t max_concealed() const { return max_concealed_; }

private:
    template <typename PolicyAt>
    void fold_policies(std::size_t count, PolicyAt policy_at);

    struct Slot {
        bool concealed{};
        std::uint8_t tier{};
        std::array<double, kCardCount> log_weight{};
    };

    struct PendingGroup {
        std::uint8_t slot{};
        std::uint16_t card{};
        std::size_t begin{};
        std::size_t end{};
    };

    void synchronize(const State& state);

    Catalog catalog_;
    std::uint32_t max_game_plies_;
    double temperature_;
    std::uint8_t max_concealed_{1};
    std::array<std::array<Slot, kReserveSlotsPerPlayer>, kMaxPlayers> slots_{};
    TurnChoice selected_;
    std::uint8_t pending_seat_{};
    std::size_t pending_slot_count_{};
    std::size_t pending_view_count_{};
    std::vector<PendingGroup> pending_groups_;
    std::vector<double> pending_rep_log_weights_;
    std::vector<PlayerView> views_;
    std::vector<std::vector<TurnChoice>> choices_;
    std::vector<SearchEvaluationInput> inputs_;
    std::vector<std::span<const float>> policies_;
    std::vector<SearchEvaluationInput> missing_inputs_;
    std::vector<std::size_t> missing_;
};

}  // namespace cppsml
