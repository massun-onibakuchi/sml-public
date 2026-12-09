#include "cppsml/play/turn_player.hpp"

#include <stdexcept>
#include <vector>

namespace cppsml {

namespace {

// The caller's stop, read before every round like the limit it wraps.
class StopOrLimit final : public SearchLimit {
public:
    StopOrLimit(const SearchStop& stop, SearchLimit* const limit) : stop_(stop), limit_(limit) {}

    bool due(const SearchProgress& progress) override {
        return stop_.requested() || (limit_ && limit_->due(progress));
    }
    void closed(const SearchProgress& progress) override {
        if (limit_) limit_->closed(progress);
    }

private:
    const SearchStop& stop_;
    SearchLimit* limit_;
};

}  // namespace

TurnSearchPlayer::TurnSearchPlayer(
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::uint8_t seat,
    const ActorSource& actor,
    const std::string& runtime_library_path,
    const SearchConfig& search,
    const std::optional<SearchBeliefConfig>& belief,
    const std::uint32_t leaf_batch) {
    Catalog catalog = Catalog::load(catalog_path);
    evaluator_ = open_actor(actor, catalog, ActorRuntime{runtime_library_path}).evaluator;
    driver_ = std::make_unique<TurnSearchDriver>(
        std::move(catalog), max_game_plies, seat, search, belief, leaf_batch,
        evaluator_->state_only_value());
}

TurnSearchPlayer::~TurnSearchPlayer() = default;

TurnSearchReport TurnSearchPlayer::search(
    const TurnSearchRoot& root,
    const SearchStop& stop,
    const std::uint32_t root_visit_limit,
    SearchLimit* const limit) {
    StopOrLimit stop_or_limit(stop, limit);
    driver_->begin(root, root_visit_limit, &stop_or_limit);
    while (driver_->running()) {
        const std::span<const SearchEvaluationInput> inputs = driver_->pending();
        std::vector<SearchEvaluation> evaluations = evaluator_->evaluate(inputs);
        if (evaluations.size() != inputs.size()) {
            throw std::invalid_argument("evaluator returned an invalid batch size");
        }
        driver_->supply(evaluations);
    }
    return driver_->report();
}

void TurnSearchPlayer::warm(const TurnSearchRoot& root) {
    const PlayerView view = observe_actor(root.decision);
    const SearchEvaluationInput input{view, root.choices};
    evaluator_->evaluate(std::span<const SearchEvaluationInput>(&input, 1));
}

}  // namespace cppsml
