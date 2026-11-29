#include "cppsml/play/turn.hpp"
#include "turn_report_internal.hpp"

namespace cppsml {

TurnSearchPlayer::TurnSearchPlayer(
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const ActorSource& actor,
    const std::string& runtime_library_path,
    const SearchConfig& search,
    const std::uint32_t leaf_batch)
    : catalog_(Catalog::load(catalog_path)) {
    play_internal::require_valid(search);
    evaluator_ = open_actor(actor, catalog_, ActorRuntime{runtime_library_path}).evaluator;
    session_ = std::make_unique<SearchSession>(
        search, evaluator_, max_game_plies, catalog_, leaf_batch);
}

TurnSearchPlayer::~TurnSearchPlayer() = default;

TurnSearchReport TurnSearchPlayer::search(
    const TurnSearchRoot& root,
    const SearchStop& stop,
    const std::uint32_t root_visit_limit,
    SearchLimit* const limit) {
    return play_internal::report_of(session_->run_open_ended(
        observe_actor(root.decision), root.decision_seed, root.turn_ordinal, stop,
        root_visit_limit, limit), root);
}

void TurnSearchPlayer::warm(const TurnSearchRoot& root) {
    const PlayerView view = observe_actor(root.decision);
    const SearchEvaluationInput input{view, root.choices};
    evaluator_->evaluate(std::span<const SearchEvaluationInput>(&input, 1));
}

}  // namespace cppsml
