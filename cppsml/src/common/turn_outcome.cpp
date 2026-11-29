#include "cppsml/common/turn_outcome.hpp"

#include "splendor/detail/turn.hpp"

#include <utility>
#include <vector>

namespace cppsml::internal {

std::optional<std::array<double, kMaxPlayers>> exact_turn_outcome(
    const Decision& decision,
    const TurnChoice& choice,
    const std::uint32_t max_game_plies,
    const Catalog& catalog) {
    if (decision.phase == DecisionPhase::Cleanup) {
        const TurnStep step = apply_cleanup(decision, choice, max_game_plies, catalog);
        if (!step.terminal) return std::nullopt;
        return terminal_utilities(*step.terminal);
    }
    MainOutcome outcome = apply_main(decision, choice, max_game_plies, catalog);
    if (outcome.terminal) return terminal_utilities(*outcome.terminal);
    if (outcome.cleanup_count < 2) return std::nullopt;
    const std::optional<std::uint16_t> card = outcome.awaiting_draw()
        ? std::optional<std::uint16_t>(outcome.outcome_card_ids.front())
        : std::nullopt;
    const TurnStep cleanup = resolve_main(std::move(outcome), card, max_game_plies, catalog);
    const std::uint8_t actor = decision.state.current_player;
    std::optional<std::array<double, kMaxPlayers>> best;
    std::vector<TurnChoice> cleanups;
    detail::legal_choices(cleanup.decision, catalog, cleanups);
    for (const TurnChoice& option : cleanups) {
        const TurnStep step = apply_cleanup(cleanup.decision, option, max_game_plies, catalog);
        if (!step.terminal) return std::nullopt;
        const std::array<double, kMaxPlayers> utility = terminal_utilities(*step.terminal);
        if (utility[actor] == 1.0) return utility;
        if (!best || utility[actor] > (*best)[actor]) best = utility;
    }
    return best;
}

}  // namespace cppsml::internal
