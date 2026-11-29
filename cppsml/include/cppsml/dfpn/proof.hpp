#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <cstdint>
#include <optional>

namespace cppsml {

// The longest proof horizon in completed turns: it bounds the search depth and the
// prover's own turns the prestige bound schedules.
inline constexpr std::uint32_t kMaxSureWinHorizonTurns = 64;

// A bounded sure-win query (docs/specs/sure-win-proof.md): whether the observer can force
// a win by `horizon_turns` completed turns, counted across seats from the decision's ply,
// against every legal reply, every hidden identity its view allows, and every draw.
struct SureWinQuery {
    std::uint32_t horizon_turns{};
    // The most proof nodes the search may generate before answering Unknown.
    std::uint32_t node_budget{};
    bool operator==(const SureWinQuery&) const = default;
};

ValidationResult validate_sure_win_query(const SureWinQuery& query);

enum class SureWinStatus : std::uint8_t {
    // A checked observation-based strategy wins every covered play within the horizon.
    WinProven,
    // A complete refutation: no strategy forces a win within the horizon. It proves
    // neither a loss nor an opponent's forced win.
    NoForcedWin,
    // The budget ran out.
    Unknown,
};

struct SureWinResult {
    SureWinStatus status{SureWinStatus::Unknown};
    // When the observer acts and a win is proven, the certified choice.
    std::optional<TurnChoice> choice;
    std::uint64_t nodes{};
};

// `view` is the prover's own view of any MAIN or CLEANUP decision, its own or another
// seat's; the proof reads nothing the view lacks. Rules are the native ones, the
// `max_game_plies` cap included: a cap-only ending is a draw, never a win.
SureWinResult prove_sure_win(
    const PlayerView& view,
    const SureWinQuery& query,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

struct LosingChoiceResult {
    // Some other seat forces its win within the horizon after the choice.
    bool losing{};
    std::uint64_t nodes{};
};

// Whether `choice`, a legal choice of the observer's own decision `view`, is proven
// losing: some other seat can force its win within `horizon_turns` of the decision's ply
// after it, proven from the public knowledge that seat is sure to hold (every draw and
// every observer cleanup that follows covered). Each other seat may spend `node_budget`
// nodes; a budget that runs out proves nothing.
LosingChoiceResult prove_losing_choice(
    const PlayerView& view,
    const TurnChoice& choice,
    const SureWinQuery& query,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

}  // namespace cppsml
