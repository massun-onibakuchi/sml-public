#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <cstdint>
#include <optional>

namespace cppsml {

// Max horizon in completed turns.
inline constexpr std::uint32_t kMaxSureWinHorizonTurns = 64;

// Bounded sure-win query (docs/specs/sure-win-proof.md): can the observer force a win within
// `horizon_turns` completed turns from the decision's ply, against every reply, hidden identity
// and draw?
struct SureWinQuery {
    std::uint32_t horizon_turns{};
    // Max generated nodes before Unknown.
    std::uint32_t node_budget{};
    bool operator==(const SureWinQuery&) const = default;
};

ValidationResult validate_sure_win_query(const SureWinQuery& query);

struct LosingChoiceResult {
    bool losing{};
    std::uint64_t nodes{};
};

}  // namespace cppsml
