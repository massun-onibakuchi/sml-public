#pragma once

#include "cppsml/common/game.hpp"

namespace cppsml::internal {

// Project to public knowledge in place: return every identified concealed reserve to
// the ascending unknown set, including the observer's own.
inline void conceal_all(State& state) {
    for (PlayerState& player : seated(state)) {
        for (auto& reserve : player.reserves) {
            if (!reserve || !reserve->concealed || !reserve->card_id) continue;
            state.unknown_card_ids.insert(*reserve->card_id);
            reserve->card_id.reset();
        }
    }
}

}  // namespace cppsml::internal
