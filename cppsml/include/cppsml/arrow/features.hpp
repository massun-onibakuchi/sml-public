#pragma once

#include "splendor/state.hpp"
#include "cppsml/common/game.hpp"

#include <string>

namespace cppsml::arrow {

void* extract_eat_feature_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies);

}  // namespace cppsml::arrow
