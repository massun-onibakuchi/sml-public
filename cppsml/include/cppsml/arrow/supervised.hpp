#pragma once

#include "cppsml/arrow/stream.hpp"
#include "cppsml/episode/supervised.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cppsml::arrow {

// A null `selected_state_stream` plays initial setups; otherwise the stream supplies the
// window's selected states from a population of `state_count`.
ArrowStreamPair generate_supervised_arrow(
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    std::uint64_t execution_root,
    const std::vector<SupervisedMatchup>& matchups,
    GroupWindow window,
    void* selected_state_stream,
    std::uint64_t state_count);

}  // namespace cppsml::arrow
