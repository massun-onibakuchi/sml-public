#pragma once

#include "cppsml/episode/self_play.hpp"
#include "nanoarrow/nanoarrow.h"

#include <vector>

namespace cppsml::arrow {

// Buffers hold exactly their contents; `out` takes ownership.
void build_self_play_decision_array(
    const std::vector<SelfPlayDecisionRecord>& records, ArrowArray* out);
void build_self_play_episode_array(
    const std::vector<SelfPlayEpisodeRecord>& records, ArrowArray* out);

}  // namespace cppsml::arrow
