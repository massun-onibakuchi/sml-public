#pragma once

#include "splendor/state.hpp"
#include "cppsml/common/game.hpp"
#include "nanoarrow/nanoarrow.h"

#include <cstdint>

namespace cppsml::arrow_internal {

// `row` is a logical root-row index (callers add the state struct offset). Concealed reserves
// without identity stay concealed.
State decode_state(const ArrowArrayView* state, std::int64_t row);
void append_state(ArrowArray* state, const State& value);

}  // namespace cppsml::arrow_internal
