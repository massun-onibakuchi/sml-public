#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace cppsml {

// Draws by `u01(event_seed)` along the cumulative sum of non-negative `weights` (positive
// total); the one law for policy, teacher and visit selection.
std::size_t sample_categorical(std::span<const double> weights, std::uint64_t event_seed);

}  // namespace cppsml
