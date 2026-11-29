#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace cppsml {

// The index drawn from non-negative `weights` (positive total) by `u01(event_seed)` along
// their cumulative sum: policy, teacher and visit selections share this one law.
std::size_t sample_categorical(std::span<const double> weights, std::uint64_t event_seed);

}  // namespace cppsml
