#pragma once

#include "cppsml/eat/features.hpp"

#include <span>
#include <string_view>
#include <vector>

namespace cppsml {

inline constexpr std::string_view kEatPoolTableInput = "pool_card_tokens";

// Replaces `graph`'s `pool_card_tokens` input with an initializer holding `pool`. Throws
// std::invalid_argument unless that input is one float32 `[90, 45]`.
std::vector<char> bind_eat_pool_table(std::span<const char> graph, const EatPoolCardTokens& pool);

}  // namespace cppsml
