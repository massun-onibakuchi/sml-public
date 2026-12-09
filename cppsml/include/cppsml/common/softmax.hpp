#pragma once

#include <span>
#include <vector>

namespace cppsml {

// `probabilities = softmax(logits / temperature)` in float64; logits shift by their maximum in
// float64, since finite float logits can differ by more than FLT_MAX. Instantiated for float
// and double logits; `probabilities` may alias double `logits`. Throws unless it normalizes.
template <typename Logit>
void softmax(std::span<const Logit> logits, std::vector<double>& probabilities, double temperature = 1.0);

}  // namespace cppsml
