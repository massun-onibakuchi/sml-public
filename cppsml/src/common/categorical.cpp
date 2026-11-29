#include "cppsml/common/categorical.hpp"

#include "splendor/seed.hpp"

#include <cmath>
#include <stdexcept>

namespace cppsml {

std::size_t sample_categorical(
    const std::span<const double> weights,
    const std::uint64_t event_seed) {
    if (weights.empty()) throw std::invalid_argument("categorical weights are empty");
    double total = 0.0;
    for (const double weight : weights) {
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument("categorical weight must be finite and non-negative");
        }
        total += weight;
    }
    if (!std::isfinite(total) || total <= 0.0) {
        throw std::invalid_argument("categorical weight total must be finite and positive");
    }
    const double threshold = splendor::u01(event_seed) * total;
    double cumulative = 0.0;
    for (std::size_t index = 0; index < weights.size(); ++index) {
        cumulative += weights[index];
        if (cumulative > threshold) return index;
    }
    for (std::size_t index = weights.size(); index > 0; --index) {
        if (weights[index - 1] > 0.0) return index - 1;
    }
    throw std::logic_error("categorical weights lost all positive mass");
}

}  // namespace cppsml
