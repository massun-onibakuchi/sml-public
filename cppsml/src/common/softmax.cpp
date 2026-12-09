#include "cppsml/common/softmax.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cppsml {

template <typename Logit>
void softmax(
    const std::span<const Logit> logits, std::vector<double>& probabilities, const double temperature) {
    if (logits.empty()) throw std::invalid_argument("softmax logits are empty");
    const double maximum = *std::max_element(logits.begin(), logits.end());
    probabilities.resize(logits.size());
    double total = 0.0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        probabilities[index] = std::exp((static_cast<double>(logits[index]) - maximum) / temperature);
        total += probabilities[index];
    }
    if (!std::isfinite(total) || total <= 0.0) throw std::invalid_argument("softmax is invalid");
    for (double& value : probabilities) value /= total;
}

template void softmax(std::span<const float>, std::vector<double>&, double);
template void softmax(std::span<const double>, std::vector<double>&, double);

}  // namespace cppsml
