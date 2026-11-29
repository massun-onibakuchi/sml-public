#include "cppsml/training/policy_targets.hpp"

#include "cppsml/search/search.hpp"
#include "cppsml/common/partition.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

// Bit-for-bit agreement with the NumPy formulation needs every product and sum rounded on
// its own; CMake also builds this file with -ffp-contract=off for compilers that ignore it.
#pragma STDC FP_CONTRACT OFF

namespace cppsml {
namespace {

constexpr int kSofteningIterations = 50;
constexpr double kSofteningEntropyTolerance = 1e-6;
constexpr double kNormalizationTolerance = 1e-5;

// NumPy's float64 pairwise summation (`pairwise_sum` in its umath loops): sequential below
// eight values, eight interleaved accumulators up to a 128-value block, halving above it.
double pairwise_sum(const double* values, const std::size_t count) {
    if (count < 8) {
        double sum = 0.0;
        for (std::size_t i = 0; i < count; ++i) sum += values[i];
        return sum;
    }
    if (count <= 128) {
        double partial[8];
        for (std::size_t lane = 0; lane < 8; ++lane) partial[lane] = values[lane];
        std::size_t i = 8;
        for (; i < count - count % 8; i += 8) {
            for (std::size_t lane = 0; lane < 8; ++lane) partial[lane] += values[i + lane];
        }
        double sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
            + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
        for (; i < count; ++i) sum += values[i];
        return sum;
    }
    std::size_t half = count / 2;
    half -= half % 8;
    return pairwise_sum(values, half) + pairwise_sum(values + half, count - half);
}

// One row of `np.add.reduceat`: the first value, then the pairwise sum of the rest.
double row_sum(const double* values, const std::size_t count) {
    return values[0] + pairwise_sum(values + 1, count - 1);
}

// Shannon entropy in nats; `terms` is scratch of the row's size.
double entropy(const std::vector<double>& probabilities, std::vector<double>& terms) {
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        const double p = probabilities[i];
        terms[i] = p > 0.0 ? p * std::log(p) : 0.0;
    }
    return -row_sum(terms.data(), terms.size());
}

struct RowCounts {
    std::uint64_t raw_total{};
    std::uint64_t noise_total{};
};

RowCounts row_counts(
    const std::uint64_t* visits, const std::uint64_t* noise, const std::size_t count) {
    RowCounts totals;
    for (std::size_t i = 0; i < count; ++i) {
        totals.raw_total += visits[i];
        totals.noise_total += noise[i];
    }
    return totals;
}

// The row's effective counts as float64, and their total.
double effective_counts(
    const std::uint64_t* visits,
    const std::uint64_t* noise,
    const RowCounts& totals,
    std::vector<double>& effective) {
    const bool raw = puct_clean_support_fallback(totals.raw_total, totals.noise_total);
    for (std::size_t i = 0; i < effective.size(); ++i) {
        effective[i] = static_cast<double>(raw ? visits[i] : visits[i] - noise[i]);
    }
    return row_sum(effective.data(), effective.size());
}

std::size_t row_size(const std::uint64_t* offsets, const std::size_t row) {
    if (offsets[row + 1] <= offsets[row]) {
        throw std::invalid_argument("policy target rows need at least one candidate");
    }
    return static_cast<std::size_t>(offsets[row + 1] - offsets[row]);
}

void mix_uniform(
    const std::vector<double>& cleaned,
    const double eta,
    const double uniform,
    std::vector<double>& mixed) {
    for (std::size_t i = 0; i < cleaned.size(); ++i) {
        mixed[i] = (1.0 - eta) * cleaned[i] + eta * uniform;
    }
}

}  // namespace

void clean_support_fallback(
    const std::uint64_t* root_visit_totals,
    const std::uint64_t* noise_visit_totals,
    const std::size_t row_count,
    std::uint8_t* fallback) {
    for (std::size_t row = 0; row < row_count; ++row) {
        fallback[row] =
            puct_clean_support_fallback(root_visit_totals[row], noise_visit_totals[row]);
    }
}

void noise_cleaned_policy_targets(
    const float* stored,
    const std::uint64_t* offsets,
    const std::size_t row_count,
    const std::uint64_t* visit_counts,
    const std::uint64_t* noise_visit_counts,
    float* targets) {
    std::vector<double> effective;
    for (std::size_t row = 0; row < row_count; ++row) {
        const std::size_t begin = offsets[row];
        const std::size_t count = row_size(offsets, row);
        const RowCounts totals =
            row_counts(visit_counts + begin, noise_visit_counts + begin, count);
        if (totals.noise_total == 0) {
            std::copy(stored + begin, stored + begin + count, targets + begin);
            continue;
        }
        effective.resize(count);
        const double total = effective_counts(
            visit_counts + begin, noise_visit_counts + begin, totals, effective);
        // A resolved root may have no visits at all.
        const double divisor = total > 0.0 ? total : 1.0;
        for (std::size_t i = 0; i < count; ++i) {
            targets[begin + i] = static_cast<float>(effective[i] / divisor);
        }
    }
}

void reference_softened_policy_targets(
    const float* stored,
    const std::uint64_t* offsets,
    const std::size_t row_count,
    const std::uint64_t* visit_counts,
    const std::uint64_t* noise_visit_counts,
    const std::uint8_t* eligible,
    const double* reference_entropy,
    const double entropy_ratio,
    float* targets,
    double* mix) {
    // Shape failures precede count failures, which precede arithmetic ones, over all rows.
    for (std::size_t row = 0; row < row_count; ++row) {
        if (eligible[row] && row_size(offsets, row) < 2) {
            throw std::invalid_argument("a softened row needs at least two candidates");
        }
    }
    std::vector<double> effective;
    for (std::size_t row = 0; row < row_count; ++row) {
        if (!eligible[row]) continue;
        const std::size_t begin = offsets[row];
        effective.resize(row_size(offsets, row));
        const RowCounts totals =
            row_counts(visit_counts + begin, noise_visit_counts + begin, effective.size());
        if (!(effective_counts(
                  visit_counts + begin, noise_visit_counts + begin, totals, effective)
              > 0.0)) {
            throw std::invalid_argument("an unresolved softened row has no visits");
        }
    }
    // Rows are independent, so contiguous row ranges run on every hardware thread; a
    // failure surfaces from the lowest failing range.
    internal::run_index_partitions(
        row_count,
        std::max(1U, std::thread::hardware_concurrency()),
        [&](std::size_t, const std::size_t row_begin, const std::size_t row_end) {
            std::vector<double> cleaned;
            std::vector<double> mixed;
            std::vector<double> terms;
            for (std::size_t row = row_begin; row < row_end; ++row) {
                const std::size_t begin = offsets[row];
                const std::size_t count = row_size(offsets, row);
                if (!eligible[row]) {
                    std::copy(stored + begin, stored + begin + count, targets + begin);
                    mix[row] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                cleaned.resize(count);
                mixed.resize(count);
                terms.resize(count);
                const RowCounts totals =
                    row_counts(visit_counts + begin, noise_visit_counts + begin, count);
                const double total = effective_counts(
                    visit_counts + begin, noise_visit_counts + begin, totals, cleaned);
                for (double& value : cleaned) value /= total;
                const double uniform = 1.0 / static_cast<double>(count);
                const double floor = std::min(
                    entropy_ratio * reference_entropy[row],
                    std::log(static_cast<double>(count)));
                const bool low = entropy(cleaned, terms) < floor;
                double eta = 0.0;
                if (low) {
                    double lo = 0.0;
                    double hi = 1.0;
                    for (int iteration = 0; iteration < kSofteningIterations; ++iteration) {
                        const double middle = (lo + hi) / 2;
                        mix_uniform(cleaned, middle, uniform, mixed);
                        if (entropy(mixed, terms) < floor) {
                            lo = middle;
                        } else {
                            hi = middle;
                        }
                    }
                    eta = hi;
                }
                mix_uniform(cleaned, eta, uniform, mixed);
                if (low
                    && std::abs(entropy(mixed, terms) - floor) > kSofteningEntropyTolerance) {
                    throw std::invalid_argument("softened target entropy missed its floor");
                }
                if (std::abs(row_sum(mixed.data(), count) - 1.0) > kNormalizationTolerance) {
                    throw std::invalid_argument("softened target does not normalize");
                }
                for (std::size_t i = 0; i < count; ++i) {
                    targets[begin + i] = static_cast<float>(mixed[i]);
                }
                mix[row] = eta;
            }
        });
}

}  // namespace cppsml
