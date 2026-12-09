#include "cppsml/training/policy_targets.hpp"

#include "cppsml/search/search.hpp"
#include "cppsml/common/partition.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

// Bit-exact NumPy agreement: no FMA contraction (CMake also passes -ffp-contract=off).
#pragma STDC FP_CONTRACT OFF

namespace cppsml {
namespace {

constexpr int kSofteningIterations = 50;
constexpr double kSofteningEntropyTolerance = 1e-6;
constexpr double kNormalizationTolerance = 1e-5;

// NumPy float64 `pairwise_sum`: sequential below 8, 8 accumulators up to 128-value blocks,
// halving above.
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

// `np.add.reduceat` row: first value + pairwise sum of the rest.
double row_sum(const double* values, const std::size_t count) {
    return values[0] + pairwise_sum(values + 1, count - 1);
}

// Nats; `terms` is row-sized scratch.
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
    // Error precedence over all rows: shape, then count, then arithmetic.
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
    // Lowest failing range's error surfaces.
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

template <typename Visit, typename Value, typename Prior, typename RootValue>
void regularised_policy_targets(
    const std::int64_t* offsets, const std::size_t rows, const Visit* visits, const Value* q,
    const Prior* prior, const RootValue* value, const std::uint8_t* rewrite, const float* stored,
    float* targets) {
    if (rows == 0) return;
    struct Term { double weight, quality; };
    const unsigned threads = rows < 256 ? 1U : std::max(1U, std::thread::hardware_concurrency());
    internal::run_index_partitions(
        rows,
        threads,
        [&](std::size_t, const std::size_t row_begin, const std::size_t row_end) {
            std::vector<Term> terms;
            for (std::size_t row = row_begin; row < row_end; ++row) {
                const auto begin = offsets[row];
                const auto count = offsets[row + 1] - begin;
                if (count < 0) throw std::invalid_argument("regularised target offsets decrease");
                if (!rewrite[row]) {
                    std::copy(stored + begin, stored + begin + count, targets + begin);
                    continue;
                }
                if (count == 0) continue;
                double total = 0, weighted = 0, mass = 0;
                for (auto i = begin; i < begin + count; ++i) {
                    const double v = static_cast<double>(visits[i]);
                    total += v;
                    if (v > 0) {
                        const double pi = static_cast<double>(prior[i]);
                        const double qi = static_cast<double>(q[i]);
                        weighted += pi * (std::isnan(qi) ? 0.0 : qi);
                        mass += pi;
                    }
                }
                const double mix =
                    (static_cast<double>(value[row]) + total * weighted / std::max(mass, 1e-12))
                    / (1 + total);
                const double lambda = 0.75 * std::sqrt(total) / (count + total);
                double low = -std::numeric_limits<double>::infinity(), high = low;
                terms.resize(count);
                for (std::int64_t j = 0; j < count; ++j) {
                    const auto i = begin + j;
                    const double v = static_cast<double>(visits[i]);
                    const double qi = static_cast<double>(q[i]);
                    const double pi = static_cast<double>(prior[i]);
                    const double quality = v > 0
                        ? (v * (std::isnan(qi) ? 0.0 : qi) + 2 * mix) / (v + 2)
                        : mix;
                    terms[j] = {lambda * pi, quality};
                    low = std::max(low, quality + terms[j].weight);
                    high = std::max(high, quality);
                }
                high += lambda;
                const auto probability = [](const Term& term, const double alpha) {
                    return term.weight / std::max(alpha - term.quality, 1e-12);
                };
                for (int step = 0; step < 60; ++step) {
                    const double middle = (low + high) / 2;
                    double sum = 0;
                    for (const Term& term : terms) sum += probability(term, middle);
                    // Stopping at a fixed midpoint equals running all 60 steps.
                    double& bound = sum > 1 ? low : high;
                    if (bound == middle) break;
                    bound = middle;
                }
                double sum = 0;
                for (Term& term : terms) {
                    term.weight = probability(term, high);
                    sum += term.weight;
                }
                for (std::int64_t j = 0; j < count; ++j) {
                    const double bar = terms[j].weight / std::max(sum, 1e-300);
                    const double share = static_cast<double>(visits[begin + j]) / std::max(total, 1.0);
                    targets[begin + j] = static_cast<float>(0.9 * bar + 0.1 * share);
                }
            }
        });
}

#define CPPSML_INSTANTIATE_REGULARISED(Visit, Value, Prior, RootValue) \
    template void regularised_policy_targets( \
        const std::int64_t*, std::size_t, const Visit*, const Value*, const Prior*, \
        const RootValue*, const std::uint8_t*, const float*, float*)

#define CPPSML_INSTANTIATE_REGULARISED_ROOTS(Visit, Value, Prior) \
    CPPSML_INSTANTIATE_REGULARISED(Visit, Value, Prior, float); \
    CPPSML_INSTANTIATE_REGULARISED(Visit, Value, Prior, double)

CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint16_t, float, float);
CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint16_t, float, double);
CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint16_t, double, float);
CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint16_t, double, double);
CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint64_t, float, float);
CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint64_t, float, double);
CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint64_t, double, float);
CPPSML_INSTANTIATE_REGULARISED_ROOTS(std::uint64_t, double, double);

#undef CPPSML_INSTANTIATE_REGULARISED_ROOTS
#undef CPPSML_INSTANTIATE_REGULARISED

template <typename Target, typename Prior>
void policy_surprise_kl(
    const std::int64_t* offsets, const std::size_t rows,
    const Target* target, const Prior* prior, double* surprise) {
    if (rows == 0) return;
    constexpr double kPriorFloor = 1e-12;
    const unsigned threads = rows < 1024 ? 1U : std::max(1U, std::thread::hardware_concurrency());
    internal::run_index_partitions(
        rows,
        threads,
        [&](std::size_t, const std::size_t row_begin, const std::size_t row_end) {
            for (std::size_t row = row_begin; row < row_end; ++row) {
                const auto begin = offsets[row];
                const auto end = offsets[row + 1];
                if (end < begin) throw std::invalid_argument("policy surprise offsets decrease");
                double kl = 0.0;
                for (auto i = begin; i < end; ++i) {
                    const double q = static_cast<double>(target[i]);
                    if (q > 0.0) {
                        const double p = std::max(static_cast<double>(prior[i]), kPriorFloor);
                        kl += q * std::log(q / p);
                    }
                }
                surprise[row] = kl > 0.0 ? kl : 0.0;
            }
        });
}

template void policy_surprise_kl(
    const std::int64_t*, std::size_t, const float*, const float*, double*);
template void policy_surprise_kl(
    const std::int64_t*, std::size_t, const float*, const double*, double*);
template void policy_surprise_kl(
    const std::int64_t*, std::size_t, const double*, const float*, double*);
template void policy_surprise_kl(
    const std::int64_t*, std::size_t, const double*, const double*, double*);

void trajectory_value_targets(
    const std::int64_t* game,
    const std::uint8_t* seat,
    const std::uint8_t* phase,
    const std::uint8_t* resolved,
    const float* score,
    const float* root,
    const std::size_t rows,
    const double td_lambda,
    const std::uint32_t* horizons,
    const std::size_t horizon_count,
    float* td_out,
    float* future_out) {
    if (!std::isfinite(td_lambda) || td_lambda < 0.0 || td_lambda > 1.0) {
        throw std::invalid_argument("td_lambda must be finite in [0, 1]");
    }
    for (std::size_t h = 0; h < horizon_count; ++h) {
        if (horizons[h] == 0) {
            throw std::invalid_argument("future value horizons must be positive");
        }
    }
    if (rows == 0) return;

    struct GameRow {
        std::int64_t game;
        std::size_t row;
    };
    std::vector<GameRow> order(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        if (seat[i] >= kMaxPlayers) {
            throw std::invalid_argument("trajectory seat index out of range");
        }
        order[i] = {game[i], i};
    }
    std::sort(order.begin(), order.end(), [](const GameRow& lhs, const GameRow& rhs) {
        if (lhs.game != rhs.game) return lhs.game < rhs.game;
        return lhs.row < rhs.row;
    });

    std::vector<std::size_t> game_starts;
    game_starts.reserve(rows / 24 + 2);
    game_starts.push_back(0);
    for (std::size_t i = 1; i < rows; ++i) {
        if (order[i].game != order[i - 1].game) game_starts.push_back(i);
    }
    const std::size_t game_count = game_starts.size();
    game_starts.push_back(rows);

    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const auto win_share = [&](const std::size_t row) -> double {
        const float rv = root[row];
        if (std::isfinite(rv)) {
            return std::clamp(0.5 * (1.0 + static_cast<double>(rv)), 0.0, 1.0);
        }
        return std::clamp(static_cast<double>(score[row]), 0.0, 1.0);
    };

    internal::run_index_partitions(
        game_count,
        std::max(1U, std::thread::hardware_concurrency()),
        [&](std::size_t, const std::size_t g_begin, const std::size_t g_end) {
            std::array<std::vector<std::size_t>, kMaxPlayers> seat_rows;
            std::vector<std::size_t> main_pos;
            std::vector<double> main_td;
            for (std::size_t g = g_begin; g < g_end; ++g) {
                for (auto& bucket : seat_rows) bucket.clear();
                for (std::size_t pos = game_starts[g]; pos < game_starts[g + 1]; ++pos) {
                    const std::size_t r = order[pos].row;
                    seat_rows[seat[r]].push_back(r);
                }
                for (std::size_t s = 0; s < kMaxPlayers; ++s) {
                    const auto& seq = seat_rows[s];
                    if (seq.empty()) continue;
                    main_pos.clear();
                    for (std::size_t idx = 0; idx < seq.size(); ++idx) {
                        const std::size_t r = seq[idx];
                        if (phase[r] == 0 && !resolved[r]) main_pos.push_back(idx);
                    }
                    const std::size_t m = main_pos.size();
                    main_td.resize(m);
                    if (m > 0) {
                        const std::size_t last_r = seq[main_pos[m - 1]];
                        main_td[m - 1] = std::clamp(static_cast<double>(score[last_r]), 0.0, 1.0);
                        for (std::size_t k = m - 1; k > 0; --k) {
                            const double next_r = win_share(seq[main_pos[k]]);
                            main_td[k - 1] = (1.0 - td_lambda) * next_r + td_lambda * main_td[k];
                        }
                    }
                    std::size_t next_main = 0;
                    for (std::size_t idx = 0; idx < seq.size(); ++idx) {
                        const std::size_t r = seq[idx];
                        if (next_main < m && main_pos[next_main] == idx) {
                            const std::size_t k = next_main++;
                            if (td_out != nullptr) td_out[r] = static_cast<float>(main_td[k]);
                            if (future_out != nullptr && horizon_count > 0) {
                                float* dst = future_out + r * horizon_count;
                                for (std::size_t h = 0; h < horizon_count; ++h) {
                                    const std::size_t target_k = k + static_cast<std::size_t>(horizons[h]);
                                    dst[h] = target_k < m
                                        ? static_cast<float>(win_share(seq[main_pos[target_k]]))
                                        : score[r];
                                }
                            }
                        } else {
                            if (td_out != nullptr) {
                                td_out[r] = next_main < m
                                    ? static_cast<float>(main_td[next_main])
                                    : score[r];
                            }
                            if (future_out != nullptr && horizon_count > 0) {
                                float* dst = future_out + r * horizon_count;
                                for (std::size_t h = 0; h < horizon_count; ++h) dst[h] = kNan;
                            }
                        }
                    }
                }
            }
        });
}

void ppo_lambda_returns(
    const std::int64_t* game,
    const std::int64_t* seat,
    const std::int64_t* turn,
    const double* estimates,
    const double* terminal,
    const double* lam,
    const std::size_t rows,
    const std::size_t width,
    double* out) {
    if (rows == 0 || width == 0) return;

    std::int64_t current_game = game[0];
    std::uint64_t seen_seats = 0;
    bool needs_general_group_check = false;
    std::vector<std::pair<std::int64_t, std::int64_t>> segments;

    std::size_t start = 0;
    while (start < rows) {
        const std::int64_t g = game[start];
        const std::int64_t s = seat[start];
        if (!needs_general_group_check && g >= current_game && s >= 0 && s < 64) {
            if (g > current_game) {
                current_game = g;
                seen_seats = 0;
            }
            const std::uint64_t bit = std::uint64_t{1} << static_cast<unsigned>(s);
            if (seen_seats & bit) {
                throw std::invalid_argument("trajectory rows are not grouped by game and seat");
            }
            seen_seats |= bit;
        } else {
            needs_general_group_check = true;
        }

        std::size_t end = start + 1;
        while (end < rows && game[end] == g && seat[end] == s) {
            if (turn[end] < turn[end - 1]) {
                throw std::invalid_argument("a seat's own-turn clock runs backwards");
            }
            ++end;
        }
        if (needs_general_group_check) segments.emplace_back(g, s);

        const std::size_t last = end - 1;
        for (std::size_t c = 0; c < width; ++c) {
            out[last * width + c] = terminal[last * width + c];
        }
        for (std::size_t i = last; i > start; --i) {
            const std::size_t row = i - 1;
            const std::int64_t delta = turn[i] - turn[row];
            const double decay = delta == 0 ? 1.0 : std::pow(lam[i], static_cast<double>(delta));
            const double keep = 1.0 - decay;
            for (std::size_t c = 0; c < width; ++c) {
                out[row * width + c] = keep * estimates[i * width + c] + decay * out[i * width + c];
            }
        }
        start = end;
    }

    if (needs_general_group_check) {
        segments.clear();
        for (std::size_t i = 0; i < rows;) {
            const std::int64_t g = game[i];
            const std::int64_t s = seat[i];
            segments.emplace_back(g, s);
            ++i;
            while (i < rows && game[i] == g && seat[i] == s) ++i;
        }
        std::sort(segments.begin(), segments.end());
        if (std::adjacent_find(segments.begin(), segments.end()) != segments.end()) {
            throw std::invalid_argument("trajectory rows are not grouped by game and seat");
        }
    }
}

}  // namespace cppsml
