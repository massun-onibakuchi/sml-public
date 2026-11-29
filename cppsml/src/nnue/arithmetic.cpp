#include "arithmetic_internal.hpp"

#include <array>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace cppsml::nnue_internal {
namespace {

// Rows of one group exclude one another. From each pool take its K largest
// group magnitudes per lane, in descending order. Work on contiguous lane
// tiles: the K rows of top values stay in L1 and min/max vectorize across lanes.
// Unlike a heap per lane, storage doesn't grow with either width or pool size.
template <typename Magnitude, typename Sum, typename Weight>
Sum accumulator_bound(const NnueRowLayout& layout, const std::uint32_t width,
                      const std::span<const Weight> table, const std::span<const Weight> bias) {
    constexpr std::size_t lanes = 32;
    using Tile = std::array<Magnitude, lanes>;
    const auto magnitude = [](const Weight x) {
        // Promote before abs: |-32768| fits uint16, not int16.
        return static_cast<Magnitude>(std::abs(+x));
    };
    const auto rows = layout.rows();
    std::vector<Sum> total(bias.size());
    std::transform(bias.begin(), bias.end(), total.begin(), magnitude);
    std::vector<Tile> top;
    for (std::size_t first = 0; first < rows.size();) {
        std::size_t end = first + 1;
        while (end < rows.size() && rows[end].pool == rows[first].pool) ++end;
        const auto capacity = rows[first].pool_capacity;
        top.resize(capacity);
        for (std::size_t base = 0; base < width; base += lanes) {
            const auto n = std::min(lanes, width - base);
            std::size_t used = 0;
            for (std::size_t row = first; row < end;) {
                Tile group{};
                const auto id = rows[row].group;
                do {
                    const auto* values = table.data() + row * width + base;
                    for (std::size_t i = 0; i < n; ++i) {
                        group[i] = std::max(group[i], magnitude(values[i]));
                    }
                    ++row;
                } while (row < end && rows[row].group == id);
                for (std::size_t rank = 0; rank < used; ++rank) {
                    auto& hi = top[rank];
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto a = hi[i], b = group[i];
                        hi[i] = std::max(a, b);
                        group[i] = std::min(a, b);
                    }
                }
                if (used < capacity) top[used++] = group;
            }
            for (std::size_t rank = 0; rank < used; ++rank) {
                for (std::size_t i = 0; i < n; ++i) total[base + i] += top[rank][i];
            }
        }
        first = end;
    }
    return *std::max_element(total.begin(), total.end());
}
}  // namespace

std::int64_t integer_accumulator_bound(
    const NnueRowLayout& layout, const std::uint32_t width, const std::span<const std::int16_t> table,
    const std::span<const std::int16_t> bias) {
    if (table.size() != static_cast<std::size_t>(layout.size()) * width || bias.size() != width) {
        throw std::invalid_argument("NNUE weights do not have their layout's shape");
    }
    // Even 32768 at every possible uint16 row id, plus the bias, fits uint32.
    return accumulator_bound<std::uint16_t, std::uint32_t>(layout, width, table, bias);
}

std::uint8_t quantize_accumulator(
    const NnueRowLayout& layout, const std::uint32_t width, const std::span<const float> table,
    const std::span<const float> bias, std::vector<std::int16_t>& integer_table,
    std::vector<std::int16_t>& integer_bias) {
    for (const std::span<const float> values : {table, bias}) {
        for (const float value : values) {
            if (!std::isfinite(value)) throw std::invalid_argument("an NNUE weight is not finite");
        }
    }
    const double reach = accumulator_bound<double, double>(layout, width, table, bias);
    integer_table.resize(table.size());
    integer_bias.resize(bias.size());
    // Rounding moves the bound by at most half a unit per active row, so the float bound
    // only proposes a fraction; the integer bound of the rounded table decides.
    for (int fraction = kMaxFractionBits; fraction >= 0; --fraction) {
        const double scale = std::ldexp(static_cast<double>(kActivation), fraction);
        if (reach * scale > static_cast<double>(kLaneLimit)) continue;
        for (std::size_t index = 0; index < table.size(); ++index) {
            integer_table[index] = static_cast<std::int16_t>(std::lround(table[index] * scale));
        }
        for (std::size_t index = 0; index < bias.size(); ++index) {
            integer_bias[index] = static_cast<std::int16_t>(std::lround(bias[index] * scale));
        }
        if (integer_accumulator_bound(layout, width, integer_table, integer_bias) <= kLaneLimit) {
            return static_cast<std::uint8_t>(fraction);
        }
    }
    throw std::invalid_argument("the NNUE table can overflow an int16 accumulator at every scale");
}

std::uint8_t quantize_layer(
    const std::span<const float> weights, const std::span<const float> bias,
    std::vector<std::int8_t>& integer_weights, std::vector<std::int32_t>& integer_bias) {
    double largest = 0.0;
    for (const float weight : weights) {
        if (!std::isfinite(weight)) throw std::invalid_argument("an NNUE weight is not finite");
        largest = std::max(largest, std::abs(static_cast<double>(weight)));
    }
    if (largest > kWeightLimit) {
        throw std::invalid_argument("an NNUE tail weight exceeds the int8 range at unit scale");
    }
    const int shift = largest == 0.0
        ? kMaxShift
        : std::clamp(static_cast<int>(std::floor(std::log2(kWeightLimit / largest))), 0, kMaxShift);
    const double scale = std::ldexp(1.0, shift);
    integer_weights.resize(weights.size());
    for (std::size_t index = 0; index < weights.size(); ++index) {
        integer_weights[index] = static_cast<std::int8_t>(std::lround(weights[index] * scale));
    }
    integer_bias.resize(bias.size());
    for (std::size_t index = 0; index < bias.size(); ++index) {
        const double value = std::nearbyint(bias[index] * kActivation * scale);
        if (!(std::abs(value) < static_cast<double>(std::numeric_limits<std::int32_t>::max()))) {
            throw std::invalid_argument("an NNUE tail bias exceeds the int32 range");
        }
        integer_bias[index] = static_cast<std::int32_t>(value);
    }
    return static_cast<std::uint8_t>(shift);
}

bool layer_fits(
    const std::span<const std::int8_t> weights, const std::span<const std::int32_t> bias,
    const std::size_t inputs) {
    for (std::size_t unit = 0; unit < bias.size(); ++unit) {
        std::int64_t bound = std::abs(static_cast<std::int64_t>(bias[unit]));
        for (std::size_t input = 0; input < inputs; ++input) {
            bound += kActivation * std::abs(static_cast<std::int64_t>(weights[unit * inputs + input]));
        }
        if (bound > std::numeric_limits<std::int32_t>::max()) return false;
    }
    return true;
}

bool rows_fit(const std::span<const std::int16_t> rows, const std::size_t width) {
    for (std::size_t begin = 0; begin < rows.size(); begin += width) {
        std::int64_t bound = 0;
        for (std::size_t lane = 0; lane < width; ++lane) {
            bound += kActivation * std::abs(static_cast<std::int64_t>(rows[begin + lane]));
        }
        if (bound > std::numeric_limits<std::int32_t>::max()) return false;
    }
    return true;
}

std::uint8_t quantize_rows(const std::span<const float> rows, const std::size_t width,
                           std::vector<std::int16_t>& integer_rows) {
    double largest = 0.0, widest = 0.0;
    for (std::size_t begin = 0; begin < rows.size(); begin += width) {
        double total = 0.0;
        for (std::size_t lane = 0; lane < width; ++lane) {
            const double value = rows[begin + lane];
            if (!std::isfinite(value)) throw std::invalid_argument("an NNUE weight is not finite");
            largest = std::max(largest, std::abs(value));
            total += std::abs(value);
        }
        widest = std::max(widest, total);
    }
    integer_rows.resize(rows.size());
    for (int shift = kMaxShift; shift >= 0; --shift) {
        const double scale = std::ldexp(1.0, shift);
        if (largest * scale > static_cast<double>(kLaneLimit)
            || widest * scale * kActivation > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
            continue;
        }
        for (std::size_t index = 0; index < rows.size(); ++index) {
            integer_rows[index] = static_cast<std::int16_t>(std::lround(rows[index] * scale));
        }
        if (rows_fit(integer_rows, width)) return static_cast<std::uint8_t>(shift);
    }
    throw std::invalid_argument("NNUE choice rows exceed the integer range at every scale");
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
constexpr std::uint32_t kTileLanes = 256;

// Keep a tile of the accumulator in registers across sparse rows. Prefetch the
// next source cache lines by row ID; only the clipped sum is stored. The loader's
// absolute lane bound guarantees every intermediate int16 sum is representable.
__attribute__((target("avx2")))
static void accumulate_tiles(const std::int16_t* table, const std::int16_t* bias,
                             const std::uint16_t* rows, std::size_t count, std::uint32_t width,
                             int fraction, std::int16_t* active) {
    for (std::uint32_t base = 0; base < width; base += kTileLanes) {
        __m256i sums[kTileLanes / 16];
        for (std::size_t i = 0; i < kTileLanes / 16; ++i) {
            sums[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + base + 16 * i));
        }
        for (std::size_t r = 0; r < count; ++r) {
            if (r + 4 < count) {
                const auto* next = table + static_cast<std::size_t>(rows[r + 4]) * width + base;
                for (std::size_t i = 0; i < kTileLanes; i += 32) {
                    _mm_prefetch(reinterpret_cast<const char*>(next + i), _MM_HINT_T0);
                }
            }
            const auto* row = table + static_cast<std::size_t>(rows[r]) * width + base;
            for (std::size_t i = 0; i < kTileLanes / 16; ++i) {
                sums[i] = _mm256_add_epi16(sums[i], _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(row + 16 * i)));
            }
        }
        for (std::size_t i = 0; i < kTileLanes / 16; ++i) {
            const auto shifted = _mm256_sra_epi16(sums[i], _mm_cvtsi32_si128(fraction));
            const auto clipped = _mm256_min_epi16(_mm256_max_epi16(shifted, _mm256_setzero_si256()),
                                                  _mm256_set1_epi16(kActivation));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(active + base + 16 * i), clipped);
        }
    }
}
#endif

void accumulate(const std::int16_t* table, const std::int16_t* bias, const std::uint16_t* rows,
                const std::size_t count, const std::uint32_t width, const int fraction,
                std::int16_t* __restrict active) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (width % kTileLanes == 0 && __builtin_cpu_supports("avx2")) {
        accumulate_tiles(table, bias, rows, count, width, fraction, active);
        return;
    }
#endif
    std::memcpy(active, bias, width * sizeof(*active));
    const auto row = [&](const std::size_t index) {
        return table + static_cast<std::size_t>(rows[index]) * width;
    };
    // Stream four sparse rows per pass over the destination. The validated absolute
    // lane bound covers every partial sum; only the final sum is shifted and clipped.
    std::size_t index = 0;
    for (; index + 4 <= count; index += 4) {
        const auto *a = row(index), *b = row(index + 1), *c = row(index + 2), *d = row(index + 3);
        for (std::uint32_t lane = 0; lane < width; ++lane) {
            active[lane] = static_cast<std::int16_t>(active[lane] + a[lane] + b[lane] + c[lane] + d[lane]);
        }
    }
    for (; index < count; ++index) {
        const auto* source = row(index);
        for (std::uint32_t lane = 0; lane < width; ++lane) {
            active[lane] = static_cast<std::int16_t>(active[lane] + source[lane]);
        }
    }
    for (std::uint32_t lane = 0; lane < width; ++lane) active[lane] = clip(active[lane] >> fraction);
}

void write_text(std::ofstream& out, const std::string_view text, const std::size_t bytes) {
    if (text.size() > bytes) throw std::logic_error("an NNUE header field does not fit");
    std::string field(bytes, '\0');
    std::copy(text.begin(), text.end(), field.begin());
    out.write(field.data(), static_cast<std::streamsize>(bytes));
}

void expect_text(std::ifstream& in, const std::string_view text, const std::size_t bytes,
                 const char* what) {
    std::string field(bytes, '\0');
    in.read(field.data(), static_cast<std::streamsize>(bytes));
    std::string expected(bytes, '\0');
    std::copy(text.begin(), text.end(), expected.begin());
    if (!in || field != expected) {
        throw std::invalid_argument(std::string("NNUE weights file has another ") + what);
    }
}

}  // namespace cppsml::nnue_internal
