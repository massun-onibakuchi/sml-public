#pragma once

#include "cppsml/nnue/rows.hpp"
#include "cppsml/nnue/network.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cppsml::nnue_internal {

static_assert(std::endian::native == std::endian::little, "NNUE weight files are little-endian");

inline constexpr std::size_t kContractBytes = 32;
inline constexpr std::size_t kDigestBytes = 64;
inline constexpr std::int64_t kLaneLimit = std::numeric_limits<std::int16_t>::max();
inline constexpr std::int32_t kWeightLimit = std::numeric_limits<std::int8_t>::max();
inline constexpr std::int32_t kActivation = kNnueActivation;
// No int8 precision gain above 2^14.
inline constexpr int kMaxShift = 14;
// Beyond 7 bits a clipped lane gains nothing.
inline constexpr int kMaxFractionBits = 7;

std::int64_t integer_accumulator_bound(
    const NnueRowLayout& layout, std::uint32_t width, std::span<const std::int16_t> table,
    std::span<const std::int16_t> bias);

std::int64_t nnue_accumulator_bound(const NnueWeights& weights);

// int16 at `127 << f`, `f` the most fraction bits that cannot overflow; returns `f`.
std::uint8_t quantize_accumulator(
    const NnueRowLayout& layout, std::uint32_t width, std::span<const float> table,
    std::span<const float> bias, std::vector<std::int16_t>& integer_table,
    std::vector<std::int16_t>& integer_bias);

// Largest power-of-two scale fitting int8; biases at `127` times it; returns the shift.
std::uint8_t quantize_layer(
    std::span<const float> weights, std::span<const float> bias,
    std::vector<std::int8_t>& integer_weights, std::vector<std::int32_t>& integer_bias);

// Bound: `|bias| + 127 * sum |weights|`.
bool layer_fits(std::span<const std::int8_t> weights, std::span<const std::int32_t> bias,
                std::size_t inputs);

// Entries fit int16, dot products with [0, 127] fit int32; returns the shift.
std::uint8_t quantize_rows(std::span<const float> rows, std::size_t width,
                           std::vector<std::int16_t>& integer_rows);
bool rows_fit(std::span<const std::int16_t> rows, std::size_t width);

// `active = clamp((bias + sum rows) >> fraction, 0, 127)`.
void accumulate(const std::int16_t* table, const std::int16_t* bias, const std::uint16_t* rows,
                std::size_t count, std::uint32_t width, int fraction, std::int16_t* active);

inline std::int32_t dot(const std::int16_t* left, const std::int16_t* right, const std::uint32_t count) {
    std::int32_t sum = 0;
    for (std::uint32_t index = 0; index < count; ++index) {
        sum += static_cast<std::int32_t>(left[index]) * right[index];
    }
    return sum;
}

inline std::int16_t clip(const std::int32_t value) {
    return static_cast<std::int16_t>(std::clamp(value, 0, kActivation));
}

template <typename T>
void write(std::ofstream& out, const std::vector<T>& values) {
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(T)));
}

template <typename T>
void read(std::ifstream& in, std::vector<T>& values, const std::size_t count) {
    values.resize(count);
    in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) throw std::invalid_argument("NNUE weights file is truncated");
}

void write_text(std::ofstream& out, std::string_view text, std::size_t bytes);
void expect_text(std::ifstream& in, std::string_view text, std::size_t bytes, const char* what);

}  // namespace cppsml::nnue_internal
