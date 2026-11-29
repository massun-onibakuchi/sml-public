#include "cppsml/nnue/policy.hpp"

#include "arithmetic_internal.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace cppsml {
namespace {

using namespace nnue_internal;

constexpr std::string_view kMagic = "SMLNNUP1";
constexpr std::uint32_t kMaxWidth = 4096;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// The loader bounds the sum of absolute products in int32, including partial sums.
__attribute__((target("avx2")))
std::int32_t policy_dot_avx2(const std::int16_t* a, const std::int16_t* b, std::uint32_t width) {
    __m256i sums = _mm256_setzero_si256();
    std::uint32_t i = 0;
    for (; i + 16 <= width; i += 16) {
        const auto left = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const auto right = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(left, right));
    }
    auto halves = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    halves = _mm_hadd_epi32(halves, halves);
    halves = _mm_hadd_epi32(halves, halves);
    return _mm_cvtsi128_si32(halves) + dot(a + i, b + i, width - i);
}
#elif defined(__wasm_simd128__)
std::int32_t policy_dot_wasm(const std::int16_t* a, const std::int16_t* b, std::uint32_t width) {
    v128_t sums = wasm_i32x4_splat(0);
    std::uint32_t i = 0;
    for (; i + 8 <= width; i += 8) {
        sums = wasm_i32x4_add(sums, wasm_i32x4_dot_i16x8(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    }
    return wasm_i32x4_extract_lane(sums, 0) + wasm_i32x4_extract_lane(sums, 1)
        + wasm_i32x4_extract_lane(sums, 2) + wasm_i32x4_extract_lane(sums, 3)
        + dot(a + i, b + i, width - i);
}
#endif

void require_width(const std::uint32_t width) {
    if (width == 0 || width > kMaxWidth) {
        throw std::invalid_argument("NNUE policy width is outside the supported range");
    }
}

// Every guarantee a network relies on: shapes, scales, and no overflow by construction.
void require_valid(const NnuePolicyWeights& weights) {
    require_width(weights.width);
    const NnueChoiceLayout layout(weights.seat_offsets);
    const std::size_t width = weights.width;
    if (weights.table.size() != layout.state().size() * width || weights.bias.size() != width
        || weights.choice_table.size() != layout.size() * width
        || weights.choice_bias.size() != layout.size()) {
        throw std::invalid_argument("NNUE policy weights do not have their layout's shape");
    }
    if (weights.fraction_bits > kMaxFractionBits || weights.choice_shift > kMaxShift) {
        throw std::invalid_argument("NNUE policy weights carry a scale outside the supported range");
    }
    if (integer_accumulator_bound(layout.state(), weights.width, weights.table, weights.bias) > kLaneLimit) {
        throw std::invalid_argument("the NNUE policy table can overflow an int16 accumulator");
    }
    if (!rows_fit(weights.choice_table, weights.width)) {
        throw std::invalid_argument("an NNUE policy dot product can overflow int32");
    }
    if (!std::all_of(weights.choice_bias.begin(), weights.choice_bias.end(),
                     [](const float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("an NNUE policy choice bias is not finite");
    }
}

}  // namespace

NnuePolicyWeights quantize_nnue_policy(const NnuePolicyFloatWeights& weights) {
    require_width(weights.width);
    const NnueChoiceLayout layout(weights.seat_offsets);
    if (weights.table.size() != layout.state().size() * weights.width || weights.bias.size() != weights.width
        || weights.choice_table.size() != layout.size() * weights.width
        || weights.choice_bias.size() != layout.size()) {
        throw std::invalid_argument("NNUE policy weights do not have their layout's shape");
    }
    NnuePolicyWeights out;
    out.seat_offsets = weights.seat_offsets;
    out.width = weights.width;
    out.fraction_bits = quantize_accumulator(layout.state(), weights.width, weights.table, weights.bias,
                                             out.table, out.bias);
    out.choice_shift = quantize_rows(weights.choice_table, weights.width, out.choice_table);
    out.choice_bias.assign(weights.choice_bias.begin(), weights.choice_bias.end());
    require_valid(out);
    return out;
}

void save_nnue_policy(const NnuePolicyWeights& weights, const Catalog& catalog,
                      const std::filesystem::path& path) {
    require_valid(weights);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write(kMagic.data(), static_cast<std::streamsize>(kMagic.size()));
    write_text(out, kNnuePolicyContract, kContractBytes);
    write_text(out, kNnueRowContract, kContractBytes);
    write_text(out, kNnueChoiceRowContract, kContractBytes);
    write_text(out, catalog.payload_sha256(), kDigestBytes);
    write(out, std::vector<std::uint32_t>{weights.seat_offsets, weights.width, weights.fraction_bits,
                                          weights.choice_shift});
    write(out, weights.table);
    write(out, weights.bias);
    write(out, weights.choice_table);
    write(out, weights.choice_bias);
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

NnuePolicyNetwork::NnuePolicyNetwork(NnuePolicyWeights weights, Catalog catalog)
    : weights_(std::move(weights)), layout_(weights_.seat_offsets), catalog_(std::move(catalog)) {
    require_valid(weights_);
}

NnuePolicyNetwork NnuePolicyNetwork::load(const std::filesystem::path& path, const Catalog& catalog) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot read " + path.string());
    expect_text(in, kMagic, kMagic.size(), "format");
    expect_text(in, kNnuePolicyContract, kContractBytes, "policy contract");
    expect_text(in, kNnueRowContract, kContractBytes, "row contract");
    expect_text(in, kNnueChoiceRowContract, kContractBytes, "choice row contract");
    expect_text(in, catalog.payload_sha256(), kDigestBytes, "catalog");
    std::vector<std::uint32_t> header;
    read(in, header, 4);
    if (!supported_player_count(static_cast<std::uint8_t>(std::min<std::uint32_t>(header[0], 255)))
        || header[1] == 0 || header[1] > kMaxWidth || header[2] > kMaxFractionBits || header[3] > kMaxShift) {
        throw std::invalid_argument("NNUE policy weights file has an invalid header");
    }
    NnuePolicyWeights weights;
    weights.seat_offsets = static_cast<std::uint8_t>(header[0]);
    weights.width = header[1];
    weights.fraction_bits = static_cast<std::uint8_t>(header[2]);
    weights.choice_shift = static_cast<std::uint8_t>(header[3]);
    const NnueChoiceLayout layout(weights.seat_offsets);
    read(in, weights.table, layout.state().size() * weights.width);
    read(in, weights.bias, weights.width);
    read(in, weights.choice_table, layout.size() * weights.width);
    read(in, weights.choice_bias, layout.size());
    if (in.peek() != std::ifstream::traits_type::eof()) {
        throw std::invalid_argument("NNUE policy weights file has trailing bytes");
    }
    return NnuePolicyNetwork(std::move(weights), catalog);
}

void NnuePolicyNetwork::logits(const PlayerView& view, const std::span<const TurnChoice> choices,
                               std::vector<float>& out) const {
    NnueFrames frames;
    extract_nnue_rows(view, catalog_, layout_.state(), frames);
    logits(view, choices, frames.frames[0], out);
}

void NnuePolicyNetwork::logits(const PlayerView& view, const std::span<const TurnChoice> choices,
                               const NnueFrame& actor_frame, std::vector<float>& out) const {
    const std::uint32_t width = weights_.width;
    const std::size_t rows = layout_.size();
    // Per-thread scratch: clipped accumulator and each row's score with the call that
    // computed it, so a row shared by several choices is scored once per call.
    struct Scratch {
        std::vector<std::int16_t> active;
        std::vector<float> score;
        std::vector<std::uint64_t> stamp;
        std::uint64_t call{};
        NnueChoiceRows choice_rows;
    };
    thread_local Scratch scratch;
    if (scratch.active.size() < width) scratch.active.resize(width);
    if (scratch.score.size() < rows) scratch.score.resize(rows), scratch.stamp.resize(rows, 0);
    const std::uint64_t call = ++scratch.call;

    accumulate(weights_.table.data(), weights_.bias.data(), actor_frame.rows.data(), actor_frame.count,
               width, weights_.fraction_bits, scratch.active.data());
    const std::int16_t* const h = scratch.active.data();
    const double unit = 1.0 / std::ldexp(static_cast<double>(kActivation), weights_.choice_shift);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const auto choice_dot = __builtin_cpu_supports("avx2") ? policy_dot_avx2 : dot;
#elif defined(__wasm_simd128__)
    constexpr auto choice_dot = policy_dot_wasm;
#else
    constexpr auto choice_dot = dot;
#endif
    const auto score = [&](const std::size_t row) {
        if (scratch.stamp[row] != call) {
            scratch.stamp[row] = call;
            scratch.score[row] = static_cast<float>(
                weights_.choice_bias[row] + choice_dot(weights_.choice_table.data() + row * width, h, width) * unit);
        }
        return scratch.score[row];
    };

    extract_nnue_choice_rows(view, choices, catalog_, layout_, scratch.choice_rows);
    const NnueChoiceRows& choice_rows = scratch.choice_rows;
    out.assign(choices.size(), 0.0F);
    for (std::size_t index = 0; index < choices.size(); ++index) {
        float logit = 0.0F;
        for (std::uint32_t entry = choice_rows.offsets[index]; entry < choice_rows.offsets[index + 1]; ++entry) {
            const std::int32_t code = choice_rows.entries[entry];
            logit += code > 0 ? score(static_cast<std::size_t>(code - 1)) : -score(static_cast<std::size_t>(-code - 1));
        }
        out[index] = logit;
    }
}

NnuePolicyQuantization write_nnue_policy_weights(
    const NnuePolicyFloatWeights& weights,
    const std::string& catalog_path,
    const std::string& output_path) {
    const Catalog catalog = Catalog::load(catalog_path);
    const NnuePolicyWeights integers = quantize_nnue_policy(weights);
    save_nnue_policy(integers, catalog, output_path);
    return {integers.fraction_bits, integers.choice_shift,
            nnue_internal::integer_accumulator_bound(NnueRowLayout(integers.seat_offsets), integers.width,
                                                     integers.table, integers.bias),
            catalog.payload_sha256()};
}

}  // namespace cppsml
