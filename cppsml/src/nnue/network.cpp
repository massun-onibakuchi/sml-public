#include "cppsml/nnue/network.hpp"

#include "arithmetic_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace cppsml {
namespace {

using namespace nnue_internal;

constexpr std::string_view kMagic = "SMLNNUE1";

void clipped_layer(const std::int8_t* weights, const std::int32_t* bias, std::uint32_t units,
                   std::uint32_t inputs, int shift, const std::int8_t* input, std::int8_t* out) {
    for (std::uint32_t unit = 0; unit < units; ++unit) {
        std::int32_t sum = bias[unit];
        for (std::uint32_t i = 0; i < inputs; ++i) sum += weights[i] * input[i];
        out[unit] = static_cast<std::int8_t>(clip(sum >> shift));
        weights += inputs;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// maddubs saturates adjacent products to int16, but 2 * 127 * [-128, 127]
// fits exactly. The validated absolute layer bound covers the int32 reductions.
__attribute__((target("avx2")))
void clipped_layer_avx2(const std::int8_t* weights, const std::int32_t* bias, std::uint32_t units,
                        std::uint32_t inputs, int shift, const std::int8_t* input, std::int8_t* out) {
    // Reuse each activation vector across four outputs. Horizontal adds reduce the
    // four dot products together rather than reducing a register per output.
    std::uint32_t unit = 0;
    for (; unit + 4 <= units; unit += 4, weights += 4 * inputs) {
        __m256i sums[4]{};
        std::uint32_t i = 0;
        for (; i + 32 <= inputs; i += 32) {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
            for (int j = 0; j < 4; ++j) {
                const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + j * inputs + i));
                const auto pairs = _mm256_maddubs_epi16(a, b);
                sums[j] = _mm256_add_epi32(sums[j], _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
            }
        }
        const auto halves = _mm256_hadd_epi32(_mm256_hadd_epi32(sums[0], sums[1]),
                                             _mm256_hadd_epi32(sums[2], sums[3]));
        auto total = _mm_add_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
        total = _mm_add_epi32(total, _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias + unit)));
        if (i < inputs) {
            std::int32_t remainder[4]{};
            for (int j = 0; j < 4; ++j) {
                for (auto k = i; k < inputs; ++k) remainder[j] += weights[j * inputs + k] * input[k];
            }
            total = _mm_add_epi32(total, _mm_loadu_si128(reinterpret_cast<const __m128i*>(remainder)));
        }
        const auto shifted = _mm_sra_epi32(total, _mm_cvtsi32_si128(shift));
        const auto words = _mm_packs_epi32(shifted, shifted);
        const auto bytes = _mm_max_epi8(_mm_packs_epi16(words, words), _mm_setzero_si128());
        const auto packed = _mm_cvtsi128_si32(bytes);
        std::memcpy(out + unit, &packed, sizeof(packed));
    }
    clipped_layer(weights, bias + unit, units - unit, inputs, shift, input, out + unit);
}
#endif

struct Shape {
    std::size_t rows, table, bias, weights1, bias1, weights2, bias2, weights3;
};

Shape shape_of(
    const std::uint8_t seat_offsets, const std::uint32_t width, const std::uint32_t hidden1,
    const std::uint32_t hidden2) {
    if (width == 0 || width > kNnueMaxWidth || hidden1 == 0 || hidden1 > kNnueMaxHidden
        || hidden2 == 0 || hidden2 > kNnueMaxHidden) {
        throw std::invalid_argument("NNUE layer widths are outside the supported range");
    }
    const std::size_t rows = NnueRowLayout(seat_offsets).size();
    return {rows, rows * width, width, static_cast<std::size_t>(hidden1) * 2 * width, hidden1,
            static_cast<std::size_t>(hidden2) * hidden1, hidden2, hidden2};
}

void require_shape(const bool matches) {
    if (!matches) throw std::invalid_argument("NNUE weights do not have their layout's shape");
}

void require_tail_fits(const NnueWeights& weights) {
    const std::int32_t bias3[1] = {weights.bias3};
    if (!layer_fits(weights.weights1, weights.bias1, 2 * static_cast<std::size_t>(weights.width))
        || !layer_fits(weights.weights2, weights.bias2, weights.hidden1)
        || !layer_fits(weights.weights3, bias3, weights.hidden2)) {
        throw std::invalid_argument("an NNUE tail layer can overflow int32");
    }
}

}  // namespace

NnueWeights quantize_nnue(const NnueFloatWeights& weights) {
    const Shape shape =
        shape_of(weights.seat_offsets, weights.width, weights.hidden1, weights.hidden2);
    require_shape(weights.table.size() == shape.table && weights.bias.size() == shape.bias
                  && weights.weights1.size() == shape.weights1 && weights.bias1.size() == shape.bias1
                  && weights.weights2.size() == shape.weights2 && weights.bias2.size() == shape.bias2
                  && weights.weights3.size() == shape.weights3);
    NnueWeights out;
    out.seat_offsets = weights.seat_offsets;
    out.width = weights.width;
    out.hidden1 = weights.hidden1;
    out.hidden2 = weights.hidden2;
    out.shifts[0] = quantize_layer(weights.weights1, weights.bias1, out.weights1, out.bias1);
    out.shifts[1] = quantize_layer(weights.weights2, weights.bias2, out.weights2, out.bias2);
    std::vector<std::int32_t> bias3;
    const float last_bias[1] = {weights.bias3};
    out.shifts[2] = quantize_layer(weights.weights3, last_bias, out.weights3, bias3);
    out.bias3 = bias3.front();
    require_tail_fits(out);
    out.fraction_bits = quantize_accumulator(NnueRowLayout(weights.seat_offsets), weights.width,
                                             weights.table, weights.bias, out.table, out.bias);
    return out;
}

std::int64_t nnue_accumulator_bound(const NnueWeights& weights) {
    return integer_accumulator_bound(NnueRowLayout(weights.seat_offsets), weights.width,
                                     weights.table, weights.bias);
}

void save_nnue(const NnueWeights& weights, const Catalog& catalog, const std::filesystem::path& path) {
    NnueNetwork{weights, catalog};  // a file holds only weights a network accepts
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write(kMagic.data(), static_cast<std::streamsize>(kMagic.size()));
    write_text(out, kNnueValueContract, kContractBytes);
    write_text(out, kNnueRowContract, kContractBytes);
    write_text(out, catalog.payload_sha256(), kDigestBytes);
    const std::vector<std::uint32_t> header{
        weights.seat_offsets, weights.width, weights.hidden1, weights.hidden2,
        weights.fraction_bits, weights.shifts[0], weights.shifts[1], weights.shifts[2]};
    write(out, header);
    write(out, weights.table);
    write(out, weights.bias);
    write(out, weights.weights1);
    write(out, weights.bias1);
    write(out, weights.weights2);
    write(out, weights.bias2);
    write(out, weights.weights3);
    write(out, std::vector<std::int32_t>{weights.bias3});
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

NnueNetwork::NnueNetwork(NnueWeights weights, Catalog catalog)
    : weights_(std::move(weights)), layout_(weights_.seat_offsets), catalog_(std::move(catalog)) {
    const Shape shape =
        shape_of(weights_.seat_offsets, weights_.width, weights_.hidden1, weights_.hidden2);
    require_shape(weights_.table.size() == shape.table && weights_.bias.size() == shape.bias
                  && weights_.weights1.size() == shape.weights1
                  && weights_.bias1.size() == shape.bias1
                  && weights_.weights2.size() == shape.weights2
                  && weights_.bias2.size() == shape.bias2
                  && weights_.weights3.size() == shape.weights3);
    if (weights_.fraction_bits > kMaxFractionBits
        || std::any_of(weights_.shifts.begin(), weights_.shifts.end(),
                       [](const std::uint8_t shift) { return shift > kMaxShift; })) {
        throw std::invalid_argument("NNUE weights carry a scale outside the supported range");
    }
    if (nnue_accumulator_bound(weights_) > kLaneLimit) {
        throw std::invalid_argument("the NNUE table can overflow an int16 accumulator");
    }
    require_tail_fits(weights_);
}

NnueNetwork NnueNetwork::load(const std::filesystem::path& path, const Catalog& catalog) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot read " + path.string());
    expect_text(in, kMagic, kMagic.size(), "format");
    expect_text(in, kNnueValueContract, kContractBytes, "value contract");
    expect_text(in, kNnueRowContract, kContractBytes, "row contract");
    expect_text(in, catalog.payload_sha256(), kDigestBytes, "catalog");
    std::vector<std::uint32_t> header;
    read(in, header, 8);
    if (!supported_player_count(static_cast<std::uint8_t>(std::min<std::uint32_t>(header[0], 255)))
        || header[4] > kMaxFractionBits || header[5] > kMaxShift || header[6] > kMaxShift
        || header[7] > kMaxShift) {
        throw std::invalid_argument("NNUE weights file has an invalid header");
    }
    NnueWeights weights;
    weights.seat_offsets = static_cast<std::uint8_t>(header[0]);
    weights.width = header[1];
    weights.hidden1 = header[2];
    weights.hidden2 = header[3];
    weights.fraction_bits = static_cast<std::uint8_t>(header[4]);
    for (std::size_t layer = 0; layer < 3; ++layer) {
        weights.shifts[layer] = static_cast<std::uint8_t>(header[5 + layer]);
    }
    const Shape shape =
        shape_of(weights.seat_offsets, weights.width, weights.hidden1, weights.hidden2);
    read(in, weights.table, shape.table);
    read(in, weights.bias, shape.bias);
    read(in, weights.weights1, shape.weights1);
    read(in, weights.bias1, shape.bias1);
    read(in, weights.weights2, shape.weights2);
    read(in, weights.bias2, shape.bias2);
    read(in, weights.weights3, shape.weights3);
    std::vector<std::int32_t> bias3;
    read(in, bias3, 1);
    weights.bias3 = bias3.front();
    if (in.peek() != std::ifstream::traits_type::eof()) {
        throw std::invalid_argument("NNUE weights file has trailing bytes");
    }
    return NnueNetwork(std::move(weights), catalog);
}

std::array<std::int32_t, kMaxPlayers> NnueNetwork::scores(const PlayerView& view) const {
    NnueFrames frames;
    extract_nnue_rows(view, catalog_, layout_, frames);
    return scores(frames);
}

std::array<std::int32_t, kMaxPlayers> NnueNetwork::scores(const NnueFrames& frames) const {
    const std::uint32_t seats = frames.count;
    const std::uint32_t width = weights_.width;

    // Two-seat scoring reads the other frame directly; only larger games need pooled lanes.
    thread_local std::vector<std::int16_t> scratch;
    const std::size_t frame_lanes = static_cast<std::size_t>(seats) * width;
    const std::size_t needed = seats > 2 ? 2 * frame_lanes : frame_lanes;
    if (scratch.size() < needed) scratch.resize(needed);
    std::int16_t* const active = scratch.data();
    std::int16_t* const pooled = active + frame_lanes;
    for (std::uint32_t frame = 0; frame < seats; ++frame) {
        const NnueFrame& rows = frames.frames[frame];
        accumulate(weights_.table.data(), weights_.bias.data(), rows.rows.data(), rows.count, width,
                   weights_.fraction_bits, active + static_cast<std::size_t>(frame) * width);
    }

    // The other frames' lanes, pooled: with two seats the other frame itself.
    if (seats > 2) {
        const std::int32_t others = static_cast<std::int32_t>(seats) - 1;
        for (std::uint32_t lane = 0; lane < width; ++lane) {
            std::int32_t total = 0;
            for (std::uint32_t frame = 0; frame < seats; ++frame) {
                total += active[static_cast<std::size_t>(frame) * width + lane];
            }
            for (std::uint32_t frame = 0; frame < seats; ++frame) {
                const std::size_t at = static_cast<std::size_t>(frame) * width + lane;
                pooled[at] = static_cast<std::int16_t>((total - active[at] + others / 2) / others);
            }
        }
    }

    std::array<std::int32_t, kMaxPlayers> result{};
    std::array<std::int8_t, kNnueMaxHidden> hidden1, hidden2;
    for (std::uint32_t frame = 0; frame < seats; ++frame) {
        const std::int16_t* const own = active + static_cast<std::size_t>(frame) * width;
        const std::int16_t* const other = seats == 2
            ? active + static_cast<std::size_t>(1 - frame) * width
            : pooled + static_cast<std::size_t>(frame) * width;
        // Clipped accumulator lanes lie in [0, 127]. Pack both perspectives once,
        // then score every unit directly against its contiguous int8 weight row.
        std::array<std::int8_t, 2 * kNnueMaxWidth> input;
        std::copy_n(own, width, input.begin());
        std::copy_n(other, width, input.begin() + width);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const auto layer = __builtin_cpu_supports("avx2") ? clipped_layer_avx2 : clipped_layer;
#else
        constexpr auto layer = clipped_layer;
#endif
        layer(weights_.weights1.data(), weights_.bias1.data(), weights_.hidden1, 2 * width,
              weights_.shifts[0], input.data(), hidden1.data());
        layer(weights_.weights2.data(), weights_.bias2.data(), weights_.hidden2, weights_.hidden1,
              weights_.shifts[1], hidden1.data(), hidden2.data());
        auto score = weights_.bias3;
        for (std::uint32_t i = 0; i < weights_.hidden2; ++i) score += weights_.weights3[i] * hidden2[i];
        result[frame] = score;
    }
    return result;
}

std::array<float, kMaxPlayers> NnueNetwork::win_shares(const PlayerView& view) const {
    NnueFrames frames;
    extract_nnue_rows(view, catalog_, layout_, frames);
    return win_shares(view, frames);
}

std::array<float, kMaxPlayers> NnueNetwork::win_shares(const PlayerView& view, const NnueFrames& frames) const {
    const std::array<std::int32_t, kMaxPlayers> frame_scores = scores(frames);
    const std::uint32_t seats = view.state().player_count;
    const double unit = std::ldexp(static_cast<double>(kNnueActivation), weights_.shifts[2]);
    const std::int32_t best = *std::max_element(frame_scores.begin(), frame_scores.begin() + seats);
    std::array<double, kMaxPlayers> weight{};
    double total = 0.0;
    for (std::uint32_t frame = 0; frame < seats; ++frame) {
        const double gap = static_cast<double>(frame_scores[frame]) - static_cast<double>(best);
        weight[frame] = std::exp(gap / unit);
        total += weight[frame];
    }
    std::array<float, kMaxPlayers> shares{};
    for (std::uint32_t frame = 0; frame < seats; ++frame) {
        shares[(view.actor() + frame) % seats] = static_cast<float>(weight[frame] / total);
    }
    return shares;
}

NnueQuantization write_nnue_weights(
    const NnueFloatWeights& weights,
    const std::string& catalog_path,
    const std::string& output_path) {
    const Catalog catalog = Catalog::load(catalog_path);
    const NnueWeights integers = quantize_nnue(weights);
    save_nnue(integers, catalog, output_path);
    return {integers.fraction_bits, integers.shifts, nnue_accumulator_bound(integers),
            catalog.payload_sha256()};
}

}  // namespace cppsml
