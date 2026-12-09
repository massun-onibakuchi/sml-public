#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/nnue/rows.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cppsml {

// `sml-nnue-value-v1` (docs/specs/nnue.md#value):
//
//   accumulator_j = bias + sum of frame j's rows       int16, scale 127 << f
//   active_j      = clamp(accumulator_j >> f, 0, 127)
//   score_j       = tail(active_j, mean of other frames' active)     int32
//   share         = softmax over frames of score / (127 << shift[2])
//
// Tail is shared by all frames, so the net is seat-count independent.
inline constexpr std::string_view kNnueValueContract = "sml-nnue-value-v1";

inline constexpr std::uint32_t kNnueMaxWidth = 2048;
inline constexpr std::uint32_t kNnueMaxHidden = 256;
inline constexpr std::int32_t kNnueActivation = 127;

// Tail layer `i` weights scaled by `2^shifts[i]`, biases by `127 << shifts[i]`; first tail
// layer reads own lanes, then pooled lanes.
struct NnueWeights {
    std::uint8_t seat_offsets{};
    std::uint32_t width{};
    std::uint32_t hidden1{};
    std::uint32_t hidden2{};
    std::uint8_t fraction_bits{};
    std::array<std::uint8_t, 3> shifts{};
    std::vector<std::int16_t> table;    // [rows, width]
    std::vector<std::int16_t> bias;     // [width]
    std::vector<std::int8_t> weights1;  // [hidden1, 2 * width]
    std::vector<std::int32_t> bias1;    // [hidden1]
    std::vector<std::int8_t> weights2;  // [hidden2, hidden1]
    std::vector<std::int32_t> bias2;    // [hidden2]
    std::vector<std::int8_t> weights3;  // [hidden2]
    std::int32_t bias3{};
    bool operator==(const NnueWeights&) const = default;
};

// Unrounded, in activation units. Spans borrowed for the call.
struct NnueFloatWeights {
    std::uint8_t seat_offsets{};
    std::uint32_t width{};
    std::uint32_t hidden1{};
    std::uint32_t hidden2{};
    std::span<const float> table;
    std::span<const float> bias;
    std::span<const float> weights1;
    std::span<const float> bias1;
    std::span<const float> weights2;
    std::span<const float> bias2;
    std::span<const float> weights3;
    float bias3{};
};

// Tail layers: largest power-of-two scale fitting int8; table: most fraction bits with no int16
// accumulator overflow. Throws on non-finite weight, shape mismatch, no fitting scale, or int32
// overflow.
NnueWeights quantize_nnue(const NnueFloatWeights& weights);

struct NnueQuantization {
    std::uint8_t fraction_bits{};
    std::array<std::uint8_t, 3> shifts{};
    std::int64_t accumulator_bound{};
    std::string catalog_sha256;
};

NnueQuantization write_nnue_weights(
    const NnueFloatWeights& weights,
    const std::string& catalog_path,
    const std::string& output_path);

// Stateless; thread-safe.
class NnueNetwork {
public:
    // Throws on shape mismatch, bound beyond int16, or tail beyond int32.
    NnueNetwork(NnueWeights weights, Catalog catalog);
    static NnueNetwork load(const std::filesystem::path& path, const Catalog& catalog);

    const NnueWeights& weights() const noexcept { return weights_; }
    const NnueRowLayout& layout() const noexcept { return layout_; }
    const Catalog& catalog() const noexcept { return catalog_; }

    // `frames` from `extract_nnue_rows` on this network's layout; entries past seat count are zero.
    std::array<std::int32_t, kMaxPlayers> scores(const NnueFrames& frames) const;
    // Indexed by physical seat; sums to one.
    std::array<float, kMaxPlayers> win_shares(const PlayerView& view) const;
    std::array<float, kMaxPlayers> win_shares(const PlayerView& view, const NnueFrames& frames) const;

private:
    NnueWeights weights_;
    NnueRowLayout layout_;
    Catalog catalog_;
};

}  // namespace cppsml
