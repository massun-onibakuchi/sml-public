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

// `sml-nnue-value-v1` (docs/specs/nnue.md#value): a value network whose first layer is a
// sum of table rows, one accumulator per frame, and whose tail is integer arithmetic.
//
//   accumulator_j = bias + sum of the table rows of frame j              int16, scale 127 << f
//   active_j      = clamp(accumulator_j >> f, 0, 127)
//   score_j       = tail(active_j, mean of the other frames' active)     int32
//   share         = softmax over frames of score / (127 << shift[2])
//
// The tail is two clipped layers and a linear output, shared by every frame, so nothing in
// the network depends on the seat count: `share[j]` is the expected win share of seat
// `(actor + j) mod N`.
inline constexpr std::string_view kNnueValueContract = "sml-nnue-value-v1";

// The widest accumulator a network may have.
inline constexpr std::uint32_t kNnueMaxWidth = 2048;
inline constexpr std::uint32_t kNnueMaxHidden = 256;
// The activation unit: a clipped activation of one.
inline constexpr std::int32_t kNnueActivation = 127;

// Integer weights. Tail weights of layer `i` are scaled by `2^shifts[i]`, its biases by
// `127 << shifts[i]`; the first tail layer reads the frame's own lanes, then the pooled
// lanes of the other frames.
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

// The same network before rounding, in activation units: an accumulator of 1.0 is one
// clipped activation. Spans are borrowed for the call.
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

// Rounds a float network to integers: each tail layer at the largest power-of-two scale
// its largest weight allows in int8, the table at the most fraction bits for which no frame
// of any decision can overflow an int16 accumulator. Throws when a weight is not finite,
// a shape disagrees with the layout, no scale fits, or a tail unit could leave int32.
NnueWeights quantize_nnue(const NnueFloatWeights& weights);

// The largest accumulator magnitude any frame can reach, over all lanes: per lane the bias
// plus, per pool of the row layout, its `pool_capacity` largest group maxima.
std::int64_t nnue_accumulator_bound(const NnueWeights& weights);

// A weights file: the row and model contracts, the catalog digest the rows index, the
// shapes and the arrays, little-endian.
void save_nnue(const NnueWeights& weights, const Catalog& catalog, const std::filesystem::path& path);

// The integer scales `write_nnue_weights` chose, the accumulator bound they leave, and the
// digest of the catalog the file is bound to.
struct NnueQuantization {
    std::uint8_t fraction_bits{};
    std::array<std::uint8_t, 3> shifts{};
    std::int64_t accumulator_bound{};
    std::string catalog_sha256;
};

// Rounds `weights` to integers (`quantize_nnue`) and writes them to `output_path` for the
// catalog at `catalog_path`.
NnueQuantization write_nnue_weights(
    const NnueFloatWeights& weights,
    const std::string& catalog_path,
    const std::string& output_path);

// Evaluates decisions with one set of integer weights. Stateless between calls and safe to
// call from any number of threads.
class NnueNetwork {
public:
    // Throws unless the shapes match the row layout of `weights.seat_offsets`,
    // `nnue_accumulator_bound` fits int16, and no tail unit's bias plus its largest
    // weighted activations can leave int32.
    NnueNetwork(NnueWeights weights, Catalog catalog);
    // Reads a `save_nnue` file written for `catalog`.
    static NnueNetwork load(const std::filesystem::path& path, const Catalog& catalog);

    const NnueWeights& weights() const noexcept { return weights_; }
    const NnueRowLayout& layout() const noexcept { return layout_; }
    const Catalog& catalog() const noexcept { return catalog_; }

    // Each frame's integer score for `view`'s decision; entries past the seat count are zero.
    std::array<std::int32_t, kMaxPlayers> scores(const PlayerView& view) const;
    // The same from the decision's frames (`extract_nnue_rows` on this network's layout).
    std::array<std::int32_t, kMaxPlayers> scores(const NnueFrames& frames) const;
    // Each physical seat's expected win share, summing to one over the seated seats.
    std::array<float, kMaxPlayers> win_shares(const PlayerView& view) const;
    // The same from `view`'s frames.
    std::array<float, kMaxPlayers> win_shares(const PlayerView& view, const NnueFrames& frames) const;

private:
    NnueWeights weights_;
    NnueRowLayout layout_;
    Catalog catalog_;
};

}  // namespace cppsml
