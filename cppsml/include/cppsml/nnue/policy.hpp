#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/nnue/choice_rows.hpp"
#include "cppsml/nnue/rows.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cppsml {

// `sml-nnue-policy-v1` (docs/specs/nnue.md#policy): a policy over a decision's legal
// choices from the actor's frame and the choices' rows (`sml-nnue-choice-rows-v1`).
//
//   h        = clamp((bias + sum of the table rows of the actor's frame) >> f, 0, 127)
//   score(r) = choice_bias[r] + <choice_table[r], h> / (127 << choice_shift)
//   logit(a) = sum over a's choice rows r of sign(r) * score(r)
//
// The dot products are integer and provably inside int32; a row's score and a choice's
// logit are float. The softmax of the logits is the policy (a leaf policy law).
inline constexpr std::string_view kNnuePolicyContract = "sml-nnue-policy-v1";

struct NnuePolicyWeights {
    std::uint8_t seat_offsets{};
    std::uint32_t width{};
    std::uint8_t fraction_bits{};
    std::uint8_t choice_shift{};
    std::vector<std::int16_t> table;         // [state rows, width]
    std::vector<std::int16_t> bias;          // [width]
    std::vector<std::int16_t> choice_table;  // [choice rows, width]
    std::vector<float> choice_bias;          // [choice rows]
    bool operator==(const NnuePolicyWeights&) const = default;
};

// The same network before rounding, in activation units. Spans are borrowed for the call.
struct NnuePolicyFloatWeights {
    std::uint8_t seat_offsets{};
    std::uint32_t width{};
    std::span<const float> table;
    std::span<const float> bias;
    std::span<const float> choice_table;
    std::span<const float> choice_bias;
};

// Rounds a float policy to integers: the state table as the value network's
// (`quantize_nnue`), the choice table at the largest power-of-two scale that keeps every
// row's dot product with clipped activations inside int32.
NnuePolicyWeights quantize_nnue_policy(const NnuePolicyFloatWeights& weights);

// A policy weights file: the policy, row and choice-row contracts, the catalog digest, the
// shapes and the arrays, little-endian.
void save_nnue_policy(const NnuePolicyWeights& weights, const Catalog& catalog,
                      const std::filesystem::path& path);

// The integer scales `write_nnue_policy_weights` chose, the policy table's accumulator
// bound and the catalog digest.
struct NnuePolicyQuantization {
    std::uint8_t fraction_bits{};
    std::uint8_t choice_shift{};
    std::int64_t accumulator_bound{};
    std::string catalog_sha256;
};

// Rounds `weights` to integers (`quantize_nnue_policy`) and writes them to `output_path`
// for the catalog at `catalog_path`.
NnuePolicyQuantization write_nnue_policy_weights(
    const NnuePolicyFloatWeights& weights,
    const std::string& catalog_path,
    const std::string& output_path);

// Scores choices with one set of integer policy weights. Stateless between calls and safe
// to call from any number of threads.
class NnuePolicyNetwork {
public:
    // Throws unless the shapes match the layouts of `weights.seat_offsets` and no sum can
    // overflow.
    NnuePolicyNetwork(NnuePolicyWeights weights, Catalog catalog);
    static NnuePolicyNetwork load(const std::filesystem::path& path, const Catalog& catalog);

    const NnuePolicyWeights& weights() const noexcept { return weights_; }
    const NnueChoiceLayout& layout() const noexcept { return layout_; }
    const Catalog& catalog() const noexcept { return catalog_; }

    // `out[i]` is the logit of `choices[i]`, legal choices of `view`'s decision;
    // `actor_frame` is frame 0 of the decision (`extract_nnue_rows` on `layout().state()`).
    void logits(const PlayerView& view, std::span<const TurnChoice> choices,
                const NnueFrame& actor_frame, std::vector<float>& out) const;
    void logits(const PlayerView& view, std::span<const TurnChoice> choices,
                std::vector<float>& out) const;

private:
    NnuePolicyWeights weights_;
    NnueChoiceLayout layout_;
    Catalog catalog_;
};

}  // namespace cppsml
