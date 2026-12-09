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

// `sml-nnue-policy-v1` (docs/specs/nnue.md#policy):
//
//   h        = clamp((bias + sum of actor frame's rows) >> f, 0, 127)
//   score(r) = choice_bias[r] + <choice_table[r], h> / (127 << choice_shift)
//   logit(a) = sum over a's choice rows r of sign(r) * score(r)
//
// Dot products int32 (provably in range); scores and logits float.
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

// Unrounded, activation units; spans borrowed.
struct NnuePolicyFloatWeights {
    std::uint8_t seat_offsets{};
    std::uint32_t width{};
    std::span<const float> table;
    std::span<const float> bias;
    std::span<const float> choice_table;
    std::span<const float> choice_bias;
};

// State table as `quantize_nnue`; choice table at the largest power-of-two scale keeping dot
// products in int32.
NnuePolicyWeights quantize_nnue_policy(const NnuePolicyFloatWeights& weights);

struct NnuePolicyQuantization {
    std::uint8_t fraction_bits{};
    std::uint8_t choice_shift{};
    std::int64_t accumulator_bound{};
    std::string catalog_sha256;
};

NnuePolicyQuantization write_nnue_policy_weights(
    const NnuePolicyFloatWeights& weights,
    const std::string& catalog_path,
    const std::string& output_path);

// Stateless; thread-safe.
class NnuePolicyNetwork {
public:
    NnuePolicyNetwork(NnuePolicyWeights weights, Catalog catalog);
    static NnuePolicyNetwork load(const std::filesystem::path& path, const Catalog& catalog);

    const NnuePolicyWeights& weights() const noexcept { return weights_; }
    const NnueChoiceLayout& layout() const noexcept { return layout_; }
    const Catalog& catalog() const noexcept { return catalog_; }

    // `actor_frame`: frame 0 (`extract_nnue_rows` on `layout().state()`).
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
