#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/nnue/rows.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace cppsml {

// `sml-nnue-choice-rows-v1`: a decision's legal choices as rows of the NNUE-form policy
// (docs/specs/nnue.md#choice-rows). A choice is described in the vocabulary of the state:
//
// - its *consequence rows*: the actor's frame of the decision after the choice's
//   deterministic effect, minus the actor's frame before it. Rows the effect adds count
//   +1, rows it removes -1. The effect is the primary's tokens, payment, card and reserve,
//   a noble the choice makes the actor claim, a vacated market slot and the deck card that
//   will refill it; the refilled card itself is chance and is not a row;
// - its *identity rows*: what kind of choice it is and how it is made (a take's shape, a
//   blind reservation's tier, gold paid, a cleanup's returns and noble). The card a choice
//   buys or reserves is named by its consequence rows.
//
// The layout is the state layout of `seat_offsets` offsets followed by the identity rows,
// so a choice row and a frame row with one index mean one fact.
inline constexpr std::string_view kNnueChoiceRowContract = "sml-nnue-choice-rows-v1";

// `NnueChoiceRowInfo::family` of an identity row.
enum class NnueChoiceFamily : std::uint8_t {
    // `variable`: the `NnueChoiceKind`.
    Kind,
    // `variable`: the `NnueTakeShape` of a take's gains, or `WithReturn`.
    TakeShape,
    // `tier` of a blind reservation.
    BlindTier,
    // Gold a purchase pays, `value` 1..5+.
    GoldPaid,
    // Tokens of `color` a cleanup returns, `value` 1..3+.
    Returned,
    // The noble a cleanup claims.
    Noble,
    // Visible nobles a MAIN choice makes claimable, `value` 1 or 2 (several).
    Eligible,
};
std::string_view nnue_choice_family_name(NnueChoiceFamily family);

enum class NnueChoiceKind : std::uint8_t {
    Take, ReserveVisible, ReserveBlind, BuyVisible, BuyReserved, PassForced, Cleanup,
};
inline constexpr std::size_t kNnueChoiceKindCount = 7;
enum class NnueTakeShape : std::uint8_t { Null, One, TwoDistinct, ThreeDistinct, TwoSame, WithReturn };
inline constexpr std::size_t kNnueTakeShapeCount = 6;

// What one identity row means. Absent fields are -1. `ordered` marks the rows of one
// count, ascending in `value`, in one `group`.
struct NnueChoiceRowInfo {
    NnueChoiceFamily family{};
    std::uint8_t variable{};
    std::int8_t color{-1};
    std::int8_t tier{-1};
    std::int16_t noble{-1};
    std::int16_t value{-1};
    bool ordered{};
    std::uint32_t group{};
};

class NnueChoiceLayout {
public:
    explicit NnueChoiceLayout(std::uint8_t seat_offsets);

    const NnueRowLayout& state() const noexcept { return state_; }
    // The first identity row; every row below it is a state row.
    std::uint32_t identity_base() const noexcept { return state_.size(); }
    std::uint32_t size() const noexcept;
    // The meaning of every identity row, in row order from `identity_base()`.
    std::vector<NnueChoiceRowInfo> identity_rows() const;

    bool operator==(const NnueChoiceLayout&) const = default;

private:
    NnueRowLayout state_;
};

// A decision's choices as signed rows: choice `i` holds `entries[offsets[i] ..
// offsets[i + 1])`, each `+(row + 1)` for a row it adds or an identity row and
// `-(row + 1)` for a frame row it removes. Buffers are reused between calls.
struct NnueChoiceRows {
    std::vector<std::uint32_t> offsets;
    std::vector<std::int32_t> entries;

    std::size_t choices() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }
};

// The rows of `choices`, legal choices of `view`'s decision in any order, from the
// actor's view of that decision; reads nothing the view does not hold.
void extract_nnue_choice_rows(
    const PlayerView& view, std::span<const TurnChoice> choices, const Catalog& catalog,
    const NnueChoiceLayout& layout, NnueChoiceRows& out);

}  // namespace cppsml
