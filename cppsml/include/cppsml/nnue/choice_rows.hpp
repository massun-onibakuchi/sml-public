#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/nnue/rows.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace cppsml {

// `sml-nnue-choice-rows-v1` (docs/specs/nnue.md#choice-rows): consequence rows = actor's frame
// after the choice's deterministic effect minus before (+1 added, -1 removed; refill card is
// chance, not a row); identity rows = kind and manner of the choice. Layout: state rows of
// `seat_offsets`, then identity rows, so indices share meaning.
inline constexpr std::string_view kNnueChoiceRowContract = "sml-nnue-choice-rows-v1";

enum class NnueChoiceFamily : std::uint8_t {
    Kind,
    TakeShape,
    BlindTier,
    // `value` 1..5+.
    GoldPaid,
    // `value` 1..3+.
    Returned,
    Noble,
    // `value` 1, or 2 for several.
    Eligible,
};
std::string_view nnue_choice_family_name(NnueChoiceFamily family);

enum class NnueChoiceKind : std::uint8_t {
    Take, ReserveVisible, ReserveBlind, BuyVisible, BuyReserved, PassForced, Cleanup,
};
inline constexpr std::size_t kNnueChoiceKindCount = 7;
enum class NnueTakeShape : std::uint8_t { Null, One, TwoDistinct, ThreeDistinct, TwoSame, WithReturn };
inline constexpr std::size_t kNnueTakeShapeCount = 6;

// Absent fields -1. `ordered`: one count's rows, ascending `value`, one `group`.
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
    // Rows below are state rows.
    std::uint32_t identity_base() const noexcept { return state_.size(); }
    std::uint32_t size() const noexcept;
    std::vector<NnueChoiceRowInfo> identity_rows() const;

    bool operator==(const NnueChoiceLayout&) const = default;

private:
    NnueRowLayout state_;
};

// Choice `i` holds `entries[offsets[i] .. offsets[i + 1])`: `+(row + 1)` added/identity, `-(row
// + 1)` removed. Buffers reused.
struct NnueChoiceRows {
    std::vector<std::uint32_t> offsets;
    std::vector<std::int32_t> entries;

    std::size_t choices() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }
};

// `choices`: legal, any order. Reads only the actor's view.
void extract_nnue_choice_rows(
    const PlayerView& view, std::span<const TurnChoice> choices, const Catalog& catalog,
    const NnueChoiceLayout& layout, NnueChoiceRows& out);

}  // namespace cppsml
