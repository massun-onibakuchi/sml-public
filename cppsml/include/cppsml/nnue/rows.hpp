#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace cppsml {

// `sml-nnue-rows-v1`: the sparse input of the NNUE-form evaluator
// (docs/specs/nnue.md#state-rows). A decision, as one seat sees it, becomes one *frame* per
// seated seat: the set of table rows that are active when the view is indexed around that
// seat. Frame `j` belongs to seat `(actor + j) mod N`; inside a frame every seat-indexed
// fact is addressed by its *offset* from the frame's seat (0 the seat itself, 1 the next
// to move after it). Every frame holds the same knowledge, the view's. A row is one fact,
// so a frame activates at most one row per count and one per card relation: the first
// layer costs one table row per fact.
//
// The layout is a function of `seat_offsets`, the number of offsets its tables hold. A
// table of two offsets is a prefix-compatible sub-layout of a wider one per family; a
// frame of an `N`-seat decision needs `seat_offsets >= N`.
inline constexpr std::string_view kNnueRowContract = "sml-nnue-rows-v1";

// Saturation points, not validity limits: a count above its cap uses the cap's row.
inline constexpr std::uint32_t kNnuePrestigeCap = 20;
inline constexpr std::uint32_t kNnueBonusCap = 7;
inline constexpr std::uint32_t kNnueGemCap = 7;
inline constexpr std::uint32_t kNnueGoldCap = 5;
inline constexpr std::uint32_t kNnueHandCap = 13;
inline constexpr std::uint32_t kNnuePurchaseCap = 20;
inline constexpr std::uint32_t kNnueReserveCap = kReserveSlotsPerPlayer;
inline constexpr std::uint32_t kNnueNobleCountCap = 3;
inline constexpr std::uint32_t kNnuePowerCap = 10;
// Deficits `0 .. 7+`: eight rows per relation.
inline constexpr std::uint32_t kNnueDeficitRows = 8;
// A deck's band is how many of these sizes it has reached.
inline constexpr std::array<std::uint32_t, 7> kNnueDeckBands{1, 2, 4, 8, 16, 24, 32};

enum class NnueFamily : std::uint8_t {
    // (offset, variable, value >= 1) of a seat's counts.
    SeatCount,
    // (offset, color, bonus + gems of that color >= 1).
    BuyingPower,
    // (color, count >= 1) of the bank; gold is color 5.
    Bank,
    // (tier, size band >= 1) of a deck.
    Deck,
    // A visible noble, by id.
    Noble,
    // Seat order and phase, per frame: see `NnueTurnRow`.
    Turn,
    // A market card, by id.
    Market,
    // (offset, card id) of an identified reserve; (offset, tier, count) of reserves the
    // view cannot identify; (offset, count) of the seat's own concealed reserves.
    Reserve,
    // (offset, zone, card id, deficit): each seat against each market card, each owner
    // against each of its identified reserves.
    CardRelation,
    // (offset, noble id, deficit).
    NobleRelation,
};
inline constexpr std::size_t kNnueFamilyCount = 10;
std::string_view nnue_family_name(NnueFamily family);

// `NnueRowInfo::variable` of a `SeatCount` row.
enum class NnueSeatVariable : std::uint8_t {
    Prestige, Bonus, Gem, Gold, Hand, Purchases, Reserves, Nobles,
};
// `NnueRowInfo::variable` of a `Reserve` row.
enum class NnueReserveVariable : std::uint8_t { Identity, HiddenTierCount, ConcealedCount };
// `NnueRowInfo::variable` of a `Turn` row. `ActorOffset` and `StarterOffset` carry the
// offset in `value`, `SeatCount` the seat count. `ToMove`: the frame's seat still moves in
// this round (the actor included). `Final*`: the final round is on and the frame's seat
// still moves, or has moved; `Final`: the final round is on.
enum class NnueTurnVariable : std::uint8_t {
    ActorOffset, StarterOffset, SeatCount, ToMove, FinalToMove, FinalMoved, Final, Cleanup,
};
enum class NnueCardZone : std::uint8_t { Market, Reserve };

// What one table row means. Absent fields are -1. Rows of one `group` are mutually
// exclusive; at most `pool_capacity` groups of one `pool` are active in a frame. `value`
// is a count (`>= 1`), a deficit, a deck band or a turn operand. `ordered` marks a group
// whose rows are the successive values of one count, in ascending order: such a group may
// share parameters as increments.
struct NnueRowInfo {
    NnueFamily family{};
    std::uint8_t variable{};
    std::int8_t seat_offset{-1};
    std::int8_t zone{-1};
    std::int8_t color{-1};
    std::int8_t tier{-1};
    std::int16_t card{-1};
    std::int16_t noble{-1};
    std::int16_t value{-1};
    bool ordered{};
    std::uint32_t group{};
    std::uint32_t pool{};
    std::uint16_t pool_capacity{};
};

class NnueRowLayout {
public:
    // Throws unless `seat_offsets` is a supported seat count.
    explicit NnueRowLayout(std::uint8_t seat_offsets);

    std::uint8_t seat_offsets() const noexcept { return seat_offsets_; }
    // Rows of the table.
    std::uint32_t size() const noexcept { return size_; }
    // First row of each family.
    std::uint32_t base(const NnueFamily family) const noexcept {
        return base_[static_cast<std::size_t>(family)];
    }
    // The meaning of every row, in row order.
    std::vector<NnueRowInfo> rows() const;

    bool operator==(const NnueRowLayout&) const = default;

private:
    std::uint8_t seat_offsets_{};
    std::uint32_t size_{};
    std::array<std::uint32_t, kNnueFamilyCount> base_{};
};

// More rows than any frame activates at four seats.
inline constexpr std::size_t kNnueMaxActiveRows = 224;

struct NnueFrame {
    std::uint16_t count{};
    std::array<std::uint16_t, kNnueMaxActiveRows> rows{};
};

// The frames of one decision, frame `j` the seat `(actor + j) mod N`'s; rows within a frame
// are distinct and in no particular order.
struct NnueFrames {
    std::uint8_t count{};
    std::array<NnueFrame, kMaxPlayers> frames{};
};

// Fills `out` with the frames of `view`'s decision: any seat's knowledge of a MAIN or
// CLEANUP decision of two to `layout.seat_offsets()` seats. Reads nothing the view does not
// hold; a reserve whose identity the view lacks is its tier.
void extract_nnue_rows(
    const PlayerView& view, const Catalog& catalog, const NnueRowLayout& layout, NnueFrames& out);

}  // namespace cppsml
