#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace cppsml {

// `sml-nnue-rows-v1` (docs/specs/nnue.md#state-rows): one frame per seat; frame `j` is seat
// `(actor + j) mod N`, seat facts indexed by offset from it. One row per fact. Needs
// `seat_offsets >= N`; narrower layouts are per-family prefixes of wider ones.
inline constexpr std::string_view kNnueRowContract = "sml-nnue-rows-v1";

// Saturation caps, not validity limits.
inline constexpr std::uint32_t kNnuePrestigeCap = 20;
inline constexpr std::uint32_t kNnueBonusCap = 7;
inline constexpr std::uint32_t kNnueGemCap = 7;
inline constexpr std::uint32_t kNnueGoldCap = 5;
inline constexpr std::uint32_t kNnueHandCap = 13;
inline constexpr std::uint32_t kNnuePurchaseCap = 20;
inline constexpr std::uint32_t kNnueReserveCap = kReserveSlotsPerPlayer;
inline constexpr std::uint32_t kNnueNobleCountCap = 3;
inline constexpr std::uint32_t kNnuePowerCap = 10;
inline constexpr std::uint32_t kNnueDeficitRows = 8;
// Band = count of these sizes reached.
inline constexpr std::array<std::uint32_t, 7> kNnueDeckBands{1, 2, 4, 8, 16, 24, 32};

enum class NnueFamily : std::uint8_t {
    SeatCount,
    BuyingPower,
    // Gold is color 5.
    Bank,
    Deck,
    Noble,
    Turn,
    Market,
    // Identified (offset, card); hidden (offset, tier, count); own concealed (offset, count).
    Reserve,
    CardRelation,
    NobleRelation,
};
inline constexpr std::size_t kNnueFamilyCount = 10;
std::string_view nnue_family_name(NnueFamily family);

enum class NnueSeatVariable : std::uint8_t {
    Prestige, Bonus, Gem, Gold, Hand, Purchases, Reserves, Nobles,
};
enum class NnueReserveVariable : std::uint8_t { Identity, HiddenTierCount, ConcealedCount };
// `value`: offset for `*Offset`, seat count for `SeatCount`. `ToMove`/`Final*`: frame's seat
// still moves (or moved) this round / final round.
enum class NnueTurnVariable : std::uint8_t {
    ActorOffset, StarterOffset, SeatCount, ToMove, FinalToMove, FinalMoved, Final, Cleanup,
};
enum class NnueCardZone : std::uint8_t { Market, Reserve };

// Absent fields -1. One active row per `group`; at most `pool_capacity` groups per `pool` per
// frame. `ordered`: rows are ascending values of one count.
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
    explicit NnueRowLayout(std::uint8_t seat_offsets);

    std::uint8_t seat_offsets() const noexcept { return seat_offsets_; }
    std::uint32_t size() const noexcept { return size_; }
    std::uint32_t base(const NnueFamily family) const noexcept {
        return base_[static_cast<std::size_t>(family)];
    }
    std::vector<NnueRowInfo> rows() const;

    bool operator==(const NnueRowLayout&) const = default;

private:
    std::uint8_t seat_offsets_{};
    std::uint32_t size_{};
    std::array<std::uint32_t, kNnueFamilyCount> base_{};
};

// Upper bound on active rows per frame at four seats.
inline constexpr std::size_t kNnueMaxActiveRows = 224;

struct NnueFrame {
    std::uint16_t count{};
    std::array<std::uint16_t, kNnueMaxActiveRows> rows{};
};

// Rows within a frame are distinct, unordered.
struct NnueFrames {
    std::uint8_t count{};
    std::array<NnueFrame, kMaxPlayers> frames{};
};

// MAIN or CLEANUP decision, 2..`layout.seat_offsets()` seats. Unidentified reserves map to
// their tier.
void extract_nnue_rows(
    const PlayerView& view, const Catalog& catalog, const NnueRowLayout& layout, NnueFrames& out);

}  // namespace cppsml
