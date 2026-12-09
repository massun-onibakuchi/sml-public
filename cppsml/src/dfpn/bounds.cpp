#include "game_internal.hpp"

#include "cppsml/common/purchase.hpp"
#include "cppsml/dfpn/proof.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

// Admissible bounds (docs/specs/sure-win-proof.md, "Soundness"): a bound ruling a win out is a
// refutation; one ruling every catch-up out is a proof.
namespace cppsml::internal {
namespace {

constexpr std::size_t kGold = static_cast<std::size_t>(Color::Gold);
constexpr std::uint32_t kMaxOwnTurns = 32;
constexpr int kHoldLimit = 10;

std::uint32_t ceil_div(const int value, const int divisor) {
    return value <= 0 ? 0U : static_cast<std::uint32_t>((value + divisor - 1) / divisor);
}

bool beats(const PlayerState& prover, const std::uint32_t prestige, const std::uint32_t purchased) {
    return prover.prestige > prestige
        || (prover.prestige == prestige && prover.purchased_cards < purchased);
}

// Max total weight placing items one per slot in [first, last], each at or after its release.
// Greedy (weight-descending, earliest free slot) is optimal: transversal matroid.
std::uint32_t schedule(
    const std::span<const Release> items, const std::uint32_t first, const std::uint32_t last) {
    if (last < first) return 0;
    std::array<bool, kMaxOwnTurns + 1> taken{};
    std::uint32_t free = last - first + 1;
    std::uint32_t total = 0;
    for (const Release& item : items) {
        if (free == 0) break;
        for (std::uint32_t slot = std::max(first, item.release); slot <= last; ++slot) {
            if (taken[slot]) continue;
            taken[slot] = true;
            --free;
            total += item.weight;
            break;
        }
    }
    return total;
}

// Same-color pairs in a row: each needs four in the bank, so at most `supply - 4` held before.
int consecutive_pairs(const int held, const int supply) {
    const int most = supply - 4;
    return held > most ? 0 : (most - held) / 2 + 1;
}

constexpr int kNeverBinds = 1 << 20;

}  // namespace

PurchaseResources::PurchaseResources(
    const PlayerState& player, const BoundTerms terms, const std::uint8_t gem_supply)
    : gold(player.tokens[kGold]), hold_limit(terms.hold_limit ? kHoldLimit : kNeverBinds) {
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        bonuses[color] = player.bonuses[color];
        tokens[color] = player.tokens[color];
        supply_credit[color] =
            terms.gem_supply ? gold + consecutive_pairs(tokens[color], gem_supply) : kNeverBinds;
    }
}

// Potential arguments (docs/specs/sure-win-proof.md, "Purchase releases"). `h_res`: a
// preparation turn lowers `R - g`, `r(1) + r(2) - g`, `R + r(1) - 2g` by at most 3, 2, 4
// (reservation/purchase: 1, 1, 2); affordable means all <= 0. `h_cap`: `p0 = (Q - 10)+` turns
// are purchases. `h_n`: per color `b + g + t + pairs(t)` rises <= 1 per own turn.
std::uint32_t purchase_turns(const PurchaseResources& resources, const Card& card) {
    int total = 0;
    int needed_total = 0;
    int first = 0;
    int second = 0;
    int supply_turns = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        const int needed = std::max(0, static_cast<int>(card.cost[color]) - resources.bonuses[color]);
        const int deficit = std::max(0, needed - resources.tokens[color]);
        total += deficit;
        needed_total += needed;
        if (deficit > first) {
            second = first;
            first = deficit;
        } else if (deficit > second) {
            second = deficit;
        }
        supply_turns = std::max(supply_turns, deficit - resources.supply_credit[color]);
    }
    const int gold = resources.gold;
    const int purchases = std::max(0, needed_total - resources.hold_limit);
    const std::uint32_t preparation = std::max({
        static_cast<std::uint32_t>(purchases),
        ceil_div(total - gold + 2 * purchases, 3),
        ceil_div(first + second - gold + purchases, 2),
        ceil_div(total + first - 2 * gold + 2 * purchases, 4),
        static_cast<std::uint32_t>(supply_turns),
    });
    return 1 + preparation;
}

ProofBounds::ReleaseMemo& ProofBounds::memo_for(const PlayerState& player) {
    std::uint64_t holding = 0;
    for (const std::uint8_t count : player.tokens) holding = holding * 31 + count;
    for (const std::uint8_t count : player.bonuses) holding = holding * 31 + count;
    ReleaseMemo& memo = releases_[(holding * 0x9E3779B97F4A7C15ULL) >> (64 - kReleaseMemoBits)];
    if (player.tokens != memo.tokens || player.bonuses != memo.bonuses) {
        memo.tokens = player.tokens;
        memo.bonuses = player.bonuses;
        memo.turns.fill(0);
    }
    return memo;
}

namespace {

// Lookups re-check the slot's holding: another seat may take the slot between lookups.
class SeatReleases {
public:
    SeatReleases(ProofBounds& bounds, const PlayerState& player)
        : bounds_(bounds), player_(player), memo_(&bounds.memo_for(player)) {}

    std::uint32_t operator()(const std::uint16_t id) {
        if (memo_->tokens != player_.tokens || memo_->bonuses != player_.bonuses) {
            memo_ = &bounds_.memo_for(player_);
        }
        std::uint8_t& turns = memo_->turns[id];
        if (turns == 0) {
            if (!resources_) resources_.emplace(player_, bounds_.terms(), kGemSupply);
            turns = static_cast<std::uint8_t>(std::min(purchase_turns(*resources_, bounds_.catalog().card(id)), 255U));
        }
        return turns;
    }

private:
    ProofBounds& bounds_;
    const PlayerState& player_;
    ProofBounds::ReleaseMemo* memo_;
    std::optional<PurchaseResources> resources_;
};

}  // namespace

std::uint32_t ProofBounds::ending_window(const State& state, const std::uint32_t remaining) const {
    if (state.game_ply >= max_game_plies_) return 0;
    const std::uint32_t turns = std::min(remaining, max_game_plies_ - state.game_ply);
    const std::uint32_t seats = kPlayerCount;
    const std::uint32_t closing = (state.starting_player + seats - 1) % seats;
    const std::uint32_t first = (closing + seats - state.current_player) % seats;
    if (first >= turns) return 0;
    if (state.endgame_triggered) return first + 1;
    return first + (turns - 1 - first) / seats * seats + 1;
}

// Endgame triggered and the actor closes the round; ordinary ending beats a simultaneous cap.
bool ProofBounds::final_turn(const State& state) const {
    return state.endgame_triggered && closes_round(state);
}

// Acting seat's max prestige after this turn: one more affordable card (market, reserves, any
// concealed identity) and one reachable noble.
std::uint32_t ProofBounds::final_turn_prestige_bound(const ProofNode& node) const {
    const State& state = node.decision.state;
    const PlayerState& player = state.players[state.current_player];
    std::uint32_t card_prestige = 0;
    if (node.kind == ProofNodeKind::Main) {
        const auto consider = [&](const std::uint16_t id) {
            const Card& card = catalog_->card(id);
            if (card.prestige > card_prestige && purchase_deficit(player, card) == 0) {
                card_prestige = card.prestige;
            }
        };
        for (const auto& card : state.market_card_ids) {
            if (card) consider(*card);
        }
        for (const auto& reserve : player.reserves) {
            if (!reserve) continue;
            if (reserve->card_id) {
                consider(*reserve->card_id);
                continue;
            }
            for (const std::uint16_t id : state.unknown_card_ids) {
                if (catalog_->card(id).tier == reserve->tier) consider(id);
            }
        }
    }
    const std::uint32_t reach = node.kind == ProofNodeKind::Main ? 1 : 0;
    std::uint32_t noble_prestige = 0;
    for (const auto& id : state.noble_ids) {
        if (!id) continue;
        const Noble& noble = catalog_->noble(*id);
        if (noble_deficit(player, noble) <= reach) {
            noble_prestige = std::max<std::uint32_t>(noble_prestige, noble.prestige);
        }
    }
    return player.prestige + card_prestige + noble_prestige;
}

// Opponent purchase race: seat B (not mid-turn) buys at its first turn u1 the most valuable
// face-up card (prestige + safe noble it completes). Others' r1 primaries remove <= r1 cards,
// so the (r1+1)-th largest value survives.
std::size_t ProofBounds::race_picks(
    const ProofNode& node, const std::uint32_t window,
    std::array<RacePick, kPlayerCount>& picks) const {
    const State& state = node.decision.state;
    const std::uint32_t seats = kPlayerCount;
    const std::uint32_t actor = state.current_player;
    const bool spent = node.kind != ProofNodeKind::Main;
    const auto offset = [&](const std::uint32_t seat) { return (seat + seats - actor) % seats; };
    std::size_t count = 0;
    for (std::uint32_t racer = 0; racer < seats; ++racer) {
        if (racer == prover_ || (racer == actor && spent)) continue;
        const std::uint32_t first = offset(racer);
        if (first >= window) continue;
        const std::uint32_t removals = first - (spent && first > 0 ? 1U : 0U);
        const PlayerState& player = state.players[racer];

        std::array<std::uint32_t, kGemColorCount> noble_after{};
        std::uint32_t noble_now = 0;
        for (const auto& id : state.noble_ids) {
            if (!id) continue;
            const Noble& noble = catalog_->noble(*id);
            std::uint32_t deficit = 0;
            std::size_t missing = 0;
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                if (noble.requirements[color] <= player.bonuses[color]) continue;
                deficit += noble.requirements[color] - player.bonuses[color];
                missing = color;
            }
            if (deficit > 1) continue;
            bool safe = true;
            for (std::uint32_t seat = 0; seat < seats && safe; ++seat) {
                if (seat == racer || offset(seat) >= first) continue;
                const std::uint32_t gains = offset(seat) == 0 && spent ? 0U : 1U;
                safe = noble_deficit(state.players[seat], noble) > gains;
            }
            if (!safe) continue;
            if (deficit == 0) {
                noble_now = std::max<std::uint32_t>(noble_now, noble.prestige);
            } else {
                noble_after[missing] = std::max<std::uint32_t>(noble_after[missing], noble.prestige);
            }
        }
        for (auto& prestige : noble_after) prestige = std::max(prestige, noble_now);

        std::array<std::uint32_t, kPlayerCount> top{};
        const std::size_t keep = removals + 1;
        for (const auto& id : state.market_card_ids) {
            if (!id) continue;
            const Card& card = catalog_->card(*id);
            std::uint32_t value = card.prestige + noble_after[static_cast<std::size_t>(card.bonus)];
            if (value <= top[keep - 1] || purchase_deficit(player, card) != 0) continue;
            for (std::size_t rank = 0; rank < keep; ++rank) {
                if (value > top[rank]) std::swap(value, top[rank]);
            }
        }
        const std::uint32_t prestige = player.prestige + std::max(noble_now, top[keep - 1]);
        if (prestige < kTargetPrestige) continue;
        picks[count++] = RacePick{static_cast<std::uint8_t>(racer), first, prestige};
    }
    return count;
}

namespace {

// Plan lookahead in own turns; deeper plans rarely hold and cost every node.
constexpr std::size_t kMaxPlanTurns = 3;
constexpr std::uint32_t kMaxPlanTakes = 2;
constexpr std::uint32_t kPlanExpansions = 24;
constexpr std::size_t kNoTurn = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kMaxOffsets = kMaxSureWinHorizonTurns;

int depleted(const int pile) { return pile >= 4 ? pile - 2 : std::max(0, pile - 1); }

// No allocation: runs at every open proof node.
template <typename T, std::size_t N>
class Fixed {
public:
    void push_back(const T& value) {
        if (size_ == N) throw std::logic_error("a plan search list exceeds its capacity");
        items_[size_++] = value;
    }
    void clear() noexcept { size_ = 0; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    T* begin() noexcept { return items_.data(); }
    T* end() noexcept { return items_.data() + size_; }
    const T* begin() const noexcept { return items_.data(); }
    const T* end() const noexcept { return items_.data() + size_; }
    T& operator[](const std::size_t index) noexcept { return items_[index]; }
    const T& operator[](const std::size_t index) const noexcept { return items_[index]; }
    T& back() noexcept { return items_[size_ - 1]; }
    operator std::span<const T>() const noexcept { return {items_.data(), size_}; }

private:
    std::array<T, N> items_{};
    std::size_t size_{};
};

bool heavier(const Release& left, const Release& right) {
    return left.weight != right.weight ? left.weight > right.weight : left.release < right.release;
}

// Secure-plan search (domain skill, "Secure plans"): own turns of unremovable purchases and
// unemptiable takes beating every envelope at each possible ending. `deny`: hold the lead
// through the window instead.
class PlanSearch {
public:
    PlanSearch(ProofBounds& bounds, const ProofNode& node, const std::uint32_t window, const std::uint8_t seat,
               const Catalog& catalog, const bool deny)
        : bounds_(bounds), state_(node.decision.state), catalog_(catalog), prover_(seat),
          actor_(node.decision.state.current_player), main_(node.kind == ProofNodeKind::Main),
          window_(window), deny_(deny) {
        const std::uint32_t seats = kPlayerCount;
        const std::uint32_t closer = (state_.starting_player + seats - 1) % seats;
        triggered_ = state_.endgame_triggered;
        std::size_t own = 0;
        for (std::uint32_t turn = 0; turn < window; ++turn) {
            const std::uint32_t player = (actor_ + turn) % seats;
            if (player == closer) closings_.push_back(turn);
            if (turn == 0 && !main_) {
                if (node.kind == ProofNodeKind::Chance) reveals_.push_back(0);
                continue;
            }
            if (player == prover_) {
                ++own;
                if (turns_.size() < kMaxPlanTurns) turns_.push_back(turn);
            } else {
                reveals_.push_back(turn);
            }
        }
        complete_ = own == turns_.size();
    }

    bool run(SecurePlan* plan) {
        if (closings_.empty()) return false;
        const PlayerState& prover = state_.players[prover_];
        Hand hand;
        for (std::size_t color = 0; color < kTokenColorCount; ++color) hand.tokens[color] = prover.tokens[color];
        for (std::size_t color = 0; color < kGemColorCount; ++color) {
            hand.bonuses[color] = prover.bonuses[color];
            hand.bank[color] = state_.bank_tokens[color];
        }
        hand.low = hand.high = static_cast<int>(prover.prestige);
        read_reach(false);
        const int target = static_cast<int>(kTargetPrestige);
        // Cheap necessary tests first: beat every current score; without a forced ending also
        // reach the target.
        const int most = hand.low + reach(static_cast<std::uint32_t>(turns_.size()));
        if (!triggered_ && most < target) return false;
        for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
            if (seat != prover_ && most <= static_cast<int>(state_.players[seat].prestige)) return false;
        }
        const std::uint32_t seats = kPlayerCount;
        for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
            if (seat == prover_) continue;
            rivals_.push_back(Rival{});
            Rival& rival = rivals_.back();
            rival.player = &state_.players[seat];
            rival.mid = seat == actor_ && !main_;
            for (std::uint32_t turn = rival.mid ? 1 : 0; turn < window_; ++turn) {
                if ((actor_ + turn) % seats == seat) rival.primaries.push_back(turn);
            }
            read_rival(rival);
        }
        prepare_safety();
        read_reach(true);
        // End at a closing reaching the target ahead, surviving earlier ones; denial survives
        // every closing.
        bool ends = false;
        for (std::size_t index = 0; index < closings_.size() && !ends; ++index) {
            const int best = base(index);
            const int most_by = hand.low + reach(planned_by(closings_[index]));
            ends = most_by > best && (triggered_ || most_by >= target);
            if (!ends && (triggered_ || best >= target) && most_by <= best) return false;
        }
        if (!ends && !(deny_ && complete_)) return false;
        if (!search(0, hand)) return false;
        if (plan) plan->assign(path_.begin(), path_.begin() + static_cast<std::ptrdiff_t>(length_));
        return true;
    }

private:
    struct Rival {
        const PlayerState* player{};
        bool mid{};
        Fixed<std::uint32_t, kMaxOffsets> primaries;
        // Weight-descending; one optimistic copy per concealed reserve.
        Fixed<Release, kMarketSlotCount + kReserveSlotsPerPlayer> cards;
        std::optional<Release> revealed;
        Fixed<Release, kVisibleNobleCount> nobles;
        std::array<std::uint32_t, kMarketSlotCount> market{};
        std::array<std::uint32_t, kVisibleNobleCount> deficits{};
        std::uint32_t reserve_release{std::numeric_limits<std::uint32_t>::max()};
        std::uint32_t before(const std::uint32_t turn) const {
            return static_cast<std::uint32_t>(
                std::lower_bound(primaries.begin(), primaries.end(), turn) - primaries.begin());
        }
    };
    struct Hand {
        std::array<int, kTokenColorCount> tokens{};
        std::array<int, kGemColorCount> bonuses{};
        std::array<int, kGemColorCount> bank{};
        int low{};
        int high{};
        std::uint32_t reserves{};
        std::uint32_t market{};
        std::uint32_t nobles{};
        std::uint32_t revealed{};
        std::uint32_t takes{};
    };

    void read_rival(Rival& rival) {
        const PlayerState& player = *rival.player;
        const std::uint32_t slots = static_cast<std::uint32_t>(rival.primaries.size());
        SeatReleases release(bounds_, player);
        const auto add = [&](const std::uint16_t id) {
            const Card& card = catalog_.card(id);
            const std::uint32_t turns = release(id);
            if (card.prestige > 0 && turns <= slots) rival.cards.push_back(Release{card.prestige, turns});
            return turns;
        };
        for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
            if (state_.market_card_ids[slot]) rival.market[slot] = add(*state_.market_card_ids[slot]);
        }
        // Best weight and earliest release per tier (or all tiers): dominates every card it
        // stands for.
        const auto optimistic = [&](const std::optional<std::uint8_t> tier, std::uint32_t* least)
            -> std::optional<Release> {
            std::optional<Release> best;
            for (const std::uint16_t id : state_.unknown_card_ids) {
                const Card& card = catalog_.card(id);
                if ((tier && card.tier != *tier) || (card.prestige == 0 && !least)) continue;
                const std::uint32_t turns = release(id);
                if (least) *least = std::min(*least, turns);
                if (card.prestige == 0 || turns > slots) continue;
                if (!best) best = Release{card.prestige, turns};
                best->weight = std::max<std::uint32_t>(best->weight, card.prestige);
                best->release = std::min(best->release, turns);
            }
            return best;
        };
        for (const auto& reserve : player.reserves) {
            if (!reserve) continue;
            if (reserve->card_id) {
                rival.reserve_release = std::min(rival.reserve_release, add(*reserve->card_id));
            } else if (const auto copy = optimistic(reserve->tier, &rival.reserve_release)) {
                rival.cards.push_back(*copy);
            }
        }
        if (slots > 0) rival.revealed = optimistic(std::nullopt, nullptr);
        for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
            rival.deficits[slot] = std::numeric_limits<std::uint32_t>::max();
            if (!state_.noble_ids[slot]) continue;
            const Noble& noble = catalog_.noble(*state_.noble_ids[slot]);
            const std::uint32_t deficit = noble_deficit(player, noble);
            rival.deficits[slot] = deficit;
            const std::uint32_t noble_release = deficit == 0 ? (rival.mid ? 0U : 1U) : deficit;
            if (noble_release <= slots) rival.nobles.push_back(Release{noble.prestige, noble_release});
        }
        std::sort(rival.cards.begin(), rival.cards.end(), heavier);
        std::sort(rival.nobles.begin(), rival.nobles.end(), heavier);
    }

    void prepare_safety() {
        for (std::size_t index = 0; index < turns_.size(); ++index) {
            const std::uint32_t turn = turns_[index];
            for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
                bool safe = true;
                for (const Rival& rival : rivals_) {
                    const std::uint32_t primaries = rival.before(turn);
                    if (primaries == 0) continue;
                    // Removal = buy, or reserve into a free slot (a full hand frees one only by
                    // buying a reserve a turn earlier).
                    safe = safe && rival.market[slot] > primaries
                        && reserve_count(*rival.player) == kReserveSlotsPerPlayer
                        && (primaries < 2 || rival.reserve_release > primaries - 1);
                }
                market_safe_[index][slot] = safe;
            }
            for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
                bool safe = true;
                for (const Rival& rival : rivals_) {
                    const std::uint32_t primaries = rival.before(turn);
                    const bool claims = primaries > 0 || (rival.mid && turn > 0);
                    safe = safe && (!claims || rival.deficits[slot] > primaries);
                }
                noble_safe_[index][slot] = safe;
            }
        }
    }

    // Upper bound on `rival` prestige after offset `turn`.
    int envelope(const Rival& rival, const std::uint32_t turn, const std::uint32_t revealed) {
        const std::uint32_t slots = rival.before(turn + 1);
        items_.clear();
        for (const Release& card : rival.cards) {
            if (card.release <= slots) items_.push_back(card);
        }
        if (rival.revealed) {
            const auto reveal = [&](const std::uint32_t at) {
                if (at >= turn) return;
                const std::uint32_t release = std::max(rival.revealed->release, rival.before(at + 1) + 1);
                if (release <= slots) items_.push_back(Release{rival.revealed->weight, release});
            };
            for (const std::uint32_t at : reveals_) reveal(at);
            for (std::size_t index = 0; index < turns_.size(); ++index) {
                if (revealed >> index & 1U) reveal(turns_[index]);
            }
            std::stable_sort(items_.begin(), items_.end(), [](const Release& left, const Release& right) {
                return left.weight > right.weight;
            });
        }
        return static_cast<int>(rival.player->prestige + schedule(items_, 1, slots)
                                + schedule(rival.nobles, rival.mid ? 0 : 1, slots));
    }

    // Upper bound on what the first plan turns can add. With `safe`, a face-up card counts only
    // from its first safe plan turn.
    void read_reach(const bool safe) {
        reach_cards_.clear();
        reach_nobles_.clear();
        const PlayerState& prover = state_.players[prover_];
        SeatReleases release(bounds_, prover);
        for (const auto& reserve : prover.reserves) {
            if (!reserve || !reserve->card_id) continue;
            const Card& card = catalog_.card(*reserve->card_id);
            if (card.prestige > 0) reach_cards_.push_back(Release{card.prestige, release(*reserve->card_id)});
        }
        for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
            if (!state_.market_card_ids[slot]) continue;
            const Card& card = catalog_.card(*state_.market_card_ids[slot]);
            if (card.prestige == 0) continue;
            std::uint32_t turns = release(*state_.market_card_ids[slot]);
            while (safe && turns <= turns_.size() && !market_safe_[turns - 1][slot]) ++turns;
            if (turns <= turns_.size()) reach_cards_.push_back(Release{card.prestige, turns});
        }
        for (const auto& id : state_.noble_ids) {
            if (!id) continue;
            const Noble& noble = catalog_.noble(*id);
            reach_nobles_.push_back(
                Release{noble.prestige, std::max<std::uint32_t>(1, noble_deficit(prover, noble))});
        }
        std::sort(reach_cards_.begin(), reach_cards_.end(), heavier);
        std::sort(reach_nobles_.begin(), reach_nobles_.end(), heavier);
    }
    int reach(const std::uint32_t turns) const {
        return static_cast<int>(schedule(reach_cards_, 1, turns) + schedule(reach_nobles_, 1, turns));
    }
    std::uint32_t planned_by(const std::uint32_t closing) const {
        return static_cast<std::uint32_t>(std::upper_bound(turns_.begin(), turns_.end(), closing) - turns_.begin());
    }
    int base(const std::size_t index) {
        while (base_.size() <= index) {
            const std::uint32_t closing = closings_[base_.size()];
            int best = 0;
            for (const Rival& rival : rivals_) best = std::max(best, envelope(rival, closing, 0));
            base_.push_back(best);
        }
        return base_[index];
    }

    int optimism(const Hand& hand, const std::size_t index) const {
        const std::size_t left = turns_.size() - index;
        std::array<int, kReserveSlotsPerPlayer + kMarketSlotCount> values{};
        std::size_t count = 0;
        const PlayerState& prover = state_.players[prover_];
        for (std::size_t slot = 0; slot < prover.reserves.size(); ++slot) {
            const auto& reserve = prover.reserves[slot];
            if (reserve && reserve->card_id && !(hand.reserves >> slot & 1U)) {
                values[count++] = catalog_.card(*reserve->card_id).prestige;
            }
        }
        for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
            if (state_.market_card_ids[slot] && !(hand.market >> slot & 1U)) {
                values[count++] = catalog_.card(*state_.market_card_ids[slot]).prestige;
            }
        }
        std::sort(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count), std::greater<>());
        int total = 0;
        for (std::size_t rank = 0; rank < std::min(left, count); ++rank) total += values[rank];
        int noble = 0;
        for (const auto& id : state_.noble_ids) {
            if (id) noble = std::max<int>(noble, catalog_.noble(*id).prestige);
        }
        return total + static_cast<int>(left) * noble;
    }

    bool search(const std::size_t index, Hand hand) {
        // A missed plan only leaves the node open.
        if (++expansions_ > kPlanExpansions) return false;
        const std::uint32_t from = index == 0 ? 0 : turns_[index - 1];
        const std::uint32_t until = index < turns_.size() ? turns_[index] : std::numeric_limits<std::uint32_t>::max();
        for (std::size_t at = 0; at < closings_.size(); ++at) {
            const std::uint32_t closing = closings_[at];
            if (closing < from || closing >= until) continue;
            const std::uint32_t before = hand.revealed & ((1U << planned_by(closing)) - 1U);
            int rival_best = before == 0 ? base(at) : 0;
            for (const Rival& rival : rivals_) {
                if (before != 0) rival_best = std::max(rival_best, envelope(rival, closing, hand.revealed));
            }
            const int target = static_cast<int>(kTargetPrestige);
            const bool ends = triggered_ || hand.low >= target;
            if ((ends || hand.high >= target || rival_best >= target) && hand.low <= rival_best) return false;
            if (ends) {
                length_ = index;
                return true;
            }
        }
        if (index == turns_.size()) {
            if (!deny_ || !complete_) return false;
            length_ = index;
            return true;
        }
        if (!deny_ && !triggered_ && hand.low + optimism(hand, index) < static_cast<int>(kTargetPrestige)) {
            return false;
        }
        for (const Rival& rival : rivals_) {
            const std::uint32_t passed = rival.before(turns_[index]) - (index == 0 ? 0 : rival.before(from + 1));
            for (std::uint32_t turn = 0; turn < passed; ++turn) {
                for (int& pile : hand.bank) pile = depleted(pile);
            }
        }
        const PlayerState& prover = state_.players[prover_];
        const std::uint32_t ply = state_.game_ply + turns_[index];
        PlanStep& step = path_[index];
        // Colored before gold, as the joint purchase budget assumes.
        const auto buy = [&](Hand next, const std::uint16_t id, const PrimaryFamily family,
                             const std::uint8_t slot) {
            const Card& card = catalog_.card(id);
            int gold = 0;
            step = PlanStep{ply, family, slot, id, {}, std::nullopt};
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                const int need = std::max(0, static_cast<int>(card.cost[color]) - next.bonuses[color]);
                const int paid = std::min(need, next.tokens[color]);
                next.tokens[color] -= paid;
                next.bank[color] += paid;
                step.tokens[color] = static_cast<std::uint8_t>(paid);
                gold += need - paid;
            }
            if (gold > next.tokens[kGold]) return false;
            next.tokens[kGold] -= gold;
            step.tokens[kGold] = static_cast<std::uint8_t>(gold);
            ++next.bonuses[static_cast<std::size_t>(card.bonus)];
            next.low += card.prestige;
            next.high += card.prestige;
            return advance(index, next);
        };
        for (std::size_t slot = 0; slot < prover.reserves.size(); ++slot) {
            const auto& reserve = prover.reserves[slot];
            if (!reserve || !reserve->card_id || hand.reserves >> slot & 1U) continue;
            Hand next = hand;
            next.reserves |= 1U << slot;
            if (buy(next, *reserve->card_id, PrimaryFamily::BuyReserved, static_cast<std::uint8_t>(slot))) {
                return true;
            }
        }
        for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
            if (!state_.market_card_ids[slot] || hand.market >> slot & 1U) continue;
            if (turns_[index] != 0 && !market_safe_[index][slot]) continue;
            Hand next = hand;
            next.market |= 1U << slot;
            next.revealed |= 1U << index;
            if (buy(next, *state_.market_card_ids[slot], PrimaryFamily::BuyVisible, 0)) return true;
        }
        if (hand.takes >= (deny_ ? turns_.size() : kMaxPlanTakes) || (!deny_ && index + 1 == turns_.size())) {
            return false;
        }
        int held = 0;
        for (const int count : hand.tokens) held += count;
        const std::uint32_t short_colors = shortage(hand, index);
        // No return, so the hand stays in limit.
        for (const bool fallback : {false, true}) {
            if (fallback && !deny_) break;
            for (unsigned mask = 1; mask < (1U << kGemColorCount); ++mask) {
                const int colors = std::popcount(mask);
                for (const int each : {1, 2}) {
                    if ((each == 1 && colors != 3) || (each == 2 && colors != 1)) continue;
                    if (held + colors * each > kHoldLimit || ((mask & short_colors) != 0) == fallback) continue;
                    bool legal = true;
                    for (std::size_t color = 0; color < kGemColorCount; ++color) {
                        legal = legal && (!(mask >> color & 1U) || hand.bank[color] >= (each == 2 ? 4 : 1));
                    }
                    if (!legal) continue;
                    Hand next = hand;
                    ++next.takes;
                    step = PlanStep{ply, PrimaryFamily::Take, 0, 0, {}, std::nullopt};
                    for (std::size_t color = 0; color < kGemColorCount; ++color) {
                        if (!(mask >> color & 1U)) continue;
                        next.tokens[color] += each;
                        next.bank[color] -= each;
                        step.tokens[color] = static_cast<std::uint8_t>(each);
                    }
                    if (advance(index, next)) return true;
                    if (fallback) return false;
                }
            }
        }
        return false;
    }

    std::uint32_t shortage(const Hand& hand, const std::size_t index) const {
        std::uint32_t colors = 0;
        const auto lacks = [&](const Card& card) {
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                if (static_cast<int>(card.cost[color]) - hand.bonuses[color] > hand.tokens[color]) {
                    colors |= 1U << color;
                }
            }
        };
        const PlayerState& prover = state_.players[prover_];
        for (std::size_t slot = 0; slot < prover.reserves.size(); ++slot) {
            const auto& reserve = prover.reserves[slot];
            if (reserve && reserve->card_id && !(hand.reserves >> slot & 1U)) lacks(catalog_.card(*reserve->card_id));
        }
        for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
            if (!state_.market_card_ids[slot] || hand.market >> slot & 1U) continue;
            bool later = false;
            for (std::size_t turn = index + 1; turn < turns_.size() && !later; ++turn) later = market_safe_[turn][slot];
            if (later) lacks(catalog_.card(*state_.market_card_ids[slot]));
        }
        return colors;
    }

    // Claim a safe eligible noble (soonest-ending safety); an unsafe eligible noble may be
    // forced, so only `high` counts it.
    bool advance(const std::size_t index, Hand hand) {
        std::size_t claim = kNoTurn;
        std::size_t claim_expiry = 0;
        int claim_prestige = 0;
        int forced = 0;
        for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
            if (!state_.noble_ids[slot] || hand.nobles >> slot & 1U) continue;
            const Noble& noble = catalog_.noble(*state_.noble_ids[slot]);
            bool eligible = true;
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                eligible = eligible && hand.bonuses[color] >= noble.requirements[color];
            }
            if (!eligible) continue;
            if (!noble_safe_[index][slot]) {
                forced = std::max<int>(forced, noble.prestige);
                continue;
            }
            std::size_t expiry = index;
            while (expiry + 1 < turns_.size() && noble_safe_[expiry + 1][slot]) ++expiry;
            if (claim == kNoTurn || noble.prestige > claim_prestige
                || (noble.prestige == claim_prestige && expiry < claim_expiry)) {
                claim = slot;
                claim_expiry = expiry;
                claim_prestige = noble.prestige;
            }
        }
        path_[index].noble.reset();
        if (claim != kNoTurn) {
            hand.nobles |= 1U << claim;
            hand.low += claim_prestige;
            hand.high += claim_prestige;
            path_[index].noble = *state_.noble_ids[claim];
        } else {
            hand.high += forced;
        }
        return search(index + 1, hand);
    }

    ProofBounds& bounds_;
    const State& state_;
    const Catalog& catalog_;
    std::uint8_t prover_;
    std::uint8_t actor_;
    bool main_;
    std::uint32_t window_;
    bool deny_;
    bool triggered_{};
    bool complete_{};
    std::uint32_t expansions_{};
    Fixed<std::uint32_t, kMaxPlanTurns> turns_;
    Fixed<std::uint32_t, kMaxOffsets> closings_;
    Fixed<std::uint32_t, kMaxOffsets> reveals_;
    Fixed<Rival, kPlayerCount> rivals_;
    std::array<std::array<bool, kMarketSlotCount>, kMaxPlanTurns> market_safe_{};
    std::array<std::array<bool, kVisibleNobleCount>, kMaxPlanTurns> noble_safe_{};
    std::array<PlanStep, kMaxPlanTurns> path_{};
    std::size_t length_{};
    Fixed<Release, kMarketSlotCount + kReserveSlotsPerPlayer + kMaxOffsets> items_;
    Fixed<Release, kMarketSlotCount + kReserveSlotsPerPlayer> reach_cards_;
    Fixed<Release, kVisibleNobleCount> reach_nobles_;
    Fixed<int, kMaxOffsets> base_;
};

}  // namespace

const TurnChoice* plan_choice(
    const SecurePlan& plan, const ProofNode& node, const std::vector<TurnChoice>& choices) {
    const State& state = node.decision.state;
    const auto step = std::find_if(plan.begin(), plan.end(), [&](const PlanStep& item) {
        return item.ply == state.game_ply;
    });
    if (step == plan.end()) return nullptr;
    for (const TurnChoice& choice : choices) {
        if (node.kind == ProofNodeKind::Cleanup) {
            const auto noble = choice.noble_slot();
            if (!step->noble || (noble && state.noble_ids[*noble] == step->noble)) {
                return &choice;
            }
            continue;
        }
        if (choice.family() != step->family) continue;
        if (step->family == PrimaryFamily::Take) {
            bool same = true;
            for (std::size_t color = 0; color < kTokenColorCount; ++color) {
                same = same && choice.token_delta(color) == static_cast<std::int8_t>(step->tokens[color]);
            }
            if (same) return &choice;
        } else if (choice.target_card_id() == step->card && choice.payment() == step->tokens
                   && (step->family != PrimaryFamily::BuyReserved || choice.reserve_slot() == step->slot)) {
            return &choice;
        }
    }
    return nullptr;
}

bool ProofBounds::secure_plan(const ProofNode& node, const std::uint32_t window, SecurePlan* plan) {
    // Mid-turn cleanup may owe a return the plan does not choose.
    if (node.actor() == prover_ && node.kind != ProofNodeKind::Main) return false;
    return PlanSearch(*this, node, window, prover_, *catalog_, false).run(plan);
}

bool ProofBounds::rival_secures(const ProofNode& node, const std::uint32_t window) {
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        if (seat == prover_ || (node.actor() == seat && node.kind != ProofNodeKind::Main)) continue;
        if (PlanSearch(*this, node, window, seat, *catalog_, true).run(nullptr)) return true;
    }
    return false;
}

ProofVerdict ProofBounds::classify(
    const ProofNode& node, const std::uint32_t remaining, OpenEstimate* const estimate,
    SecurePlan* const plan, const bool plans) {
    const State& state = node.decision.state;
    const std::uint8_t actor = state.current_player;
    const PlayerState& prover = state.players[prover_];
    const std::uint32_t window = ending_window(state, remaining);
    if (window == 0) return ProofVerdict::ProverCannotWin;
    if (terms_.final_score && window <= 2) {
        const auto verdict = closing_race(node, window);
        if (verdict != ProofVerdict::Open) return verdict;
    }
    const auto open = [&] {
        if (!terms_.secure_plan || !plans) return ProofVerdict::Open;
        if (rival_secures(node, window)) return ProofVerdict::ProverCannotWin;
        return secure_plan(node, window, plan) ? ProofVerdict::ProverSecures : ProofVerdict::Open;
    };

    if (final_turn(state)) {
        bool wins = true;
        for (std::uint8_t seat = 0; seat < kPlayerCount && wins; ++seat) {
            if (seat == prover_) continue;
            const PlayerState& other = state.players[seat];
            if (seat != actor) {
                wins = beats(prover, other.prestige, other.purchased_cards);
            } else if (actor != prover_) {
                // Each outcome is <= the bound and adds <= one card, so tie wins hold.
                wins = beats(prover, final_turn_prestige_bound(node), other.purchased_cards);
            }
        }
        if (actor == prover_) {
            for (std::uint8_t seat = 0; seat < kPlayerCount && wins; ++seat) {
                if (seat != prover_) wins = prover.prestige > state.players[seat].prestige;
            }
        }
        if (wins) return ProofVerdict::ProverWins;
    }

    const bool mid_turn = node.kind != ProofNodeKind::Main && actor == prover_;
    std::uint32_t own_turns = 0;
    std::uint32_t last_own_turn = 0;
    for (std::uint32_t turn = mid_turn ? 1 : 0; turn < window; ++turn) {
        if ((actor + turn) % kPlayerCount == prover_) {
            ++own_turns;
            last_own_turn = turn;
        }
    }
    own_turns = std::min(own_turns, kMaxOwnTurns);
    // Each turn before the last own purchase removes <= one unknown card.
    const std::uint32_t removals = last_own_turn;

    std::uint32_t target = kTargetPrestige;
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        if (seat != prover_) target = std::max<std::uint32_t>(target, state.players[seat].prestige);
    }
    std::array<RacePick, kPlayerCount> picks{};
    std::size_t racers = 0;
    bool raced = false;
    const auto race = [&] {
        if (!raced) racers = terms_.race ? race_picks(node, window, picks) : 0;
        raced = true;
    };
    if (prover.prestige >= target) {
        race();
        bool beyond = false;
        for (std::size_t index = 0; index < racers; ++index) {
            beyond = beyond || picks[index].prestige > prover.prestige;
        }
        if (!beyond) {
            if (estimate) *estimate = OpenEstimate{0, prover.prestige - target};
            return open();
        }
    }

    std::vector<Release>& cards = cards_;
    std::vector<Release>& nobles = nobles_;
    cards.clear();
    nobles.clear();
    SeatReleases releases(*this, prover);
    const auto release = [&](const std::uint16_t id, const Card& card) -> std::uint32_t {
        return card.prestige == 0 ? own_turns + 1 : releases(id);
    };
    const auto consider = [&](const std::uint16_t id) {
        const Card& card = catalog_->card(id);
        const std::uint32_t turns = release(id, card);
        if (turns <= own_turns) cards.push_back(Release{card.prestige, turns});
    };
    // Kept apart: a blocking seat can take them.
    std::vector<Release>& market = market_;
    market.clear();
    if (own_turns > 0) {
        for (const auto& card : state.market_card_ids) {
            if (!card) continue;
            const std::size_t before = cards.size();
            consider(*card);
            if (cards.size() > before && cards.back().weight > 0) market.push_back(cards.back());
        }
        for (const auto& reserve : prover.reserves) {
            if (reserve && reserve->card_id) consider(*reserve->card_id);
        }
        if (!terms_.draws) {
            for (const std::uint16_t id : state.unknown_card_ids) consider(id);
        } else if (removals > 0) {
            // Dead-first: at most (removals - dead)+ live cards per tier (see dead-first
            // counting proof).
            std::array<std::uint32_t, kTierCount> dead{};
            std::array<std::uint32_t, kTierCount> live{};
            std::array<Release, kTierCount> best{};
            std::size_t saturated = 0;
            for (const std::uint16_t id : state.unknown_card_ids) {
                const Card& card = catalog_->card(id);
                const std::size_t tier = card.tier - 1U;
                if (dead[tier] >= removals) continue;
                const std::uint32_t turns = release(id, card);
                if (turns > own_turns) {
                    ++dead[tier];
                    if (dead[tier] == removals && ++saturated == kTierCount) break;
                } else if (live[tier]++ == 0) {
                    best[tier] = Release{card.prestige, turns};
                } else {
                    best[tier].weight = std::max<std::uint32_t>(best[tier].weight, card.prestige);
                    best[tier].release = std::min(best[tier].release, turns);
                }
            }
            for (std::size_t tier = 0; tier < kTierCount; ++tier) {
                if (removals <= dead[tier]) continue;
                cards.insert(cards.end(), std::min(live[tier], removals - dead[tier]), best[tier]);
            }
        }
    }
    for (const auto& id : state.noble_ids) {
        if (!id) continue;
        const Noble& noble = catalog_->noble(*id);
        const std::uint32_t deficit = noble_deficit(prover, noble);
        const std::uint32_t release = deficit == 0 ? (mid_turn ? 0U : 1U) : deficit;
        if (release <= own_turns) nobles.push_back(Release{noble.prestige, release});
    }
    const auto heavier = [](const Release& left, const Release& right) {
        return left.weight != right.weight ? left.weight > right.weight : left.release < right.release;
    };
    std::sort(cards.begin(), cards.end(), heavier);
    std::sort(nobles.begin(), nobles.end(), heavier);
    const std::uint32_t first_noble_slot = mid_turn ? 0 : 1;
    const auto bound = [&](const std::uint32_t turns) {
        return prover.prestige + schedule(cards, 1, turns) + schedule(nobles, first_noble_slot, turns);
    };
    if (bound(own_turns) < target) return ProofVerdict::ProverCannotWin;
    if (terms_.blocking && !market.empty()
        && blocked_bound(node, window, own_turns, mid_turn, cards, market, nobles) < target) {
        return ProofVerdict::ProverCannotWin;
    }
    race();
    // Prover's envelope must reach the racer's guaranteed score at each closing up to its
    // ending.
    const std::uint32_t seats = kPlayerCount;
    const std::uint32_t own_first = mid_turn ? seats : (prover_ + seats - actor) % seats;
    const std::uint32_t first_closing = (state.starting_player + 2 * seats - 1 - actor) % seats;
    for (std::size_t index = 0; index < racers; ++index) {
        const RacePick& pick = picks[index];
        bool refuted = true;
        for (std::uint32_t closing = first_closing; closing < window && refuted; closing += seats) {
            const std::uint32_t score =
                closing >= pick.turn ? pick.prestige : state.players[pick.seat].prestige;
            const std::uint32_t turns =
                closing < own_first ? 0 : std::min(own_turns, (closing - own_first) / seats + 1);
            refuted = bound(turns) < std::max(target, score);
            if (score >= kTargetPrestige) break;
        }
        if (refuted) return ProofVerdict::ProverCannotWin;
    }
    if (estimate) {
        std::uint32_t turns = 0;
        while (turns < own_turns && bound(turns) < target) ++turns;
        estimate->turns = turns;
        estimate->excess = bound(own_turns) - target;
    }
    return open();
}

}  // namespace cppsml::internal

namespace cppsml::internal {

// Envelope vs the denial-and-relevance blocking strategy: face-up items become
// greedy-alternation copies at the least face-up release.
std::uint32_t ProofBounds::blocked_bound(
    const ProofNode& node, const std::uint32_t window, const std::uint32_t own_turns,
    const bool mid_turn, const std::vector<Release>& cards, std::vector<Release>& market,
    std::vector<Release>& nobles) {
    const State& state = node.decision.state;
    const std::uint32_t actor = state.current_player;
    const bool spent = node.kind != ProofNodeKind::Main;
    std::array<std::uint32_t, kPlayerCount> free{};
    bool any = false;
    for (std::uint32_t seat = 0; seat < kPlayerCount; ++seat) {
        if (seat == prover_) continue;
        free[seat] = static_cast<std::uint32_t>(
            kReserveSlotsPerPlayer - reserve_count(state.players[seat]));
        any = any || free[seat] > 0;
    }
    if (!any) return std::numeric_limits<std::uint32_t>::max();
    std::sort(market.begin(), market.end(),
              [](const Release& left, const Release& right) { return left.weight > right.weight; });
    std::uint32_t least_release = own_turns + 1;
    for (const Release& item : market) least_release = std::min(least_release, item.release);
    std::array<std::uint32_t, kPlayerCount> primaries{};
    std::vector<Release>& items = blocked_;
    items.clear();
    std::uint32_t acquisition = 0;
    for (std::uint32_t turn = mid_turn ? 1 : 0; turn < window && acquisition < own_turns; ++turn) {
        const std::uint32_t seat = (actor + turn) % kPlayerCount;
        if (seat == prover_) {
            std::uint32_t blocked = 0;
            for (std::uint32_t other = 0; other < kPlayerCount; ++other) {
                if (other != prover_) blocked += std::min(free[other], primaries[other]);
            }
            const std::size_t rank = acquisition + blocked;
            ++acquisition;
            if (rank < market.size()) {
                items.push_back(Release{market[rank].weight, least_release});
            }
        } else if (!(turn == 0 && spent)) {
            ++primaries[seat];
        }
    }
    std::array<bool, kMarketSlotCount> matched{};
    for (const Release& item : cards) {
        bool face_up = false;
        for (std::size_t index = 0; index < market.size() && !face_up; ++index) {
            if (matched[index] || market[index].weight != item.weight
                || market[index].release != item.release) {
                continue;
            }
            matched[index] = true;
            face_up = true;
        }
        if (!face_up) items.push_back(item);
    }
    const auto heavier = [](const Release& left, const Release& right) {
        return left.weight != right.weight ? left.weight > right.weight : left.release < right.release;
    };
    std::sort(items.begin(), items.end(), heavier);
    const PlayerState& prover = state.players[prover_];
    return prover.prestige + schedule(items, 1, own_turns)
        + schedule(nobles, mid_turn ? 0 : 1, own_turns);
}

}  // namespace cppsml::internal
