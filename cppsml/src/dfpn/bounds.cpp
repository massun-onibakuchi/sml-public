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

// Admissible bounds of the proof game (docs/specs/sure-win-proof.md, "Soundness"). A bound
// that rules a win out does so against one reply and draw strategy that defeats every
// prover strategy, so it is a refutation; one that rules every catch-up out is a proof.
namespace cppsml::internal {
namespace {

constexpr std::size_t kGold = static_cast<std::size_t>(Color::Gold);
// Own purchase turns considered by the prestige bound; the proof horizon never offers more.
constexpr std::uint32_t kMaxOwnTurns = 32;
// Tokens a seat may hold once its turn ends.
constexpr int kHoldLimit = 10;

std::uint32_t ceil_div(const int value, const int divisor) {
    return value <= 0 ? 0U : static_cast<std::uint32_t>((value + divisor - 1) / divisor);
}

// Whether `prestige`/`purchased` beats the seat's: greater prestige, or equal prestige
// with fewer purchased cards.
bool beats(const PlayerState& prover, const std::uint32_t prestige, const std::uint32_t purchased) {
    return prover.prestige > prestige
        || (prover.prestige == prestige && prover.purchased_cards < purchased);
}

// The greatest total weight of items placed one per slot among slots [first, last],
// each at or after its release: weight-descending, each in the earliest free slot it may
// take. Items with release times form a transversal matroid, so the greedy is optimal.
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

// Same-color pairs a seat holding `held` tokens of a color can take in a row: each needs
// four of the `supply` in the bank, so the seat holds at most `supply - 4` before it.
int consecutive_pairs(const int held, const int supply) {
    const int most = supply - 4;
    return held > most ? 0 : (most - held) / 2 + 1;
}

// Larger than any deficit or payment: a term that does not apply never binds.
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

// Each term is a potential argument (docs/specs/sure-win-proof.md, "Purchase releases").
// `h_res`: a preparation turn lowers `R - g`, `r(1) + r(2) - g` and `R + r(1) - 2g` by at
// most 3, 2 and 4 -- a reservation or a purchase by at most 1, 1 and 2 -- and an
// affordable card has all three at or below zero. `h_cap`: a payment fits the hold limit,
// so `p0 = (Q - 10)+` of those turns are purchases. `h_n`: per color, `b + g + t +
// pairs(t)` rises by at most one per own turn and reaches the cost by the purchase.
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

// One seat's purchase releases through the shared memo. A lookup re-checks the slot's
// holding, since another seat's holding may take the same slot between two lookups.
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

// The current turn ends the game whatever is played: the endgame is triggered and the
// actor closes the round. The ordinary ending takes precedence over a simultaneous cap.
bool ProofBounds::final_turn(const State& state) const {
    return state.endgame_triggered && closes_round(state);
}

// The most prestige the acting seat can hold once its current turn ends: one more card
// it can afford now -- in the market, in its reserves, or any identity a concealed
// reserve may hold -- and one noble its bonuses may reach.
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

// The opponent purchase race (sure-win theorems): seat B, not mid-turn, buys at its first
// turn u1 the most valuable face-up card left, a card's value being its prestige plus a
// safe noble its bonus completes. Before u1 the other seats' r1 primaries remove at most
// r1 face-up cards, so the (r1+1)-th largest value survives; a safe noble no other seat
// can claim first is still there, and an already eligible one is claimed regardless.
std::size_t ProofBounds::race_picks(
    const ProofNode& node, const std::uint32_t window,
    std::array<RacePick, kPlayerCount>& picks) const {
    const State& state = node.decision.state;
    const std::uint32_t seats = kPlayerCount;
    const std::uint32_t actor = state.current_player;
    const bool spent = node.kind != ProofNodeKind::Main;
    // Offsets before a seat's first turn hold one turn of each of the seats before it.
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

        // The `removals + 1` largest values, descending.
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
        // Below the target the race demands nothing beyond the envelope's own test.
        if (prestige < kTargetPrestige) continue;
        picks[count++] = RacePick{static_cast<std::uint8_t>(racer), first, prestige};
    }
    return count;
}

namespace {

// Plans look this many own turns ahead at most. Longer plans rarely hold against envelopes
// that grow with every turn, and every deeper node would pay for searching them.
constexpr std::size_t kMaxPlanTurns = 3;
// Takes a winning plan may contain.
constexpr std::uint32_t kMaxPlanTakes = 2;
// Plan steps one search may try; a cap on its cost per proof node.
constexpr std::uint32_t kPlanExpansions = 24;
constexpr std::size_t kNoTurn = std::numeric_limits<std::size_t>::max();
// Turn offsets inside any window.
constexpr std::size_t kMaxOffsets = kMaxSureWinHorizonTurns;

// A gem pile after one turn of another seat, at worst: a pair takes two from four or more,
// any other take one; reservations, purchases and returns never lower it.
int depleted(const int pile) { return pile >= 4 ? pile - 2 : std::max(0, pile - 1); }

// At most `N` elements in place: the plan search runs at every open proof node, so it
// allocates nothing.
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

// The secure-plan search (domain skill, "Secure plans"): a plan of one seat's own
// turns -- purchases of cards it knows and no other seat can remove first, takes the bank
// cannot be emptied of -- whose guaranteed score beats every other seat's prestige
// envelope at each closing that can end the game, up to the one its own trigger forces.
// To `deny` the other seats a win within the window, the plan may instead hold that lead
// at every closing of the window without forcing an ending.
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
                // The other seat's primary is spent; a pending draw still reveals a card.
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
        // Cheap necessary tests before any other seat's envelope is read. The plan must beat
        // every other seat's current score. Without a forced ending it must also reach the
        // target: a winning plan to end the game, and a denying one because a game that can
        // end only on the other seats' scores ends with them ahead -- and when no score can
        // end it inside the window, the envelope refutes the node already.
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
        // Face-up cards a plan can buy at a later turn are only the safe ones.
        prepare_safety();
        read_reach(true);
        // The other seats' envelopes before any plan turn reveals a card bound those with
        // reveals from below. A plan ends at some closing where its score can reach the
        // target and beat them, and survives every earlier closing where they can end the
        // game; denial may instead survive every closing of the window.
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
        // Cards it may buy by own purchase slot: market, known reserves, and one optimistic
        // copy per concealed reserve; weight-descending.
        Fixed<Release, kMarketSlotCount + kReserveSlotsPerPlayer> cards;
        // One optimistic copy of any unknown card a draw can show it.
        std::optional<Release> revealed;
        Fixed<Release, kVisibleNobleCount> nobles;
        std::array<std::uint32_t, kMarketSlotCount> market{};
        std::array<std::uint32_t, kVisibleNobleCount> deficits{};
        // Its earliest purchase of one of its own reserves, which frees a reserve slot.
        std::uint32_t reserve_release{std::numeric_limits<std::uint32_t>::max()};
        // Purchase slots before an offset, i.e. its primaries there.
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
        // The best weight and the earliest release among the unknown cards of a tier, or of
        // every tier: each dominates every card it stands for. A concealed reserve also
        // needs the earliest release of any of its identities, which frees its slot.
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

    // Whether each market card stays put, and each noble stays unclaimed by the other
    // seats, until each of the prover's plan turns.
    void prepare_safety() {
        for (std::size_t index = 0; index < turns_.size(); ++index) {
            const std::uint32_t turn = turns_[index];
            for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
                bool safe = true;
                for (const Rival& rival : rivals_) {
                    const std::uint32_t primaries = rival.before(turn);
                    if (primaries == 0) continue;
                    // A removal buys the card, or reserves it into a free slot -- one a
                    // full hand frees only by buying one of its reserves a turn earlier.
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

    // The most prestige `rival` can hold once the turn at offset `turn` ends: its envelope
    // over its purchase slots so far, each unknown card a draw shows it -- at an offset in
    // `reveals_` or at a revealing plan turn -- usable from its next slot.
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

    // The prover's purchasable cards -- its known reserves and the face-up cards -- by
    // purchase release, and the visible nobles by deficit: what its first plan turns can
    // add to its score at most. With `safe`, a face-up card counts only from the first plan
    // turn at or after its release at which it is safe.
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
    // Plan turns at offsets up to `closing`.
    std::uint32_t planned_by(const std::uint32_t closing) const {
        return static_cast<std::uint32_t>(std::upper_bound(turns_.begin(), turns_.end(), closing) - turns_.begin());
    }
    // The best other seat's envelope at closing `index` with no card a plan turn reveals.
    int base(const std::size_t index) {
        while (base_.size() <= index) {
            const std::uint32_t closing = closings_[base_.size()];
            int best = 0;
            for (const Rival& rival : rivals_) best = std::max(best, envelope(rival, closing, 0));
            base_.push_back(best);
        }
        return base_[index];
    }

    // An upper bound on the prestige the plan's remaining own turns can add.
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

    // Plan turn `index` onward from `hand`, the prover's resources and guaranteed score
    // after the previous ones.
    bool search(const std::size_t index, Hand hand) {
        // A plan the bounded enumeration misses only leaves the node open.
        if (++expansions_ > kPlanExpansions) return false;
        const std::uint32_t from = index == 0 ? 0 : turns_[index - 1];
        const std::uint32_t until = index < turns_.size() ? turns_[index] : std::numeric_limits<std::uint32_t>::max();
        for (std::size_t at = 0; at < closings_.size(); ++at) {
            const std::uint32_t closing = closings_[at];
            if (closing < from || closing >= until) continue;
            // Cards revealed by plan turns before the closing raise the envelopes.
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
            // Denial holds the lead through the window, every own turn of it planned.
            if (!deny_ || !complete_) return false;
            length_ = index;
            return true;
        }
        if (!deny_ && !triggered_ && hand.low + optimism(hand, index) < static_cast<int>(kTargetPrestige)) {
            return false;
        }
        // Other seats' turns since the last plan turn empty the bank at worst.
        for (const Rival& rival : rivals_) {
            const std::uint32_t passed = rival.before(turns_[index]) - (index == 0 ? 0 : rival.before(from + 1));
            for (std::uint32_t turn = 0; turn < passed; ++turn) {
                for (int& pile : hand.bank) pile = depleted(pile);
            }
        }
        const PlayerState& prover = state_.players[prover_];
        const std::uint32_t ply = state_.game_ply + turns_[index];
        PlanStep& step = path_[index];
        // Pays colored tokens before gold: the payment the joint purchase budget assumes.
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
        // A plan needs no take on its last turn unless it must merely hold a lead.
        if (hand.takes >= (deny_ ? turns_.size() : kMaxPlanTakes) || (!deny_ && index + 1 == turns_.size())) {
            return false;
        }
        int held = 0;
        for (const int count : hand.tokens) held += count;
        const std::uint32_t short_colors = shortage(hand, index);
        // Three colors, or a pair from a pile of four; no return, so the hand stays in limit.
        // Takes toward a card the plan may buy come first; denial falls back to one other.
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

    // The colors some card a later plan turn may still buy lacks tokens of: an own known
    // reserve, or a face-up card safe at some later plan turn.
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

    // The cleanup of plan turn `index`: a noble no other seat can claim first and the new
    // bonuses make eligible is claimed, the one whose safety ends soonest; otherwise any
    // eligible noble still there may be forced on the prover, so only `high` counts it.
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
    // Whether every own primary turn of the window is a plan turn.
    bool complete_{};
    std::uint32_t expansions_{};
    // Offsets of the prover's plan turns, of the closings inside the window, and of the
    // turns before which a draw may show another seat an unknown card.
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
            if (!step->noble || (choice.noble_slot && state.noble_ids[*choice.noble_slot] == step->noble)) {
                return &choice;
            }
            continue;
        }
        const Primary& primary = choice.primary;
        if (primary.family != step->family) continue;
        if (step->family == PrimaryFamily::Take) {
            bool same = true;
            for (std::size_t color = 0; color < kTokenColorCount; ++color) {
                same = same && primary.token_delta[color] == static_cast<std::int8_t>(step->tokens[color]);
            }
            if (same) return &choice;
        } else if (primary.target_card_id == step->card && primary.payment == step->tokens
                   && (step->family != PrimaryFamily::BuyReserved || primary.reserve_slot == step->slot)) {
            return &choice;
        }
    }
    return nullptr;
}

bool ProofBounds::secure_plan(const ProofNode& node, const std::uint32_t window, SecurePlan* plan) {
    // Mid-turn the prover's cleanup may still owe a return the plan does not choose.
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
    // An open node may still be decided by a secured plan: another seat's, which holds a
    // lead the prover cannot pass within the window, or the prover's own.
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
                // Every outcome is at most the bound and buys at most one more card, so
                // the prover also wins every tie it would win now.
                const std::uint32_t bound = final_turn_prestige_bound(node);
                wins = prover.prestige > bound
                    || (prover.prestige == bound && prover.purchased_cards < other.purchased_cards);
            }
        }
        // In its own final turn the prover's prestige only grows; others' are fixed.
        if (actor == prover_) {
            for (std::uint8_t seat = 0; seat < kPlayerCount && wins; ++seat) {
                if (seat != prover_) wins = prover.prestige > state.players[seat].prestige;
            }
        }
        if (wins) return ProofVerdict::ProverWins;
    }

    // Own purchase turns (slots 1..F) and, mid-turn, the current turn's noble (slot 0); the
    // last own purchase turn sits `last_own_turn` turns after the current one.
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
    // Each turn before the last own purchase turn removes at most one unknown card.
    const std::uint32_t removals = last_own_turn;

    std::uint32_t target = kTargetPrestige;
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        if (seat != prover_) target = std::max<std::uint32_t>(target, state.players[seat].prestige);
    }
    // Another seat's guaranteed purchase, computed once, only where the envelope alone
    // does not decide the node.
    std::array<RacePick, kPlayerCount> picks{};
    std::size_t racers = 0;
    bool raced = false;
    const auto race = [&] {
        if (!raced) racers = terms_.race ? race_picks(node, window, picks) : 0;
        raced = true;
    };
    if (prover.prestige >= target) {
        // The envelope reaches the target already: only a race past the prover's current
        // score can still refute.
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
    // A card adds prestige only if bought by the last own purchase turn.
    SeatReleases releases(*this, prover);
    const auto release = [&](const std::uint16_t id, const Card& card) -> std::uint32_t {
        return card.prestige == 0 ? own_turns + 1 : releases(id);
    };
    const auto consider = [&](const std::uint16_t id) {
        const Card& card = catalog_->card(id);
        const std::uint32_t turns = release(id, card);
        if (turns <= own_turns) cards.push_back(Release{card.prestige, turns});
    };
    // The face-up cards the prover could use, apart: a blocking seat can take them away.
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
            // Dead-first draws allow at most (removals - dead)+ live cards per tier.
            // Once a prefix contains `removals` dead cards, the tier contributes zero
            // regardless of its unexamined cards. See the dead-first counting proof.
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
    // At each closing up to the one the racer's guaranteed score ends the game by, the
    // prover's envelope over its purchase turns so far must reach that score as well.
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

// The envelope against the denial-and-relevance skill's blocking strategy: the face-up
// items become the greedy-alternation copies, all at the least face-up release.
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
    // Reservations the blockers have made before each own purchase turn.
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
    // The envelope's other items: `cards` less the face-up ones, as multisets.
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
