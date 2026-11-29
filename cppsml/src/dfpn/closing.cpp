#include "game_internal.hpp"
#include "cppsml/common/purchase.hpp"

#include <algorithm>
#include <utility>

namespace cppsml::internal {
namespace {
// Lexicographic terminal order: prestige, then FEWER purchased cards.
using Score = std::pair<int, int>;
constexpr Score kAbsent{-1, 0};

bool sole(Score player, Score other) {
    return player.first >= kTargetPrestige && player > other;
}
}  // namespace

// At most one primary remains before the only closing in the window. Its largest
// score is the maximum of a fixed opportunity set and at most ONE new market card.
// min_x max(B, f(x)) = max(B, min_x f(x)): no refill subtree need be built.
ProofVerdict ProofBounds::closing_race(const ProofNode& node, std::uint32_t window) const {
    const auto& s = node.decision.state;
    if (s.player_count != 2 || window > 2 || (window == 2 && node.kind == ProofNodeKind::Main)) {
        return ProofVerdict::Open;
    }
    const auto starter = s.starting_player;
    const auto closer = (starter + 1) % s.player_count;
    const bool ours = prover_ == closer;
    const auto& opening = s.players[starter];
    const auto& final = s.players[closer];
    Score threshold{opening.prestige, -opening.purchased_cards};
    const bool primary = window == 2 || node.kind == ProofNodeKind::Main;
    std::array<int, kGemColorCount> after{};
    int now = 0;
    bool claimed = false;
    for (auto id : s.noble_ids) {
        if (!id) continue;
        const auto& noble = catalog_->noble(*id);
        if (window == 2 && noble_deficit(opening, noble) == 0) {
            if (claimed) return ProofVerdict::Open;  // interactive noble choice
            claimed = true;
            threshold.first += noble.prestige;
            continue;
        }
        int deficit = 0;
        std::size_t missing = 0;
        for (std::size_t i = 0; i < kGemColorCount; ++i) {
            if (noble.requirements[i] > final.bonuses[i]) {
                deficit += noble.requirements[i] - final.bonuses[i];
                missing = i;
            }
        }
        if (!deficit) now = std::max<int>(now, noble.prestige);
        if (deficit == 1) after[missing] = std::max<int>(after[missing], noble.prestige);
    }
    if (!ours && threshold.first < kTargetPrestige) return ProofVerdict::ProverCannotWin;
    Score hi{final.prestige + now, -final.purchased_cards};
    // The phantom no-buy pair only bounds from above unless a take is legal.
    Score lo = !primary || std::any_of(s.bank_tokens.begin(), s.bank_tokens.begin() + kGemColorCount,
                                       [](auto n) { return n != 0; }) ? hi : kAbsent;
    if (primary) {
        const auto buy = [&](std::uint16_t id) -> Score {
            const auto& card = catalog_->card(id);
            if (purchase_deficit(final, card)) return kAbsent;
            return {final.prestige + card.prestige + std::max(now, after[static_cast<std::size_t>(card.bonus)]),
                    -final.purchased_cards - 1};
        };
        Score best = kAbsent;
        for (auto id : s.market_card_ids) if (id) best = std::max(best, buy(*id));
        std::array<bool, kTierCount> hidden{};
        bool any_hidden = false;
        for (const auto& r : final.reserves) {
            if (!r) continue;
            if (r->card_id) best = std::max(best, buy(*r->card_id));
            else if (!ours) { hidden[r->tier - 1] = true; any_hidden = true; }
        }
        const auto refill = window == 2 && node.draw && node.draw->kind == DrawKind::Refill ? node.draw->tier : 0;
        if (any_hidden || refill) {
            std::optional<Score> worst;
            for (auto id : s.unknown_card_ids) {
                const auto tier = catalog_->card(id).tier;
                if ((!ours && hidden[tier - 1]) || (!ours && tier == refill)) best = std::max(best, buy(id));
                else if (tier == refill) {
                    const auto value = buy(id);
                    worst = worst ? std::min(*worst, value) : value;
                }
            }
            if (worst) best = std::max(best, *worst);
        }
        hi = std::max(hi, best);
        lo = std::max(lo, best);
    }
    if (ours) {
        if (sole(lo, threshold)) return ProofVerdict::ClosingChoice;
        if (!sole(hi, threshold)) return ProofVerdict::ProverCannotWin;
    } else {
        if (sole(threshold, hi)) return ProofVerdict::ProverWins;
        if (!sole(threshold, lo)) return ProofVerdict::ProverCannotWin;
    }
    return ProofVerdict::Open;
}

// A local witness, even off the original path: independently check that the
// selected legal action, with its best cleanup, wins at THIS closing. The same
// rule selects that cleanup when the observation arrives after an owed draw.
std::optional<TurnChoice> ProofGame::closing_choice(const ProofNode& node) {
    const auto& s = node.decision.state;
    if (!prover_chooses(node) || !closes_round(s)) return {};
    std::vector<TurnChoice> legal;
    choices(node, legal);
    const auto& p = s.players[prover_];
    for (const auto& choice : legal) {
        Score score{p.prestige, -p.purchased_cards};
        int noble = 0;
        if (choice.phase == DecisionPhase::Cleanup) {
            if (choice.noble_slot) noble = catalog_->noble(*s.noble_ids[*choice.noble_slot]).prestige;
        } else {
            const auto& primary = choice.primary;
            if (primary.family == PrimaryFamily::BuyReserved || primary.family == PrimaryFamily::BuyVisible) {
                score.first += catalog_->card(*primary.target_card_id).prestige;
                --score.second;
            }
            for (std::size_t i = 0; i < s.noble_ids.size(); ++i) {
                if (choice.eligible_nobles & (1U << i)) noble = std::max<int>(noble, catalog_->noble(*s.noble_ids[i]).prestige);
            }
        }
        score.first += noble;
        bool wins = true;
        for (std::size_t i = 0; i < s.player_count; ++i) {
            if (i != prover_) wins &= sole(score, {s.players[i].prestige, -s.players[i].purchased_cards});
        }
        if (wins) return choice;
    }
    return {};
}
}  // namespace cppsml::internal
