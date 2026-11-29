#include "solver_internal.hpp"

#include <algorithm>

namespace cppsml::internal {
namespace {

// Is the requested prover observation in this plan's domain? Only an exact hit
// returns true. Resources and revealed identities below are necessary conditions,
// not substitutes for membership. Nothing reads an opponent's hidden identity.
bool reaches(ProofGame& game, const SecurePlan& plan, const ProofNode& node, const ProofNode& target) {
    if (node.kind == ProofNodeKind::Terminal) return false;
    const State& now = node.decision.state;
    const State& goal = target.decision.state;
    if (now.game_ply > goal.game_ply || now.starting_player != goal.starting_player) return false;
    const auto turns = goal.game_ply - now.game_ply;
    if (turns == 0) {
        if (node.kind == target.kind) return now == goal;
        // Only MAIN -> draw -> CLEANUP can still reach a decision this ply.
        if (target.kind != ProofNodeKind::Cleanup || node.kind == ProofNodeKind::Cleanup) return false;
    }
    for (unsigned seat = 0; seat < now.player_count; ++seat) {
        const PlayerState& from = now.players[seat];
        const PlayerState& to = goal.players[seat];
        const unsigned offset = (seat + now.player_count - now.current_player) % now.player_count;
        if (offset > turns || (offset == turns && target.kind == ProofNodeKind::Main)) {
            // No intervening turn of this seat, so its holdings cannot have changed.
            if (from != to) return false;
        } else if (from.purchased_cards > to.purchased_cards || from.prestige > to.prestige) {
            return false;
        }
    }
    if ((now.unknown_card_ids & goal.unknown_card_ids) != goal.unknown_card_ids) return false;
    // New occupants of market slots can only come from the then-unknown deck.
    for (std::size_t slot = 0; slot < goal.market_card_ids.size(); ++slot) {
        const auto card = goal.market_card_ids[slot];
        if (card && now.market_card_ids[slot] != card &&
            !now.unknown_card_ids.contains(*card)) return false;
    }
    ProofNode child;
    if (node.kind == ProofNodeKind::Chance) {
        std::vector<std::uint16_t> cards;
        game.outcomes(node, cards);
        for (const auto card : cards) {
            // The prover observes this draw. Its identity never becomes unknown again.
            if (goal.unknown_card_ids.contains(card)) continue;
            game.after_outcome(node, card, child);
            if (reaches(game, plan, child, target)) return true;
        }
    } else {
        std::vector<TurnChoice> choices;
        game.choices(node, choices);
        if (game.prover_chooses(node)) {
            const auto* step = plan_choice(plan, node, choices);
            if (!step) return false;
            game.after_choice(node, *step, child);
            return reaches(game, plan, child, target);
        }
        for (const auto& reply : choices) {
            game.after_choice(node, reply, child);
            if (reaches(game, plan, child, target)) return true;
        }
    }
    return false;
}

}  // namespace

std::optional<TurnChoice> ProofCertificate::choice(const ProofNode& target, ProofGame& game) const {
    const auto ply = target.decision.state.game_ply;
    if (ply < start_ply || ply - start_ply >= horizon_turns || !game.prover_chooses(target)) return {};
    if (has_closing_rule) {
        if (auto choice = game.closing_choice(target)) return choice;
    }
    if (!moves.empty()) {
        if (const auto found = moves.find(proof_key(target)); found != moves.end()) return found->second;
    }
    for (const auto& cut : plans) {
        if (cut.plan.empty() || ply < cut.plan.front().ply || ply > cut.plan.back().ply) continue;
        if (!reaches(game, cut.plan, cut.origin, target)) continue;
        std::vector<TurnChoice> choices;
        game.choices(target, choices);
        if (const auto* step = plan_choice(cut.plan, target, choices)) return *step;
    }
    return {};
}

}  // namespace cppsml::internal
