#include "solver_internal.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

// Independent evidence for the solver: a certificate checked over complete worlds with the
// engine's authoritative choices and decks, and an exhaustive AND/OR evaluation.
namespace cppsml::internal {
namespace {

ProofNodeKind decision_kind(const Decision& decision) {
    return decision.phase == DecisionPhase::Main ? ProofNodeKind::Main : ProofNodeKind::Cleanup;
}

class WorldChecker {
public:
    WorldChecker(
        const ProofCertificate& certificate,
        const std::uint32_t max_game_plies,
        const Catalog& catalog,
        const std::uint64_t node_limit)
        : certificate_(certificate),
          projector_(certificate.prover, certificate.knowledge, max_game_plies, catalog),
          max_game_plies_(max_game_plies),
          catalog_(catalog),
          node_limit_(node_limit) {}

    // Whether the certificate wins every play from the complete world `world`.
    bool check(const Decision& world) {
        if (++check_.nodes > node_limit_) {
            incomplete_ = true;
            return true;
        }
        ProofNode node{decision_kind(world), world, std::nullopt, 0, std::nullopt};
        const ProofKey key = proof_key(node);
        if (passed_.contains(key)) return true;
        if (world.state.game_ply - certificate_.start_ply >= certificate_.horizon_turns) {
            return fail("a play outlasts the horizon");
        }
        const std::vector<TurnChoice> legal = decision_choices(world, max_game_plies_, catalog_);
        if (world.state.current_player == certificate_.prover) {
            projector_.project(node.decision.state);
            const auto choice = certificate_.choice(node, projector_);
            if (!choice) {
                return fail("the certificate has no choice for an observation");
            }
            if (std::find(legal.begin(), legal.end(), *choice) == legal.end()) {
                return fail("a certified choice is illegal in a compatible world");
            }
            if (!play(world, *choice)) return false;
        } else {
            for (const TurnChoice& choice : legal) {
                if (!play(world, choice)) return false;
                if (incomplete_) break;
            }
        }
        passed_.insert(key);
        return true;
    }

    // Only an exhaustive, valid traversal measures the exact worst duration.
    CertificateCheck result() {
        if (check_.failure.empty()) {
            check_.verdict = incomplete_ ? CertificateVerdict::Incomplete : CertificateVerdict::Valid;
            if (!incomplete_) check_.longest_win = longest_;
        }
        return check_;
    }

    std::uint64_t& worlds() { return check_.worlds; }
    bool stopped() const { return !check_.failure.empty() || incomplete_; }

private:
    bool fail(std::string reason) {
        check_.verdict = CertificateVerdict::Invalid;
        check_.failure = std::move(reason);
        return false;
    }

    bool won(const TerminalFacts& terminal, const State& final_state) {
        if (final_state.game_ply - certificate_.start_ply > certificate_.horizon_turns) {
            return fail("a terminal outlasts the horizon");
        }
        if (sole_winner(terminal.winners) != certificate_.prover) {
            return fail("a play ends without the prover's win");
        }
        longest_ = std::max(longest_, final_state.game_ply - certificate_.start_ply);
        return true;
    }

    bool settle(const TurnStep& step) {
        if (!step.terminal) return check(step.decision);
        return won(*step.terminal, step.decision.state);
    }

    // Every card of the world's own deck: a complete world's unknown set is its deck.
    bool play(const Decision& world, const TurnChoice& choice) {
        if (world.phase == DecisionPhase::Cleanup) {
            return settle(apply_cleanup(world, choice, max_game_plies_, catalog_));
        }
        const MainOutcome outcome = apply_main(world, choice, max_game_plies_, catalog_);
        if (outcome.terminal) return won(*outcome.terminal, outcome.state);
        if (!outcome.draw) return settle(resolve_main(outcome, std::nullopt, max_game_plies_, catalog_));
        for (const std::uint16_t card : outcome.outcome_card_ids) {
            if (!settle(resolve_main(outcome, card, max_game_plies_, catalog_))) return false;
            if (incomplete_) break;
        }
        return true;
    }

    const ProofCertificate& certificate_;
    ProofGame projector_;
    std::uint32_t max_game_plies_;
    const Catalog& catalog_;
    std::uint64_t node_limit_;
    CertificateCheck check_;
    bool incomplete_{};
    std::uint32_t longest_{};
    std::unordered_set<ProofKey, ProofKeyHash> passed_;
};

// Calls `visit` with every complete world of `state`: each injective, tier-matched
// assignment of the unknown cards to the reserves whose identity `state` lacks.
template <typename Visit>
bool each_world(State& state, const Catalog& catalog, const std::size_t seat, const std::size_t slot,
                Visit&& visit) {
    if (seat == kPlayerCount) return visit(state);
    if (slot == kReserveSlotsPerPlayer) return each_world(state, catalog, seat + 1, 0, visit);
    std::optional<Reserve>& reserve = state.players[seat].reserves[slot];
    if (!reserve || reserve->card_id) return each_world(state, catalog, seat, slot + 1, visit);
    const auto unknown = state.unknown_card_ids;
    for (const std::uint16_t card : unknown) {
        if (catalog.card(card).tier != reserve->tier) continue;
        reserve->card_id = card;
        state.unknown_card_ids.erase(card);
        const bool more = each_world(state, catalog, seat, slot + 1, visit);
        state.unknown_card_ids = unknown;
        reserve->card_id.reset();
        if (!more) return false;
    }
    return true;
}

struct Exhaustive {
    ProofGame& game;
    std::uint32_t start_ply;
    std::uint32_t horizon_turns;
    std::uint64_t budget;
    bool exhausted{};

    bool wins(const ProofNode& node) {
        if (node.kind == ProofNodeKind::Terminal) return game.wins(*node.terminal);
        if (node.decision.state.game_ply - start_ply >= horizon_turns) return false;
        if (budget == 0) {
            exhausted = true;
            return false;
        }
        --budget;
        ProofNode child;
        if (node.kind == ProofNodeKind::Chance) {
            std::vector<std::uint16_t> cards;
            game.outcomes(node, cards);
            for (const std::uint16_t card : cards) {
                game.after_outcome(node, card, child);
                if (!wins(child)) return false;
            }
            return true;
        }
        std::vector<TurnChoice> choices;
        game.choices(node, choices);
        const bool chooses = game.prover_chooses(node);
        for (const TurnChoice& choice : choices) {
            game.after_choice(node, choice, child);
            if (wins(child) == chooses) return chooses;
        }
        return !chooses;
    }
};

}  // namespace

CertificateCheck check_certificate(
    const ProofCertificate& certificate,
    const Decision& root,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::uint64_t node_limit) {
    WorldChecker checker(certificate, max_game_plies, catalog, node_limit);
    State state = root.state;
    each_world(state, catalog, 0, 0, [&](const State& world) {
        ++checker.worlds();
        checker.check(Decision{world, root.phase});
        return !checker.stopped();
    });
    return checker.result();
}

std::optional<bool> exhaustive_win(
    ProofGame& game,
    const ProofNode& root,
    const std::uint32_t start_ply,
    const std::uint32_t horizon_turns,
    const std::uint64_t node_limit) {
    Exhaustive search{game, start_ply, horizon_turns, node_limit};
    const bool wins = search.wins(root);
    if (search.exhausted) return std::nullopt;
    return wins;
}

}  // namespace cppsml::internal
