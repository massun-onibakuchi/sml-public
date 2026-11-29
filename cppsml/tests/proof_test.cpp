#include "splendor/seed.hpp"
#include "splendor/detail/payment.hpp"
#include "cppsml/dfpn/proof.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/game.hpp"
#include "endgame_fixtures.hpp"
#include "dfpn/solver_internal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace cppsml;
using fixtures::closer_can_score;
using fixtures::closer_threatens_win;
using fixtures::starter_can_close;

Catalog load_catalog() {
    return Catalog::load(
        CPPSML_CATALOG);
}

Decision main_of(const State& state) { return Decision{state, DecisionPhase::Main}; }

SureWinResult prove(
    const Decision& decision,
    const std::uint8_t seat,
    const std::uint32_t horizon,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::uint32_t budget = 200'000) {
    return prove_sure_win(observe(decision, seat), {horizon, budget}, max_game_plies, catalog);
}

// The certificate of a proven query, checked over every compatible complete world.
internal::CertificateCheck certify(
    const Decision& view,
    const std::uint8_t seat,
    const std::uint32_t horizon,
    const std::uint32_t max_game_plies,
    const Catalog& catalog) {
    internal::ProofSolver solver(max_game_plies, catalog);
    internal::ProofQuery query;
    query.prover = seat;
    query.start_ply = view.state.game_ply;
    query.horizon_turns = horizon;
    query.node_budget = 1'000'000;
    if (solver.solve(internal::decision_node(view), query).status != internal::ProofStatus::Proven) {
        throw std::logic_error("the query is not proven");
    }
    return internal::check_certificate(
        solver.certificate(), view, max_game_plies, catalog, 5'000'000);
}

// Plays a staged game from `decision` with a greedy builder's weights, recording every
// discretionary decision once some seat holds `prestige`: the actor's view and the
// complete world. Blind reservations are common enough to leave concealed cards about.
struct Sample {
    Decision world;
    Decision view;
};

std::vector<Sample> endgame_samples(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t games,
    const std::uint16_t prestige) {
    std::vector<Sample> samples;
    for (std::uint64_t game = 0; game < games; ++game) {
        const std::uint64_t seed = derive64(20261105, "proof-test-game", {{game}});
        Decision decision = main_of(initial_state(catalog, cppsml::kPlayerCount, max_game_plies, seed));
        for (std::uint64_t step = 0;; ++step) {
            const std::vector<TurnChoice> choices =
                decision_choices(decision, max_game_plies, catalog);
            const auto& players = decision.state.players;
            if (choices.size() > 1
                && std::any_of(players.begin(), players.end(), [&](const PlayerState& player) {
                       return player.prestige >= prestige;
                   })) {
                samples.push_back(Sample{decision, observe_actor(decision).decision()});
            }
            std::vector<double> weights;
            for (const TurnChoice& choice : choices) {
                double weight = 1.0;
                if (choice.phase == DecisionPhase::Main) {
                    const Primary& primary = choice.primary;
                    if (primary.family == PrimaryFamily::BuyVisible
                        || primary.family == PrimaryFamily::BuyReserved) {
                        weight = 6.0 + 4.0 * catalog.card(*primary.target_card_id).prestige;
                    } else if (primary.family == PrimaryFamily::ReserveBlind) {
                        weight = 1.5;
                    } else if (primary.family == PrimaryFamily::Take && !is_null_take(primary)) {
                        weight = 2.0;
                    } else {
                        weight = 0.3;
                    }
                }
                weights.push_back(weight);
            }
            const TurnChoice& choice =
                choices[sample_categorical(weights, derive64(seed, "choice", {{step}}))];
            TurnStep next;
            if (decision.phase == DecisionPhase::Cleanup) {
                next = apply_cleanup(decision, choice, max_game_plies, catalog);
            } else {
                MainOutcome outcome = apply_main(decision, choice, max_game_plies, catalog);
                if (outcome.terminal) break;
                std::optional<std::uint16_t> card;
                if (outcome.draw) {
                    const std::vector<double> uniform(outcome.outcome_card_ids.size(), 1.0);
                    card = outcome.outcome_card_ids[sample_categorical(
                        uniform, derive64(seed, "draw", {{step}}))];
                }
                next = resolve_main(std::move(outcome), card, max_game_plies, catalog);
            }
            if (next.terminal) break;
            decision = std::move(next.decision);
        }
    }
    return samples;
}

// The exact fewest own turns before buying a card of cost (c0, c1, 0, 0, 0), from every
// resource state of its two colors, in a one-seat game that allows at least every real
// turn: a bank of `supply` per color that no other seat holds, one token of each of up to
// two colors or two of one color while four remain, a gold up to five, a purchase that
// grants any bonus for any payment, and any returns that end within the hold limit.
// Bonuses beyond the cost and tokens of other colors cannot help, so neither is modelled.
class RelaxedPurchaseGame {
public:
    static constexpr int kUnreachable = std::numeric_limits<int>::max() / 2;
    static constexpr int kGoldMost = 5;

    RelaxedPurchaseGame(const int c0, const int c1, const int supply)
        : c0_(c0), c1_(c1), supply_(supply),
          turns_(static_cast<std::size_t>((c0 + 1) * (c1 + 1) * cells()), kUnreachable),
          least_(turns_.size(), kUnreachable) {
        for_each([&](const int b0, const int b1, const int t0, const int t1, const int g) {
            const int short_by = std::max(0, c0_ - b0 - t0) + std::max(0, c1_ - b1 - t1);
            if (short_by <= g) turns_[index(b0, b1, t0, t1, g)] = 0;
        });
        for (bool changed = true; changed;) {
            changed = false;
            refresh_least();
            for_each([&](const int b0, const int b1, const int t0, const int t1, const int g) {
                int& turns = turns_[index(b0, b1, t0, t1, g)];
                const int before = turns;
                const auto reach = [&](const int nb0, const int nb1, const int n0, const int n1, const int ng) {
                    turns = std::min(turns, 1 + least_[index(nb0, nb1, n0, n1, ng)]);
                };
                reach(b0, b1, t0, t1, g);
                if (t0 < supply_) reach(b0, b1, t0 + 1, t1, g);
                if (t1 < supply_) reach(b0, b1, t0, t1 + 1, g);
                if (t0 < supply_ && t1 < supply_) reach(b0, b1, t0 + 1, t1 + 1, g);
                if (supply_ - t0 >= 4) reach(b0, b1, t0 + 2, t1, g);
                if (supply_ - t1 >= 4) reach(b0, b1, t0, t1 + 2, g);
                if (g < kGoldMost) reach(b0, b1, t0, t1, g + 1);
                if (b0 < c0_) reach(b0 + 1, b1, t0, t1, g);
                if (b1 < c1_) reach(b0, b1 + 1, t0, t1, g);
                if (turns < before) changed = true;
            });
        }
    }

    // Calls `visit(b0, b1, t0, t1, g)` for every state within the hold limit.
    template <typename Visit>
    void for_each(Visit&& visit) const {
        for (int b0 = 0; b0 <= c0_; ++b0) {
            for (int b1 = 0; b1 <= c1_; ++b1) {
                for (int t0 = 0; t0 <= supply_; ++t0) {
                    for (int t1 = 0; t1 <= supply_; ++t1) {
                        for (int g = 0; g <= kGoldMost && t0 + t1 + g <= 10; ++g) visit(b0, b1, t0, t1, g);
                    }
                }
            }
        }
    }

    int turns(const int b0, const int b1, const int t0, const int t1, const int g) const {
        return turns_[index(b0, b1, t0, t1, g)];
    }

private:
    int cells() const { return (supply_ + 1) * (supply_ + 1) * (kGoldMost + 1); }
    std::size_t index(const int b0, const int b1, const int t0, const int t1, const int g) const {
        return static_cast<std::size_t>(
            (((b0 * (c1_ + 1) + b1) * (supply_ + 1) + t0) * (supply_ + 1) + t1) * (kGoldMost + 1) + g);
    }

    // `least_` at a token vector: the fewest turns from any vector at or below it within
    // the hold limit -- where returns and payments may lead. States above the limit stay
    // unreachable themselves but pass on the minimum below them.
    void refresh_least() {
        for (int b0 = 0; b0 <= c0_; ++b0) {
            for (int b1 = 0; b1 <= c1_; ++b1) {
                for (int t0 = 0; t0 <= supply_; ++t0) {
                    for (int t1 = 0; t1 <= supply_; ++t1) {
                        for (int g = 0; g <= kGoldMost; ++g) {
                            int least = t0 + t1 + g <= 10 ? turns_[index(b0, b1, t0, t1, g)] : kUnreachable;
                            if (t0 > 0) least = std::min(least, least_[index(b0, b1, t0 - 1, t1, g)]);
                            if (t1 > 0) least = std::min(least, least_[index(b0, b1, t0, t1 - 1, g)]);
                            if (g > 0) least = std::min(least, least_[index(b0, b1, t0, t1, g - 1)]);
                            least_[index(b0, b1, t0, t1, g)] = least;
                        }
                    }
                }
            }
        }
    }

    int c0_;
    int c1_;
    int supply_;
    std::vector<int> turns_;
    std::vector<int> least_;
};

}  // namespace

// Small workloads seldom exercise the narrow -> wide row-address transition.
// Rehash must retain open work and large witness indices, not just solved tags.
TEST(SureWinProof, TableRetainsProgressAcrossIndexWidening) {
    internal::ProofTable table;
    auto key_of = [](std::uint32_t i) {
        internal::LevelKey key;
        for (unsigned j = 0; j < 4; ++j) key.bytes[j] = static_cast<std::uint8_t>(i >> (8 * j));
        return key;
    };
    constexpr unsigned count = 65'537;
    for (unsigned i = 0; i < count; ++i) {
        const auto key = key_of(i);
        table.store(key, key.hash(), {i + 1, count - i}, 65000);
    }
    for (unsigned i = 0; i < count; ++i) {
        const auto key = key_of(i);
        const auto* entry = table.find(key, key.hash());
        ASSERT_NE(entry, nullptr);
        ASSERT_EQ(entry->numbers.pn, i + 1);
        ASSERT_EQ(entry->numbers.dn, count - i);
        ASSERT_EQ(entry->best, 65000);
    }
    table.clear();
    // Simulate a complete hash collision in this level, not just a common home slot.
    const auto a = key_of(0), b = key_of(1);
    table.store(a, 42, {1, 17}, 1);
    table.store(b, 42, {19, 2}, 2);
    table.store(a, 42, {0, 99}, 501);
    ASSERT_EQ(table.find(a, 42)->best, 501);
    ASSERT_EQ(table.find(b, 42)->numbers.pn, 19U);
    const auto stale = key_of(count - 1);
    EXPECT_EQ(table.find(stale, stale.hash()), nullptr);
}

TEST(SureWinProof, DetachedMoveKeysDoNotAliasQueryLocalContexts) {
    const auto catalog = load_catalog();
    auto node = internal::decision_node(main_of(initial_state(catalog, kPlayerCount, 512, 42)));
    const auto key = internal::proof_key(node);
    node.decision.state.game_ply += 256;
    EXPECT_NE(internal::proof_key(node), key);
    node.decision.state.game_ply -= 256;
    std::swap(node.decision.state.noble_ids[0], node.decision.state.noble_ids[1]);
    EXPECT_NE(internal::proof_key(node), key);
}

// The closing seat's affordable target-reaching purchase ends the game in its favour; one
// completed turn suffices and the certificate holds in every compatible world.
TEST(SureWinProof, ClosingSeatWinsWithItsFinalPurchase) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const auto [state, card] = closer_can_score(catalog, max_game_plies);
    const Decision root = main_of(state);
    const SureWinResult result = prove(root, state.current_player, 1, max_game_plies, catalog);
    ASSERT_EQ(result.status, SureWinStatus::WinProven);
    ASSERT_TRUE(result.choice);
    EXPECT_EQ(catalog.card(*result.choice->primary.target_card_id).prestige, catalog.card(card).prestige);
    const auto check = certify(root, state.current_player, 1, max_game_plies, catalog);
    EXPECT_EQ(check.verdict, internal::CertificateVerdict::Valid);
    EXPECT_EQ(check.longest_win, 1U);
}

// Reaching the target as the starting seat only starts the final round: the win needs the
// closing seat's every reply covered, one turn beyond the existing exact resolution.
TEST(SureWinProof, StartingSeatTriggerNeedsTheClosingReply) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const auto [state, card] = starter_can_close(catalog, max_game_plies);
    const Decision root = main_of(state);
    const std::uint8_t starter = state.current_player;
    EXPECT_EQ(prove(root, starter, 1, max_game_plies, catalog).status, SureWinStatus::NoForcedWin);
    const SureWinResult result = prove(root, starter, 2, max_game_plies, catalog);
    ASSERT_EQ(result.status, SureWinStatus::WinProven);
    EXPECT_EQ(result.choice->primary.target_card_id, card);
    const auto check = certify(root, starter, 2, max_game_plies, catalog);
    EXPECT_EQ(check.verdict, internal::CertificateVerdict::Valid);
    EXPECT_EQ(check.longest_win, 2U);

    // The closer's affordable reserved card wins its reply: the starter cannot force a win
    // however long it looks, while the closer proves its own win from its view of the
    // starter's decision, covering every starter choice.
    const State threatened = closer_threatens_win(catalog, max_game_plies);
    const Decision threat = main_of(threatened);
    const auto closer = next_seat(threatened, threatened.current_player);
    EXPECT_EQ(prove(threat, threatened.current_player, 4, max_game_plies, catalog).status,
              SureWinStatus::NoForcedWin);
    const SureWinResult reply = prove(threat, closer, 2, max_game_plies, catalog);
    EXPECT_EQ(reply.status, SureWinStatus::WinProven);
    EXPECT_FALSE(reply.choice) << "the prover does not act at the root";
}

// The starter, to move, holds the cost of a market card that takes it to the target; the
// closer holds the cost of scoring market cards and stands one point above what any of
// them needs to reach 15. With two such threats, whichever card the starter takes, the
// closer buys another and finishes on 16: the opponent purchase race refutes the root in
// one node, where the envelope alone only reaches the target, and the exhaustive reference
// agrees. With one threat the starter can take it, so the race must leave the root open.
TEST(SureWinProof, OpponentPurchaseRaceRefutesOnlyUnavoidableThreats) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::uint32_t horizon = 2;
    constexpr std::size_t gold = static_cast<std::size_t>(Color::Gold);
    State base = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    base.game_ply = 2;
    base.current_player = base.starting_player;
    const std::uint8_t starter = base.starting_player;
    const std::uint8_t closer = next_seat(base, starter);
    // Hands `seat` the cost from the bank, gold standing in for missing colored tokens.
    const auto hand = [&](State& state, const std::uint8_t seat,
                          const std::array<std::uint8_t, kGemColorCount>& cost) {
        int held = 0;
        for (std::size_t color = 0; color < kGemColorCount; ++color) {
            const auto own = std::min(cost[color], state.bank_tokens[color]);
            const auto wild = static_cast<std::uint8_t>(cost[color] - own);
            if (wild > state.bank_tokens[gold]) return false;
            state.players[seat].tokens[color] = own;
            state.players[seat].tokens[gold] = static_cast<std::uint8_t>(state.players[seat].tokens[gold] + wild);
            state.bank_tokens[color] = static_cast<std::uint8_t>(state.bank_tokens[color] - own);
            state.bank_tokens[gold] = static_cast<std::uint8_t>(state.bank_tokens[gold] - wild);
            held += cost[color];
        }
        return held <= 10;
    };
    const auto build = [&](const std::vector<std::uint16_t>& threats, const std::uint16_t own)
        -> std::optional<State> {
        State state = base;
        std::array<std::uint8_t, kGemColorCount> cost{};
        std::uint32_t least = kTargetPrestige;
        for (const std::uint16_t id : threats) {
            least = std::min<std::uint32_t>(least, catalog.card(id).prestige);
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                cost[color] = std::max(cost[color], catalog.card(id).cost[color]);
            }
        }
        if (least < 2 || !hand(state, closer, cost) || !hand(state, starter, catalog.card(own).cost)) {
            return std::nullopt;
        }
        state.players[closer].prestige = static_cast<std::uint16_t>(kTargetPrestige + 1 - least);
        state.players[starter].prestige = static_cast<std::uint16_t>(kTargetPrestige - catalog.card(own).prestige);
        if (!validate_state(state, max_game_plies, catalog)) return std::nullopt;
        return state;
    };
    std::vector<std::uint16_t> market;
    for (const auto& id : base.market_card_ids) {
        if (id && catalog.card(*id).prestige > 0) market.push_back(*id);
    }
    std::optional<State> two;
    std::optional<State> one;
    for (std::size_t a = 0; a < market.size() && !two; ++a) {
        for (std::size_t b = a + 1; b < market.size() && !two; ++b) {
            for (const std::uint16_t own : market) {
                if (own == market[a] || own == market[b]) continue;
                two = build({market[a], market[b]}, own);
                one = build({market[a]}, own);
                if (two && one) break;
                two.reset();
            }
        }
    }
    ASSERT_TRUE(two && one) << "no market supports the fixture";

    internal::ProofSolver solver(max_game_plies, catalog);
    internal::ProofGame game(starter, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
    const auto root = [&](const State& state) {
        return internal::decision_node(observe(main_of(state), starter).decision());
    };
    const auto solve = [&](const State& state, const std::uint64_t budget, const bool race) {
        internal::ProofQuery query;
        query.prover = starter;
        query.start_ply = state.game_ply;
        query.horizon_turns = horizon;
        query.node_budget = budget;
        query.terms.race = race;
        return solver.solve(root(state), query).status;
    };
    EXPECT_EQ(internal::exhaustive_win(game, root(*two), two->game_ply, horizon, 2'000'000),
              std::optional<bool>{false});
    EXPECT_EQ(solve(*two, 1, false), internal::ProofStatus::Unknown);
    EXPECT_EQ(solve(*two, 1, true), internal::ProofStatus::Disproven);

    const std::optional<bool> exact =
        internal::exhaustive_win(game, root(*one), one->game_ply, horizon, 2'000'000);
    ASSERT_TRUE(exact);
    EXPECT_EQ(solve(*one, 1, true), internal::ProofStatus::Unknown);
    EXPECT_EQ(solve(*one, 200'000, true) == internal::ProofStatus::Proven, *exact);
}

// The starter holds two reserved scoring cards that its tokens pay for in turn, two own
// turns short of the target; the closer, far behind, cannot catch up by the closing after
// the starter's trigger. The win covers every closer reply and draw at the middle turn, yet
// a secured plan decides the root: the plan-free solver needs search to agree, the
// reference agrees, and the certificate follows the plan in every compatible world. A
// closer within reach of a tie it wins on purchases voids the plan, as the reference does
// the win.
TEST(SureWinProof, SecuredPlanProvesAMultiTurnWinWithoutSearch) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::uint32_t horizon = 4;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    state.game_ply = 2;
    state.current_player = state.starting_player;
    const std::uint8_t starter = state.starting_player;
    const std::uint8_t closer = next_seat(state, starter);
    std::vector<std::uint16_t> picked;
    std::array<std::uint8_t, kGemColorCount> hand{};
    for (const std::uint16_t id : state.unknown_card_ids) {
        const Card& card = catalog.card(id);
        if (picked.size() == 2 || card.prestige == 0) continue;
        std::array<std::uint8_t, kGemColorCount> joint = hand;
        int total = 0;
        bool fits = true;
        for (std::size_t color = 0; color < kGemColorCount; ++color) {
            joint[color] = static_cast<std::uint8_t>(joint[color] + card.cost[color]);
            total += joint[color];
            fits = fits && joint[color] <= state.bank_tokens[color];
        }
        if (!fits || total > 10) continue;
        hand = joint;
        picked.push_back(id);
    }
    ASSERT_EQ(picked.size(), 2U);
    PlayerState& prover = state.players[starter];
    int gained = 0;
    for (std::size_t slot = 0; slot < picked.size(); ++slot) {
        prover.reserves[slot] = Reserve{catalog.card(picked[slot]).tier, picked[slot], false};
        state.unknown_card_ids.erase(picked[slot]);
        gained += catalog.card(picked[slot]).prestige;
    }
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        prover.tokens[color] = hand[color];
        state.bank_tokens[color] = static_cast<std::uint8_t>(state.bank_tokens[color] - hand[color]);
    }
    prover.prestige = static_cast<std::uint16_t>(static_cast<int>(kTargetPrestige) - gained);
    ASSERT_TRUE(validate_state(state, max_game_plies, catalog));

    internal::ProofSolver solver(max_game_plies, catalog);
    const auto solve = [&](const State& position, const bool plan) {
        internal::ProofQuery query;
        query.prover = starter;
        query.start_ply = position.game_ply;
        query.horizon_turns = horizon;
        query.node_budget = 2'000'000;
        query.terms.secure_plan = plan;
        // One horizon only: the node count is the plan's own.
        query.deepening = false;
        return solver.solve(internal::decision_node(main_of(position)), query);
    };
    const internal::ProofOutcome planned = solve(state, true);
    ASSERT_EQ(planned.status, internal::ProofStatus::Proven);
    EXPECT_EQ(planned.nodes, 1U);
    ASSERT_TRUE(planned.choice);
    EXPECT_EQ(planned.choice->primary.family, PrimaryFamily::BuyReserved);
    internal::ProofCertificate certificate = solver.certificate();
    const internal::CertificateCheck check =
        internal::check_certificate(certificate, main_of(state), max_game_plies, catalog, 20'000'000);
    EXPECT_EQ(check.verdict, internal::CertificateVerdict::Valid) << check.failure;
    EXPECT_EQ(check.longest_win, horizon);
    const internal::ProofOutcome searched = solve(state, false);
    EXPECT_EQ(searched.status, internal::ProofStatus::Proven);
    EXPECT_GT(searched.nodes, 100U);
    internal::ProofGame game(starter, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
    // A detached invocation may present the same legal purchase and ply, but with
    // a rival already too far ahead. Legality of the step is not a membership test.
    State unrelated = state;
    unrelated.players[closer].prestige = kTargetPrestige - 1;
    EXPECT_FALSE(certificate.choice(internal::decision_node(main_of(unrelated)), game));
    // The independent oracle must reject a broken step, not accept the theorem
    // in lieu of executing it (or crash while decoding the witness).
    ASSERT_FALSE(certificate.plans.empty());
    certificate.plans.front().plan.front().card = kCardCount;
    EXPECT_EQ(internal::check_certificate(certificate, main_of(state), max_game_plies, catalog, 2000).verdict,
              internal::CertificateVerdict::Invalid);
    EXPECT_EQ(internal::exhaustive_win(game, internal::decision_node(main_of(state)), state.game_ply,
                                       horizon, 20'000'000),
              std::optional<bool>{true});

    std::vector<std::uint16_t> market;
    for (const auto& id : state.market_card_ids) {
        if (id) market.push_back(*id);
    }
    State reach = state;
    const std::uint16_t threat = fixtures::scoring_card(catalog, reach, market);
    fixtures::hand_cost_to(catalog, reach, closer, threat);
    reach.players[closer].prestige =
        static_cast<std::uint16_t>(kTargetPrestige - catalog.card(threat).prestige);
    ASSERT_TRUE(validate_state(reach, max_game_plies, catalog));
    internal::ProofBounds bounds(starter, max_game_plies, catalog, {});
    EXPECT_NE(bounds.classify(internal::decision_node(main_of(reach)), horizon, nullptr),
              internal::ProofVerdict::ProverSecures);
    const std::optional<bool> exact = internal::exhaustive_win(
        game, internal::decision_node(main_of(reach)), reach.game_ply, horizon, 20'000'000);
    ASSERT_TRUE(exact);
    EXPECT_EQ(solve(reach, true).status == internal::ProofStatus::Proven, *exact);
}

// A choice is proven losing when another seat forces its win after it, from public
// knowledge: every starter choice loses to the closer's reserved purchase, while the
// starter's own winning purchase is not losing and nothing is proven within one turn. The
// closer's purchase cannot be disturbed, so a secured plan proves each loss at the first
// node after the choice: a one-node budget suffices and is never exceeded.
TEST(SureWinProof, LosingChoicesAreProvenFromPublicKnowledge) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const State threatened = closer_threatens_win(catalog, max_game_plies);
    const Decision threat = main_of(threatened);
    const PlayerView starter_view = observe_actor(threat);
    const std::vector<TurnChoice> replies = decision_choices(threat, max_game_plies, catalog);
    ASSERT_GT(replies.size(), 1U);
    std::size_t losing = 0;
    for (const TurnChoice& choice : replies) {
        const LosingChoiceResult verdict =
            prove_losing_choice(starter_view, choice, {2, 200'000}, max_game_plies, catalog);
        losing += verdict.losing;
        EXPECT_GT(verdict.nodes, 0U);
        EXPECT_FALSE(
            prove_losing_choice(starter_view, choice, {1, 200'000}, max_game_plies, catalog)
                .losing)
            << "the closer needs its own turn to win";
        // A settled primary has already used one turn of the caller's horizon.
        // Even for H=4 the first closing is at H=2, not an empty H=1 level.
        for (const auto horizon : {2U, 4U}) {
            const LosingChoiceResult least =
                prove_losing_choice(starter_view, choice, {horizon, 1}, max_game_plies, catalog);
            EXPECT_TRUE(least.losing) << "the secured plan decides the first node";
            EXPECT_EQ(least.nodes, 1U);
        }
    }
    EXPECT_EQ(losing, replies.size());

    const auto [safe, card] = starter_can_close(catalog, max_game_plies);
    const Decision root = main_of(safe);
    const PlayerView view = observe_actor(root);
    for (const TurnChoice& choice : decision_choices(root, max_game_plies, catalog)) {
        if (choice.primary.target_card_id != card) continue;
        EXPECT_FALSE(prove_losing_choice(view, choice, {4, 200'000}, max_game_plies, catalog).losing);
    }
    EXPECT_THROW(
        static_cast<void>(prove_losing_choice(
            observe(root, next_seat(safe, safe.current_player)), replies.front(), {2, 100},
            max_game_plies, catalog)),
        std::invalid_argument);
}

// An equal final score goes to fewer purchased cards; equal purchases draw, and a draw is
// not a win.
TEST(SureWinProof, ScoreTiesGoToFewerPurchases) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    for (const auto& [starting_cards, status] :
         {std::pair{std::uint8_t{0}, SureWinStatus::NoForcedWin},
          std::pair{std::uint8_t{1}, SureWinStatus::NoForcedWin},
          std::pair{std::uint8_t{6}, SureWinStatus::WinProven}}) {
        const State state = closer_can_score(catalog, max_game_plies, starting_cards).first;
        EXPECT_EQ(prove(main_of(state), state.current_player, 3, max_game_plies, catalog).status,
                  status)
            << "starting seat holds " << int{starting_cards} << " cards";
    }
}

// Matching prestige by buying costs a card; it cannot repair a purchased-card tie.
// Verify both sides of equality and the bound's certificate, not just its arithmetic.
TEST(SureWinProof, FinalPurchaseTieBreakIsDecidedWithoutExpansion) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    for (const std::uint8_t starting_cards : {0, 1, 2}) {
        const State state = closer_can_score(catalog, max_game_plies, starting_cards).first;
        const Decision root = main_of(state);
        const auto closer = state.current_player;
        const auto starter = state.starting_player;
        internal::ProofGame game(closer, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
        EXPECT_EQ(internal::exhaustive_win(
                      game, internal::decision_node(observe(root, closer).decision()),
                      state.game_ply, 1, 200'000),
                  starting_cards > 1);
        if (starting_cards <= 1) {
            EXPECT_EQ(prove(root, closer, 1, max_game_plies, catalog, 1).status,
                      SureWinStatus::NoForcedWin);
        } else {
            EXPECT_EQ(prove(root, closer, 1, max_game_plies, catalog).status,
                      SureWinStatus::WinProven);
        }
        if (starting_cards == 0) {
            EXPECT_EQ(prove(root, starter, 1, max_game_plies, catalog, 1).status,
                      SureWinStatus::WinProven);
            EXPECT_EQ(certify(observe(root, starter).decision(), starter, 1, max_game_plies, catalog).verdict,
                      internal::CertificateVerdict::Valid);
        } else {
            EXPECT_EQ(prove(root, starter, 1, max_game_plies, catalog).status,
                      SureWinStatus::NoForcedWin);
        }
    }
}

// A public refill on the opening seat's reservation: one actual card wins the
// closing turn, but many do not. Buying after seeing a refill is legal; choosing
// which card refills is not. A known reserved copy changes the universal answer.
TEST(SureWinProof, ClosingRaceSeparatesAnAvailableBuyFromAFavourableRefill) {
    const auto catalog = load_catalog();
    constexpr unsigned cap = 160;
    State base = initial_state(catalog, kPlayerCount, cap, 42);
    const auto closer = static_cast<std::uint8_t>(1 - base.starting_player);
    base.players[closer].prestige = 14;
    auto& pool = base.unknown_card_ids;
    for (auto& slot : base.market_card_ids) {
        if (catalog.card(*slot).tier == 1 && catalog.card(*slot).prestige) {
            auto zero = std::find_if(pool.begin(), pool.end(), [&](auto id) {
                return catalog.card(id).tier == 1 && catalog.card(id).prestige == 0;
            });
            ASSERT_NE(zero, pool.end());
            pool.erase(*zero);
            pool.insert(*slot);
            *slot = *zero;
        }
    }
    const auto scoring = std::find_if(pool.begin(), pool.end(), [&](auto id) {
        const auto& c = catalog.card(id);
        return c.tier == 1 && c.prestige == 1 && *std::max_element(c.cost.begin(), c.cost.end()) == 4;
    });
    ASSERT_NE(scoring, pool.end());
    const auto card = *scoring;
    fixtures::hand_cost_to(catalog, base, closer, card);
    for (const bool guaranteed : {false, true}) {
        State s = base;
        if (guaranteed) {
            s.unknown_card_ids.erase(card);
            s.players[closer].reserves[0] = Reserve{1, card, false};
        }
        ASSERT_TRUE(validate_state(s, cap, catalog));
        auto root = internal::decision_node(main_of(s));
        internal::ProofGame game(closer, internal::ProverKnowledge::OwnView, cap, catalog);
        std::vector<TurnChoice> legal;
        game.choices(root, legal);
        const auto reserve = std::find_if(legal.begin(), legal.end(), [](const auto& c) {
            return c.primary.family == PrimaryFamily::ReserveVisible && c.primary.source_tier == 1;
        });
        ASSERT_NE(reserve, legal.end());
        internal::ProofNode draw;
        game.after_choice(root, *reserve, draw);
        ASSERT_EQ(draw.kind, internal::ProofNodeKind::Chance);
        internal::ProofSolver solver(cap, catalog);
        auto outcome = solver.solve(draw, {closer, internal::ProverKnowledge::OwnView, s.game_ply, 2, 1});
        EXPECT_EQ(outcome.status, guaranteed ? internal::ProofStatus::Proven : internal::ProofStatus::Disproven);
        std::vector<std::uint16_t> cards;
        game.outcomes(draw, cards);
        unsigned winning = 0;
        for (auto id : cards) {
            internal::ProofNode child;
            game.after_outcome(draw, id, child);
            const auto exact = internal::exhaustive_win(game, child, s.game_ply, 2, 10'000);
            ASSERT_TRUE(exact.has_value());
            winning += *exact;
        }
        EXPECT_GT(winning, 0U);
        EXPECT_EQ(winning == cards.size(), guaranteed);
        if (guaranteed) {
            // All replies and reveals from the original world, not just this refill.
            const auto audit = certify(main_of(s), closer, 2, cap, catalog);
            EXPECT_EQ(audit.verdict, internal::CertificateVerdict::Valid) << audit.failure;
        }
    }
}

// The ply cap ends the game without a winner whatever the scores, unless the ordinary
// ending coincides with it.
TEST(SureWinProof, CapOnlyEndingIsNoWin) {
    const Catalog catalog = load_catalog();
    const State starter = starter_can_close(catalog, 3).first;
    EXPECT_EQ(prove(main_of(starter), starter.current_player, 4, 3, catalog).status,
              SureWinStatus::NoForcedWin);
    const State closer = closer_can_score(catalog, 2).first;
    EXPECT_EQ(prove(main_of(closer), closer.current_player, 4, 2, catalog).status,
              SureWinStatus::WinProven);
}

// The budget caps generated nodes, the root's included, even mid-expansion of a wide node;
// an unfinished query is Unknown, never a proof or refutation of a partial expansion.
// Without secured plans the starter's trigger needs the closer's every reply covered.
TEST(SureWinProof, ExhaustedBudgetIsUnknown) {
    const Catalog catalog = load_catalog();
    const State state = starter_can_close(catalog, 160).first;
    internal::ProofSolver solver(160, catalog);
    const internal::ProofNode root = internal::decision_node(main_of(state));
    internal::ProofQuery first;
    first.prover = state.current_player;
    first.start_ply = state.game_ply;
    first.horizon_turns = 2;
    first.node_budget = 1;
    first.terms.secure_plan = false;
    const internal::ProofOutcome result = solver.solve(root, first);
    EXPECT_EQ(result.status, internal::ProofStatus::Unknown);
    EXPECT_FALSE(result.choice);
    EXPECT_EQ(result.nodes, 1U);

    // The initial deal is refuted in one node at the first closing. No node
    // remains for the next window; neither run it nor promote the shorter verdict.
    const State opening = initial_state(catalog, cppsml::kPlayerCount, 160, 42);
    for (const auto& [horizon, status] : {
             std::pair{2U, SureWinStatus::NoForcedWin}, std::pair{4U, SureWinStatus::Unknown}}) {
        const auto bounded = prove(main_of(opening), opening.current_player, horizon, 160, catalog, 1);
        EXPECT_EQ(bounded.status, status);
        EXPECT_EQ(bounded.nodes, 1U);
    }

    for (const bool bounds : {true, false}) {
        for (const std::uint64_t budget : {2U, 7U, 60U, 400U}) {
            internal::ProofQuery query;
            query.prover = state.current_player;
            query.start_ply = state.game_ply;
            query.horizon_turns = 4;
            query.node_budget = budget;
            query.bounds = bounds;
            query.estimates = bounds;
            query.terms.secure_plan = false;
            const internal::ProofOutcome outcome = solver.solve(root, query);
            EXPECT_LE(outcome.nodes, budget) << "bounds " << bounds;
            EXPECT_NE(outcome.status, internal::ProofStatus::Disproven) << "bounds " << bounds;
        }
    }
}

// A forced pass is legal only in the worlds where every concealed reserve is unaffordable,
// so it reveals what the view forgets. The other seat's choices cover it whenever some
// world allows it, beside every concealed purchase; a prover that cannot see its own
// reserves has no choice legal in every world.
TEST(SureWinProof, CoversAPassOnlySomeHiddenIdentitiesAllow) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    State world;
    world.player_count = cppsml::kPlayerCount;
    world.game_ply = 40;
    world.players[0].tokens = {4, 4, 2, 0, 0, 0};
    world.players[1].tokens = {0, 0, 2, 4, 4, 0};
    world.bank_tokens = {0, 0, 0, 0, 0, 5};
    const std::array<std::uint16_t, kMarketSlotCount> market{0, 1, 2, 3, 41, 42, 43, 44, 70, 71, 72, 73};
    for (std::size_t slot = 0; slot < market.size(); ++slot) world.market_card_ids[slot] = market[slot];
    const std::array<std::uint16_t, 3> reserved{4, 6, 8};
    for (std::size_t slot = 0; slot < reserved.size(); ++slot) {
        world.players[0].reserves[slot] = Reserve{1, reserved[slot], true};
    }
    world.noble_ids = {0, 1, 2};
    for (std::uint16_t card = 0; card < kCardCount; ++card) {
        if (std::find(market.begin(), market.end(), card) == market.end()
            && std::find(reserved.begin(), reserved.end(), card) == reserved.end()) {
            world.unknown_card_ids.insert(card);
        }
    }
    ASSERT_TRUE(validate_state(world, max_game_plies, catalog));
    State affordable = world;
    affordable.players[0].reserves[0]->card_id = 5;
    affordable.unknown_card_ids.erase(5);
    affordable.unknown_card_ids.insert(4);
    const std::vector<TurnChoice> pass_only = decision_choices(main_of(world), max_game_plies, catalog);
    ASSERT_EQ(pass_only.size(), 1U);
    ASSERT_EQ(pass_only.front().primary.family, PrimaryFamily::PassForced);
    const std::vector<TurnChoice> buy = decision_choices(main_of(affordable), max_game_plies, catalog);
    ASSERT_TRUE(std::none_of(buy.begin(), buy.end(), [](const TurnChoice& choice) {
        return choice.primary.family == PrimaryFamily::PassForced;
    }));

    internal::ProofGame other(1, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
    const internal::ProofNode node = internal::decision_node(observe(main_of(world), 1).decision());
    ASSERT_EQ(node.decision, observe(main_of(affordable), 1).decision());
    std::vector<TurnChoice> covered;
    other.choices(node, covered);
    for (const std::vector<TurnChoice>* legal : {&pass_only, &buy}) {
        for (const TurnChoice& choice : *legal) {
            EXPECT_NE(std::find(covered.begin(), covered.end(), choice), covered.end())
                << choice_key(choice);
        }
    }

    internal::ProofGame blind_prover(0, internal::ProverKnowledge::Public, max_game_plies, catalog);
    blind_prover.choices(node, covered);
    EXPECT_TRUE(covered.empty());
}

// For every decision of generated games whose actor conceals a card, the other seat's
// covered choices include every legal choice of every compatible world.
TEST(SureWinProof, OtherSeatChoicesCoverEveryCompatibleWorld) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    std::size_t checked = 0;
    for (const Sample& sample : endgame_samples(catalog, max_game_plies, 8, 0)) {
        const std::uint8_t actor = sample.world.state.current_player;
        const std::uint8_t other = next_seat(sample.world.state, actor);
        const Decision view = observe(sample.world, other).decision();
        if (knows_own_reserves(view.state, actor) || view.phase != DecisionPhase::Main) continue;
        internal::ProofGame game(other, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
        std::vector<TurnChoice> covered;
        game.choices(internal::decision_node(view), covered);
        for (const TurnChoice& choice : decision_choices(sample.world, max_game_plies, catalog)) {
            EXPECT_NE(std::find(covered.begin(), covered.end(), choice), covered.end())
                << choice_key(choice);
        }
        ++checked;
    }
    EXPECT_GT(checked, 20U);
}

// DFPN with its bounds and estimates, plain DFPN and the exhaustive reference agree on
// every decided query; every proof's certificate wins in every compatible world, and
// playing it through actual turns against arbitrary replies wins within the horizon.
TEST(SureWinProof, AgreesWithTheReferenceAndCertifiesEveryWin) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    internal::ProofSolver solver(max_game_plies, catalog);
    std::size_t proofs = 0;
    std::size_t references = 0;
    for (const Sample& sample : endgame_samples(catalog, max_game_plies, 6, 10)) {
        const std::uint8_t prover = sample.view.state.current_player;
        const internal::ProofNode root = internal::decision_node(sample.view);
        for (const std::uint32_t horizon : {1U, 2U, 3U}) {
            internal::ProofQuery query;
            query.prover = prover;
            query.start_ply = sample.view.state.game_ply;
            query.horizon_turns = horizon;
            query.node_budget = 100'000;
            query.bounds = false;
            query.estimates = false;
            const internal::ProofStatus plain = solver.solve(root, query).status;
            query.bounds = true;
            query.estimates = true;
            const internal::ProofOutcome full = solver.solve(root, query);
            ASSERT_NE(full.status, internal::ProofStatus::Unknown);
            if (plain != internal::ProofStatus::Unknown) EXPECT_EQ(plain, full.status);
            internal::ProofGame game(prover, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
            if (const std::optional<bool> exact = internal::exhaustive_win(
                    game, root, query.start_ply, horizon, 200'000)) {
                EXPECT_EQ(*exact, full.status == internal::ProofStatus::Proven);
                ++references;
            }
            if (full.status != internal::ProofStatus::Proven) continue;
            ++proofs;
            const internal::ProofCertificate certificate = solver.certificate();
            EXPECT_LE(certificate.horizon_turns, horizon);
            const internal::CertificateCheck check = internal::check_certificate(
                certificate, sample.view, max_game_plies, catalog, 5'000'000);
            EXPECT_NE(check.verdict, internal::CertificateVerdict::Invalid) << check.failure;

            // The actual world, the certificate's choice at each of the prover's decisions,
            // seeded arbitrary choices and draws everywhere else.
            internal::ProofGame projector(
                prover, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
            Decision decision = sample.world;
            std::optional<TerminalFacts> terminal;
            for (std::uint64_t step = 0; !terminal; ++step) {
                const std::vector<TurnChoice> choices =
                    decision_choices(decision, max_game_plies, catalog);
                const std::uint64_t seed = derive64(horizon, "continuation", {{proofs, step}});
                TurnChoice choice = choices[seed % choices.size()];
                if (decision.state.current_player == prover) {
                    internal::ProofNode view = internal::decision_node(decision);
                    projector.project(view.decision.state);
                    const auto certified = certificate.choice(view, projector);
                    ASSERT_TRUE(certified) << "a covered decision has a choice";
                    choice = *certified;
                }
                TurnStep next;
                if (decision.phase == DecisionPhase::Cleanup) {
                    next = apply_cleanup(decision, choice, max_game_plies, catalog);
                } else {
                    MainOutcome outcome = apply_main(decision, choice, max_game_plies, catalog);
                    if (outcome.terminal) {
                        terminal = outcome.terminal;
                        decision.state = std::move(outcome.state);
                        break;
                    }
                    std::optional<std::uint16_t> card;
                    if (outcome.draw) card = outcome.outcome_card_ids[seed % outcome.outcome_card_ids.size()];
                    next = resolve_main(std::move(outcome), card, max_game_plies, catalog);
                }
                terminal = next.terminal;
                decision = std::move(next.decision);
            }
            EXPECT_EQ(sole_winner(terminal->winners), prover);
            EXPECT_LE(decision.state.game_ply - sample.view.state.game_ply, horizon);
        }
    }
    EXPECT_GT(proofs, 10U);
    EXPECT_GT(references, 50U);
}

// Every verdict of the bounds, at generated endgame decisions and at the node after each of
// their choices -- pending draws and cleanups included -- for each seat's own view and for
// public knowledge, agrees with the bounds-free exhaustive reference wherever it fits its
// node limit: a refuted node has no forced win, and a node the bounds call won by an
// unrestricted prover is one. Refutations the envelope alone misses -- found by the
// opponent purchase race or another seat's secured lead -- occur at decisions and at
// pending draws alike, and some only the secured lead finds; secured plans prove wins.
TEST(SureWinProof, BoundVerdictsAgreeWithTheReference) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::uint32_t horizon = 3;
    std::size_t refutations = 0;
    std::size_t wins = 0;
    std::size_t secured = 0;
    std::size_t draws_pending = 0;
    std::size_t raced = 0;
    std::size_t raced_pending = 0;
    std::size_t denied = 0;
    std::size_t blocked = 0;
    const internal::BoundTerms alone{.race = false, .secure_plan = false, .blocking = false};
    const internal::BoundTerms unplanned{.secure_plan = false};
    const internal::BoundTerms unblocked{.blocking = false};
    std::vector<TurnChoice> choices;
    for (const Sample& sample : endgame_samples(catalog, max_game_plies, 24, 9)) {
        for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
            for (const auto knowledge : {internal::ProverKnowledge::OwnView, internal::ProverKnowledge::Public}) {
                internal::ProofGame game(seat, knowledge, max_game_plies, catalog);
                internal::ProofBounds bounds(seat, max_game_plies, catalog, {});
                internal::ProofBounds envelope(seat, max_game_plies, catalog, alone);
                internal::ProofBounds without_plans(seat, max_game_plies, catalog, unplanned);
                internal::ProofBounds without_blocking(seat, max_game_plies, catalog, unblocked);
                internal::ProofNode root = internal::decision_node(observe(sample.world, seat).decision());
                game.project(root.decision.state);
                const std::uint32_t start = root.decision.state.game_ply;
                std::vector<internal::ProofNode> nodes{root};
                game.choices(root, choices);
                for (const TurnChoice& choice : choices) {
                    game.after_choice(root, choice, nodes.emplace_back());
                    if (nodes.back().kind == internal::ProofNodeKind::Terminal) nodes.pop_back();
                }
                for (const internal::ProofNode& node : nodes) {
                    const std::uint32_t used = node.decision.state.game_ply - start;
                    if (used >= horizon) continue;
                    const internal::ProofVerdict verdict = bounds.classify(node, horizon - used, nullptr);
                    if (verdict == internal::ProofVerdict::Open) continue;
                    if (verdict == internal::ProofVerdict::ProverWins
                        && knowledge == internal::ProverKnowledge::Public) {
                        continue;
                    }
                    const std::optional<bool> exact =
                        internal::exhaustive_win(game, node, start, horizon, 20'000);
                    if (!exact) continue;
                    if (verdict == internal::ProofVerdict::ProverCannotWin) {
                        ASSERT_FALSE(*exact) << "refuted at ply " << node.decision.state.game_ply
                                             << " for seat " << int{seat};
                        ++refutations;
                        draws_pending += node.kind == internal::ProofNodeKind::Chance;
                        if (envelope.classify(node, horizon - used, nullptr) == internal::ProofVerdict::Open) {
                            ++raced;
                            raced_pending += node.kind != internal::ProofNodeKind::Main;
                        }
                        denied += without_plans.classify(node, horizon - used, nullptr)
                            == internal::ProofVerdict::Open;
                        blocked += without_blocking.classify(node, horizon - used, nullptr)
                            == internal::ProofVerdict::Open;
                    } else {
                        ASSERT_TRUE(*exact) << "won at ply " << node.decision.state.game_ply;
                        ++wins;
                        secured += verdict == internal::ProofVerdict::ProverSecures;
                    }
                }
            }
        }
    }
    EXPECT_GT(refutations, 8'000U);
    EXPECT_GT(draws_pending, 2'000U);
    EXPECT_GT(wins, 15U);
    EXPECT_GT(secured, 1'000U);
    EXPECT_GT(raced, 40U);
    EXPECT_GT(raced_pending, 8U);
    EXPECT_GT(denied, 2U);
    EXPECT_GT(blocked, 20U);
}

// One choice per last-round class -- a purchase whatever its payment, any one of the takes,
// blind reservations and pass, a cleanup whatever its return -- decides what every choice
// decides: with and without the classes the solver agrees with itself and with the
// exhaustive reference, and every proof's certificate holds in every world, though the
// prover's decisions it covers only played one choice of each class.
TEST(SureWinProof, LastRoundClassesDecideWhatEveryChoiceDecides) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    internal::ProofSolver solver(max_game_plies, catalog);
    std::size_t compared = 0;
    std::size_t referenced = 0;
    for (const Sample& sample : endgame_samples(catalog, max_game_plies, 4, 11)) {
        for (const std::uint8_t seat : {std::uint8_t{0}, std::uint8_t{1}}) {
            const Decision view = observe(sample.world, seat).decision();
            const internal::ProofNode root = internal::decision_node(view);
            for (const std::uint32_t horizon : {1U, 2U, 3U, 4U}) {
                internal::ProofQuery query;
                query.prover = seat;
                query.start_ply = view.state.game_ply;
                query.horizon_turns = horizon;
                query.node_budget = 200'000;
                const internal::ProofOutcome merged = solver.solve(root, query);
                if (merged.status == internal::ProofStatus::Proven) {
                    const internal::CertificateCheck check = internal::check_certificate(
                        solver.certificate(), view, max_game_plies, catalog, 500'000);
                    EXPECT_NE(check.verdict, internal::CertificateVerdict::Invalid) << check.failure;
                }
                query.classes = false;
                const internal::ProofStatus every = solver.solve(root, query).status;
                if (merged.status == internal::ProofStatus::Unknown
                    || every == internal::ProofStatus::Unknown) {
                    continue;
                }
                EXPECT_EQ(merged.status, every);
                ++compared;
                if (horizon > 2) continue;
                internal::ProofGame game(
                    seat, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
                if (const std::optional<bool> exact =
                        internal::exhaustive_win(game, root, view.state.game_ply, horizon, 100'000)) {
                    EXPECT_EQ(*exact, merged.status == internal::ProofStatus::Proven);
                    ++referenced;
                }
            }
        }
    }
    EXPECT_GT(compared, 80U);
    EXPECT_GT(referenced, 40U);
}

// Horizon deepening keeps the solver's answers monotone in the horizon: a win proven within
// some horizon is proven within every longer one, a refutation within some horizon holds for
// every shorter one, and horizons sharing an ending window share their answer. Decided answers
// agree with the single-horizon solver, and every deepened proof's certificate holds within
// the horizon it was proven at.
TEST(SureWinProof, DeepeningIsMonotoneInTheHorizon) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::uint32_t longest = 5;
    internal::ProofSolver solver(max_game_plies, catalog);
    internal::ProofBounds windows(0, max_game_plies, catalog, {});
    std::size_t proofs = 0;
    std::size_t shorter = 0;
    for (const Sample& sample : endgame_samples(catalog, max_game_plies, 5, 10)) {
        const internal::ProofNode root = internal::decision_node(sample.view);
        std::array<internal::ProofStatus, longest + 1> statuses{};
        for (std::uint32_t horizon = 1; horizon <= longest; ++horizon) {
            internal::ProofQuery query;
            query.prover = sample.view.state.current_player;
            query.start_ply = sample.view.state.game_ply;
            query.horizon_turns = horizon;
            query.node_budget = 200'000;
            const internal::ProofOutcome deepened = solver.solve(root, query);
            statuses[horizon] = deepened.status;
            if (deepened.status == internal::ProofStatus::Proven) {
                ++proofs;
                const internal::ProofCertificate certificate = solver.certificate();
                shorter += certificate.horizon_turns < horizon;
                EXPECT_NE(internal::check_certificate(certificate, sample.view, max_game_plies, catalog,
                                                      500'000)
                              .verdict,
                          internal::CertificateVerdict::Invalid);
            }
            query.deepening = false;
            const internal::ProofStatus single = solver.solve(root, query).status;
            if (single != internal::ProofStatus::Unknown && deepened.status != internal::ProofStatus::Unknown) {
                EXPECT_EQ(single, deepened.status) << "horizon " << horizon;
            }
        }
        for (std::uint32_t low = 1; low <= longest; ++low) {
            for (std::uint32_t high = low + 1; high <= longest; ++high) {
                if (statuses[low] == internal::ProofStatus::Proven) {
                    EXPECT_NE(statuses[high], internal::ProofStatus::Disproven) << low << " " << high;
                }
                if (statuses[high] == internal::ProofStatus::Disproven) {
                    EXPECT_NE(statuses[low], internal::ProofStatus::Proven) << low << " " << high;
                }
                const State& state = sample.view.state;
                if (windows.ending_window(state, low) == windows.ending_window(state, high)
                    && statuses[low] != internal::ProofStatus::Unknown
                    && statuses[high] != internal::ProofStatus::Unknown) {
                    EXPECT_EQ(statuses[low], statuses[high]) << low << " " << high;
                }
            }
        }
    }
    EXPECT_GT(proofs, 30U);
    EXPECT_GT(shorter, 15U);
}

// A forced win through the prover's own blind draw of a tier's last unknown card: the
// closer reserves it blind, buys it on its next turn and ends the game ahead. With the
// deck down to cards it can use in time, the draws bound must count the draw, and the
// solver proves what the bounds-free reference finds, where no other first choice wins.
TEST(SureWinProof, CountsADrawThatOnlyUsableCardsRemainFor) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    constexpr std::uint32_t horizon = 3;
    const State setup = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    std::vector<std::uint16_t> tier3;
    for (const std::uint16_t id : setup.unknown_card_ids) {
        if (catalog.card(id).tier == 3) tier3.push_back(id);
    }
    bool found = false;
    for (const std::uint16_t last : tier3) {
        State state = setup;
        state.game_ply = 1;
        const std::uint8_t closer = next_seat(state, state.starting_player);
        state.current_player = closer;
        const auto buy = [&](const std::uint8_t seat, const std::uint16_t id) {
            state.unknown_card_ids.erase(id);
            ++state.players[seat].bonuses[static_cast<std::size_t>(catalog.card(id).bonus)];
            ++state.players[seat].purchased_cards;
        };
        for (const std::uint16_t id : tier3) {
            if (id != last) buy(state.starting_player, id);
        }
        // The closer's bonuses pay for `last` outright.
        const Card& card = catalog.card(last);
        bool enough = true;
        for (std::size_t color = 0; color < kGemColorCount && enough; ++color) {
            for (std::uint8_t count = 0; count < card.cost[color]; ++count) {
                const auto source = std::find_if(
                    state.unknown_card_ids.begin(), state.unknown_card_ids.end(), [&](const std::uint16_t id) {
                        return catalog.card(id).tier < 3
                            && static_cast<std::size_t>(catalog.card(id).bonus) == color;
                    });
                if (source == state.unknown_card_ids.end()) {
                    enough = false;
                    break;
                }
                buy(closer, *source);
            }
        }
        if (!enough) continue;
        state.players[closer].prestige = static_cast<std::uint16_t>(kTargetPrestige - card.prestige);
        if (!validate_state(state, max_game_plies, catalog)) continue;
        const internal::ProofNode root = internal::decision_node(observe(main_of(state), closer).decision());
        internal::ProofGame game(closer, internal::ProverKnowledge::OwnView, max_game_plies, catalog);
        if (internal::exhaustive_win(game, root, state.game_ply, horizon, 2'000'000) != true) continue;
        std::vector<TurnChoice> first;
        game.choices(root, first);
        internal::ProofNode after;
        const bool only_blind = std::ranges::all_of(first, [&](const TurnChoice& choice) {
            if (choice.primary.family == PrimaryFamily::ReserveBlind) return true;
            game.after_choice(root, choice, after);
            return internal::exhaustive_win(game, after, state.game_ply, horizon, 2'000'000) == false;
        });
        if (!only_blind) continue;
        found = true;
        const SureWinResult result = prove(main_of(state), closer, horizon, max_game_plies, catalog);
        ASSERT_EQ(result.status, SureWinStatus::WinProven) << "last tier-3 card " << last;
        EXPECT_EQ(result.choice->primary.family, PrimaryFamily::ReserveBlind);
        EXPECT_EQ(certify(main_of(state), closer, horizon, max_game_plies, catalog).verdict,
                  internal::CertificateVerdict::Valid);
        break;
    }
    EXPECT_TRUE(found) << "no setup needs the blind draw";
}

// The purchase-turn bound against native turns (docs/specs/sure-win-proof.md, "Purchase
// releases").
// At every MAIN of generated games each card's bound is one exactly when the actor can
// afford it; no legal choice lowers it by more than one, and the rest of that turn -- the
// draw and every cleanup -- lowers it no further. Other seats never move the actor's
// resources, so by induction no play buys a card before its bound.
TEST(SureWinProof, PurchaseBoundFallsAtMostOnePerOwnTurn) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const auto bounds = [&](const PlayerState& player, std::array<std::uint32_t, kCardCount>& out) {
        const internal::PurchaseResources resources(player, {}, kGemSupply);
        for (std::uint16_t id = 0; id < kCardCount; ++id) {
            out[id] = internal::purchase_turns(resources, catalog.card(id));
        }
    };
    std::array<std::uint32_t, kCardCount> before{};
    std::vector<std::array<std::uint8_t, kTokenColorCount>> payments;
    std::array<std::uint32_t, kCardCount> mid{};
    std::array<std::uint32_t, kCardCount> after{};
    std::size_t turns = 0;
    for (const Sample& sample : endgame_samples(catalog, max_game_plies, 10, 0)) {
        const Decision& decision = sample.world;
        if (decision.phase != DecisionPhase::Main) continue;
        const std::uint8_t actor = decision.state.current_player;
        const PlayerState& player = decision.state.players[actor];
        bounds(player, before);
        for (std::uint16_t id = 0; id < kCardCount; ++id) {
            detail::payment_variants(player, catalog.card(id), payments);
            ASSERT_EQ(before[id] == 1, !payments.empty())
                << "card " << id << " at ply " << decision.state.game_ply;
        }
        for (const TurnChoice& choice : decision_choices(decision, max_game_plies, catalog)) {
            MainOutcome outcome = apply_main(decision, choice, max_game_plies, catalog);
            if (outcome.terminal) continue;
            bounds(outcome.state.players[actor], mid);
            for (std::uint16_t id = 0; id < kCardCount; ++id) {
                ASSERT_GE(mid[id] + 1, before[id]) << "card " << id << " after " << choice_key(choice);
            }
            std::optional<std::uint16_t> card;
            if (outcome.draw) card = outcome.outcome_card_ids.front();
            const TurnStep step = resolve_main(std::move(outcome), card, max_game_plies, catalog);
            if (step.terminal) continue;
            std::vector<State> ends;
            if (step.decision.phase == DecisionPhase::Cleanup) {
                for (const TurnChoice& cleanup : decision_choices(step.decision, max_game_plies, catalog)) {
                    const TurnStep end = apply_cleanup(step.decision, cleanup, max_game_plies, catalog);
                    if (!end.terminal) ends.push_back(end.decision.state);
                }
            } else {
                ends.push_back(step.decision.state);
            }
            for (const State& end : ends) {
                bounds(end.players[actor], after);
                for (std::uint16_t id = 0; id < kCardCount; ++id) {
                    ASSERT_GE(after[id], mid[id]) << "card " << id << " after " << choice_key(choice);
                }
            }
            ++turns;
        }
    }
    EXPECT_GT(turns, 5'000U);
}

// The bound for two-, three- and four-player supplies never exceeds the exact fewest turns
// of the relaxed purchase game, and equals it for a one-color cost, where pairs, single
// tokens, gold and bonuses are the only progress.
TEST(SureWinProof, PurchaseBoundIsAdmissibleInTheRelaxedGame) {
    for (const int supply : {4, 5, 7}) {
        std::size_t states = 0;
        for (int c0 = 1; c0 <= 7; ++c0) {
            for (int c1 = 0; c1 <= c0; ++c1) {
                const RelaxedPurchaseGame game(c0, c1, supply);
                Card card;
                card.cost = {static_cast<std::uint8_t>(c0), static_cast<std::uint8_t>(c1), 0, 0, 0};
                game.for_each([&](const int b0, const int b1, const int t0, const int t1, const int g) {
                    PlayerState player;
                    player.bonuses = {static_cast<std::uint8_t>(b0), static_cast<std::uint8_t>(b1), 0, 0, 0};
                    player.tokens = {static_cast<std::uint8_t>(t0), static_cast<std::uint8_t>(t1), 0, 0, 0,
                                     static_cast<std::uint8_t>(g)};
                    const int bound = static_cast<int>(internal::purchase_turns(
                                          internal::PurchaseResources(
                                              player, {}, static_cast<std::uint8_t>(supply)),
                                          card))
                        - 1;
                    const int exact = game.turns(b0, b1, t0, t1, g);
                    if (c1 == 0 ? bound != exact : bound > exact) {
                        ADD_FAILURE() << "supply " << supply << " cost (" << c0 << "," << c1
                                      << ") bonuses (" << b0 << "," << b1 << ") tokens (" << t0
                                      << "," << t1 << ") gold " << g << ": bound " << bound
                                      << ", exact " << exact;
                    }
                    ++states;
                });
            }
        }
        EXPECT_GT(states, 10'000U) << "supply " << supply;
    }
}
