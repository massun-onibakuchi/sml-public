#include "cppsml/search/belief_tracker.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/public_state.hpp"
#include "search/belief_internal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

namespace {

using namespace cppsml;

constexpr std::uint32_t kPlies = 160;

const Catalog& catalog() {
    static const Catalog value = Catalog::load(CPPSML_CATALOG);
    return value;
}

void play_preferring(Decision& decision, const detail::EpisodeSeeds& seeds, const PrimaryFamily family) {
    const std::vector<TurnChoice> choices = decision_choices(decision, kPlies, catalog());
    const auto preferred = std::find_if(choices.begin(), choices.end(), [&](const TurnChoice& choice) {
        return choice.is_main() && choice.family() == family;
    });
    ASSERT_FALSE(detail::play_choice(
        decision, preferred == choices.end() ? choices.front() : *preferred, seeds, kPlies, catalog()));
}

// Seat 0 blind-reserves, seat 1 takes; seat 0 to move with one concealed card.
Decision concealing_decision() {
    const detail::EpisodeSeeds seeds(20261201);
    Decision decision{initial_state(catalog(), kPlayerCount, kPlies, 7), DecisionPhase::Main};
    play_preferring(decision, seeds, PrimaryFamily::ReserveBlind);
    while (decision.state.current_player != 1) play_preferring(decision, seeds, PrimaryFamily::Take);
    while (decision.state.current_player != 0) play_preferring(decision, seeds, PrimaryFamily::Take);
    EXPECT_TRUE(decision.state.players[0].reserves[0] && decision.state.players[0].reserves[0]->concealed);
    return decision;
}

// Seat 0's concealed card swapped for another unplaceable card.
Decision with_other_identity(Decision decision) {
    auto& reserve = *decision.state.players[0].reserves[0];
    const CardSet pool = decision.state.unknown_card_ids & catalog().card_ids_for_tier(reserve.tier);
    const std::uint16_t other = pool.front();
    decision.state.unknown_card_ids.erase(other);
    decision.state.unknown_card_ids.insert(*reserve.card_id);
    reserve.card_id = other;
    return decision;
}

TEST(BeliefTrackerTest, HypothesesReadOnlyThePublicProjection) {
    const Decision truth = concealing_decision();
    const Decision other = with_other_identity(truth);
    ASSERT_NE(truth.state.players[0].reserves[0]->card_id, other.state.players[0].reserves[0]->card_id);
    BeliefTracker first(catalog(), kPlies, 1.0);
    BeliefTracker second(catalog(), kPlies, 1.0);
    const auto take = decision_choices(truth, kPlies, catalog()).back();
    const auto a = first.observe(truth, take);
    Decision public_only = other;
    internal::conceal_all(public_only.state);
    const auto b = second.observe(public_only, take);
    ASSERT_GT(a.size(), 1U);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].view, b[i].view);
        EXPECT_EQ(a[i].choices, b[i].choices);
        EXPECT_EQ(a[i].choices, decision_choices(a[i].view.decision(), kPlies, catalog()));
        EXPECT_EQ(a[i].need, EvaluationNeed::Policy);
    }
}

TEST(BeliefTrackerTest, ChoicesShiftThePosteriorTowardTheCardsThatExplainThem) {
    const Decision decision = concealing_decision();
    BeliefTracker tracker(catalog(), kPlies, 1.0);
    const std::vector<TurnChoice> choices = decision_choices(decision, kPlies, catalog());
    const auto selected = std::find_if(choices.begin(), choices.end(), [](const TurnChoice& choice) {
        return choice.family() == PrimaryFamily::Take;
    });
    ASSERT_NE(selected, choices.end());
    const auto inputs = tracker.observe(decision, *selected);
    ASSERT_GT(inputs.size(), 4U);
    std::vector<SearchEvaluation> evaluations(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& hypothesis = inputs[i].choices;
        evaluations[i].policy_logits.assign(hypothesis.size(), 0.0F);
        const auto chosen = std::find(hypothesis.begin(), hypothesis.end(), *selected);
        ASSERT_NE(chosen, hypothesis.end());
        evaluations[i].policy_logits[static_cast<std::size_t>(chosen - hypothesis.begin())] = i < 3 ? 4.0F : -4.0F;
    }
    std::vector<std::uint16_t> cards;
    for (const auto& input : inputs) cards.push_back(*input.view.state().players[0].reserves[0]->card_id);
    tracker.update(evaluations);

    Decision next = decision;
    ASSERT_FALSE(detail::play_choice(next, *selected, detail::EpisodeSeeds(5), kPlies, catalog()));
    const auto beliefs = tracker.belief(next, 1, 0.0);
    ASSERT_EQ(beliefs.size(), 1U);
    EXPECT_EQ(beliefs[0].seat, 0);
    const auto& weight = beliefs[0].weight;
    EXPECT_NEAR(std::accumulate(weight.begin(), weight.end(), 0.0), 1.0, 1e-5);
    const float likely = std::min({weight[cards[0]], weight[cards[1]], weight[cards[2]]});
    for (std::size_t i = 3; i < cards.size(); ++i) EXPECT_LT(weight[cards[i]], likely);
    // A floor of one is the uniform law over the reserve's candidates.
    const auto uniform = tracker.belief(next, 1, 1.0);
    for (const std::uint16_t card : cards) EXPECT_NEAR(uniform[0].weight[card], 1.0 / cards.size(), 1e-6);
}

TEST(BeliefTest, RootWorldsDrawConcealedReservesInProportionToTheBelief) {
    Decision decision = concealing_decision();
    decision.state.current_player = 1;  // seat 1's view: seat 0's reserve is concealed
    internal::conceal_all(decision.state);
    const auto& reserve = *decision.state.players[0].reserves[0];
    const CardSet pool = decision.state.unknown_card_ids & catalog().card_ids_for_tier(reserve.tier);
    ConcealedBelief belief{0, 0, {}};
    const std::uint16_t believed = pool[pool.size() / 2];
    belief.weight[believed] = 1.0F;
    const std::vector<ConcealedBelief> none{ConcealedBelief{0, 0, {}}};
    for (std::uint64_t address = 0; address < 64; ++address) {
        std::uint64_t ordinal = 0;
        internal::Allocation world;
        internal::draw_root_world(decision, {}, std::span(&belief, 1), {11, address, &ordinal}, catalog(), world);
        ASSERT_EQ(world.size(), 1U);
        EXPECT_EQ(world[0].card, believed);
        // Weights that are all zero draw exactly as the uniform prior does.
        std::uint64_t first = 0;
        std::uint64_t second = 0;
        internal::Allocation zero;
        internal::Allocation uniform;
        internal::draw_root_world(decision, {}, none, {11, address, &first}, catalog(), zero);
        internal::draw_root_world(decision, {}, {}, {11, address, &second}, catalog(), uniform);
        EXPECT_EQ(zero[0].card, uniform[0].card);
    }
}

TEST(BeliefTrackerTest, FactoredMultiCardUpdatesReadOnlyPublicProjectionAndTrackBothSlots) {
    const detail::EpisodeSeeds seeds(20261206);
    Decision decision{initial_state(catalog(), kPlayerCount, kPlies, 13), DecisionPhase::Main};
    play_preferring(decision, seeds, PrimaryFamily::ReserveBlind);
    while (decision.state.current_player != 1) play_preferring(decision, seeds, PrimaryFamily::Take);
    while (decision.state.current_player != 0) play_preferring(decision, seeds, PrimaryFamily::Take);
    play_preferring(decision, seeds, PrimaryFamily::ReserveBlind);
    while (decision.state.current_player != 1) play_preferring(decision, seeds, PrimaryFamily::Take);
    while (decision.state.current_player != 0) play_preferring(decision, seeds, PrimaryFamily::Take);
    ASSERT_TRUE(decision.state.players[0].reserves[0] && decision.state.players[0].reserves[0]->concealed);
    ASSERT_TRUE(decision.state.players[0].reserves[1] && decision.state.players[0].reserves[1]->concealed);

    const std::vector<TurnChoice> choices = decision_choices(decision, kPlies, catalog());
    const auto selected = std::find_if(choices.begin(), choices.end(), [](const TurnChoice& choice) {
        return choice.is_main() && choice.family() == PrimaryFamily::Take;
    });
    ASSERT_NE(selected, choices.end());

    // Default max_concealed=1 skips 2+ concealed reserves.
    BeliefTracker single(catalog(), kPlies, 1.0, 1);
    EXPECT_TRUE(single.observe(decision, *selected).empty());

    // max_concealed=3 tracks both slots using only public projections.
    BeliefTracker first(catalog(), kPlies, 1.0, 3);
    BeliefTracker second(catalog(), kPlies, 1.0, 3);
    Decision public_only = decision;
    internal::conceal_all(public_only.state);
    const auto a = first.observe(decision, *selected);
    const auto b = second.observe(public_only, *selected);
    ASSERT_GT(a.size(), 20U);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].view, b[i].view);
        EXPECT_EQ(a[i].choices, b[i].choices);
    }
    std::vector<SearchEvaluation> evaluations(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto& hyp = a[i].choices;
        evaluations[i].policy_logits.assign(hyp.size(), 0.0F);
        const auto chosen = std::find(hyp.begin(), hyp.end(), *selected);
        ASSERT_NE(chosen, hyp.end());
        evaluations[i].policy_logits[static_cast<std::size_t>(chosen - hyp.begin())] =
            (i == 0 || i == a.size() - 1) ? 4.0F : -4.0F;
    }
    first.update(evaluations);
    Decision next = decision;
    ASSERT_FALSE(detail::play_choice(next, *selected, detail::EpisodeSeeds(9), kPlies, catalog()));
    const auto beliefs = first.belief(next, 1, 0.0);
    ASSERT_EQ(beliefs.size(), 2U);
    for (const auto& entry : beliefs) {
        EXPECT_NEAR(std::accumulate(entry.weight.begin(), entry.weight.end(), 0.0), 1.0, 1e-5);
        EXPECT_GT(*std::max_element(entry.weight.begin(), entry.weight.end()), 0.2F);
    }
}

TEST(BeliefTrackerTest, MultiCardUsesDiverseRepsAndUpdatesRemainingSlotOnBuyReserved) {
    const detail::EpisodeSeeds seeds(20261207);
    Decision decision{initial_state(catalog(), kPlayerCount, kPlies, 17), DecisionPhase::Main};
    play_preferring(decision, seeds, PrimaryFamily::ReserveBlind);
    while (decision.state.current_player != 1) play_preferring(decision, seeds, PrimaryFamily::Take);
    while (decision.state.current_player != 0) play_preferring(decision, seeds, PrimaryFamily::Take);
    play_preferring(decision, seeds, PrimaryFamily::ReserveBlind);
    while (decision.state.current_player != 1) play_preferring(decision, seeds, PrimaryFamily::Take);
    while (decision.state.current_player != 0) play_preferring(decision, seeds, PrimaryFamily::Take);
    ASSERT_TRUE(decision.state.players[0].reserves[0] && decision.state.players[0].reserves[0]->concealed);
    ASSERT_TRUE(decision.state.players[0].reserves[1] && decision.state.players[0].reserves[1]->concealed);

    // 1. Flat posterior on 2 concealed slots emits 2 partner reps with distinct bonus colors per card.
    const auto take_choices = decision_choices(decision, kPlies, catalog());
    const auto take = std::find_if(take_choices.begin(), take_choices.end(), [](const TurnChoice& c) {
        return c.is_main() && c.family() == PrimaryFamily::Take;
    });
    ASSERT_NE(take, take_choices.end());
    BeliefTracker diverse(catalog(), kPlies, 1.0, 3);
    const auto views = diverse.observe(decision, *take);
    ASSERT_GE(views.size(), 4U);
    // First two views share slot 0's card and pair with two partner cards of distinct bonus colors in slot 1.
    const std::uint16_t s0_card0 = *views[0].view.state().players[0].reserves[0]->card_id;
    const std::uint16_t s0_card1 = *views[1].view.state().players[0].reserves[0]->card_id;
    const std::uint16_t s1_rep0 = *views[0].view.state().players[0].reserves[1]->card_id;
    const std::uint16_t s1_rep1 = *views[1].view.state().players[0].reserves[1]->card_id;
    EXPECT_EQ(s0_card0, s0_card1);
    EXPECT_NE(s1_rep0, s1_rep1);
    EXPECT_NE(catalog().card(s1_rep0).bonus, catalog().card(s1_rep1).bonus);

    // 2. Buying slot 0 while slot 1 stays concealed fixes slot 0's publicly revealed card and updates slot 1.
    const auto card0_cost = catalog().card(*decision.state.players[0].reserves[0]->card_id).cost;
    for (std::size_t c = 0; c < kGemColorCount; ++c) {
        const std::uint8_t need = card0_cost[c] > decision.state.players[0].tokens[c]
            ? static_cast<std::uint8_t>(card0_cost[c] - decision.state.players[0].tokens[c]) : 0U;
        const std::uint8_t take_c = std::min(need, decision.state.bank_tokens[c]);
        decision.state.players[0].tokens[c] += take_c;
        decision.state.bank_tokens[c] -= take_c;
    }
    decision.state.players[0].tokens[kGemColorCount] += decision.state.bank_tokens[kGemColorCount];
    decision.state.bank_tokens[kGemColorCount] = 0;
    const auto buy_choices = decision_choices(decision, kPlies, catalog());
    const auto buy0 = std::find_if(buy_choices.begin(), buy_choices.end(), [](const TurnChoice& c) {
        return c.is_main() && c.family() == PrimaryFamily::BuyReserved && c.reserve_slot() == 0U;
    });
    ASSERT_NE(buy0, buy_choices.end());
    BeliefTracker buyer(catalog(), kPlies, 1.0, 3);
    Decision public_only = decision;
    internal::conceal_all(public_only.state);
    const auto rem_views = buyer.observe(public_only, *buy0);
    ASSERT_GT(rem_views.size(), 5U);
    for (const auto& input : rem_views) {
        EXPECT_EQ(*input.view.state().players[0].reserves[0]->card_id, *buy0->target_card_id());
    }
    std::vector<SearchEvaluation> evals(rem_views.size());
    for (std::size_t i = 0; i < rem_views.size(); ++i) {
        const auto& hyp = rem_views[i].choices;
        evals[i].policy_logits.assign(hyp.size(), 0.0F);
        const auto chosen = std::find(hyp.begin(), hyp.end(), *buy0);
        ASSERT_NE(chosen, hyp.end());
        evals[i].policy_logits[static_cast<std::size_t>(chosen - hyp.begin())] = i == 0 ? 5.0F : -5.0F;
    }
    const std::uint16_t favored = *rem_views[0].view.state().players[0].reserves[1]->card_id;
    buyer.update(evals);
    Decision after_buy = decision;
    ASSERT_FALSE(detail::play_choice(after_buy, *buy0, detail::EpisodeSeeds(19), kPlies, catalog()));
    const auto post = buyer.belief(after_buy, 1, 0.0);
    ASSERT_EQ(post.size(), 1U);
    EXPECT_EQ(post[0].slot, 1U);
    EXPECT_GT(post[0].weight[favored], 0.5F);

    // 3. world_view(..., clear_other_concealed=true) clears concealed on non-actor reserves only.
    Decision world_d = decision;
    world_d.state.current_player = 1;
    const std::uint16_t p1_card = world_d.state.unknown_card_ids.front();
    auto p1_slot = *world_d.state.players[0].reserves[0];
    p1_slot.tier = catalog().card(p1_card).tier;
    p1_slot.card_id = p1_card;
    p1_slot.concealed = true;
    world_d.state.players[1].reserves[0] = p1_slot;
    world_d.state.unknown_card_ids.erase(p1_card);
    internal::Allocation alloc{
        {0, 0, *decision.state.players[0].reserves[0]->card_id, true},
        {0, 1, *decision.state.players[0].reserves[1]->card_id, true},
        {1, 0, *world_d.state.players[1].reserves[0]->card_id, false},
    };
    Decision pub = world_d;
    internal::conceal_all(pub.state);
    Decision own_view;
    Decision known_view;
    internal::world_view(pub, alloc, own_view, false);
    internal::world_view(pub, alloc, known_view, true);
    EXPECT_TRUE(own_view.state.players[0].reserves[0]->concealed);
    EXPECT_FALSE(known_view.state.players[0].reserves[0]->concealed);
    EXPECT_FALSE(known_view.state.players[0].reserves[1]->concealed);
    EXPECT_TRUE(known_view.state.players[1].reserves[0]->concealed);  // actor's own blind reserve stays concealed
}

}  // namespace
