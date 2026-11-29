#include "cppsml/nnue/choice_rows.hpp"
#include "cppsml/nnue/rows.hpp"
#include "cppsml/nnue/actor.hpp"
#include "cppsml/nnue/network.hpp"
#include "cppsml/nnue/policy.hpp"
#include "splendor/detail/episode.hpp"
#include "splendor/detail/turn.hpp"
#include "splendor/seed.hpp"
#include "nnue/rows_internal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace cppsml;

constexpr std::uint32_t kPlies = 400;

Catalog load_catalog() { return Catalog::load(CPPSML_CATALOG); }

// Decisions of uniformly random games of `seats` seats, as complete worlds.
std::vector<Decision> random_decisions(
    const Catalog& catalog, const std::uint8_t seats, const std::uint64_t seed, const std::size_t games) {
    std::vector<Decision> out;
    std::vector<TurnChoice> choices;
    for (std::size_t game = 0; game < games; ++game) {
        const std::uint64_t game_seed = splendor::derive64(seed, "nnue-test", {{game, seats}});
        Decision decision{initial_state(catalog, seats, kPlies, game_seed), DecisionPhase::Main};
        const detail::EpisodeSeeds seeds(game_seed);
        std::uint64_t ordinal = 0;
        while (!detail::play_forced(decision, choices, seeds, kPlies, catalog)) {
            out.push_back(decision);
            const std::size_t pick = static_cast<std::size_t>(
                splendor::u01(splendor::derive64(game_seed, "pick", {{ordinal++}}))
                * static_cast<double>(choices.size()));
            const TurnChoice chosen = choices[pick];
            if (detail::play_choice(decision, chosen, seeds, kPlies, catalog)) break;
        }
    }
    return out;
}

std::set<std::uint16_t> row_set(const NnueFrame& frame) {
    const std::set<std::uint16_t> rows(frame.rows.begin(), frame.rows.begin() + frame.count);
    EXPECT_EQ(rows.size(), frame.count) << "a frame lists a row twice";
    return rows;
}

// `decision` with every seat moved `shift` places up the table.
Decision renamed(const Decision& decision, const std::uint8_t shift) {
    Decision out = decision;
    State& state = out.state;
    const std::uint8_t seats = state.player_count;
    for (std::uint8_t seat = 0; seat < seats; ++seat) {
        state.players[(seat + shift) % seats] = decision.state.players[seat];
    }
    state.current_player = static_cast<std::uint8_t>((state.current_player + shift) % seats);
    state.starting_player = static_cast<std::uint8_t>((state.starting_player + shift) % seats);
    if (state.endgame_trigger_player) {
        state.endgame_trigger_player = static_cast<std::uint8_t>((*state.endgame_trigger_player + shift) % seats);
    }
    return out;
}

NnueWeights random_weights(const std::uint8_t seat_offsets, const std::uint64_t seed) {
    constexpr std::uint32_t kWidth = 24, kHidden1 = 8, kHidden2 = 6;
    const std::size_t rows = NnueRowLayout(seat_offsets).size();
    std::mt19937_64 engine(seed);
    std::normal_distribution<float> normal;
    const auto filled = [&](const std::size_t count, const float scale) {
        std::vector<float> values(count);
        for (float& value : values) value = scale * normal(engine);
        return values;
    };
    const std::vector<float> table = filled(rows * kWidth, 0.04F), bias = filled(kWidth, 0.3F);
    const std::vector<float> weights1 = filled(kHidden1 * 2 * kWidth, 0.3F), bias1 = filled(kHidden1, 0.2F);
    const std::vector<float> weights2 = filled(kHidden2 * kHidden1, 0.5F), bias2 = filled(kHidden2, 0.2F);
    const std::vector<float> weights3 = filled(kHidden2, 1.0F);
    return quantize_nnue({seat_offsets, kWidth, kHidden1, kHidden2, table, bias, weights1, bias1,
                          weights2, bias2, weights3, 0.1F});
}

TEST(NnueRows, ATwoOffsetTableHasTheRowsOfItsWeightFiles) {
    // Weight files index this layout; a changed size orphans every stored table.
    EXPECT_EQ(NnueRowLayout(2).size(), 3789U);
    EXPECT_EQ(NnueRowLayout(4).size(), 7401U);
    const NnueRowLayout layout(3);
    const std::vector<NnueRowInfo> rows = layout.rows();
    ASSERT_EQ(rows.size(), layout.size());
    for (std::size_t row = 1; row < rows.size(); ++row) {
        EXPECT_GE(rows[row].group, rows[row - 1].group);
        EXPECT_GE(rows[row].pool, rows[row - 1].pool);
    }
}

TEST(NnueRows, ACardsDeficitRowIsZeroExactlyWhenTheEngineOffersItsPurchase) {
    const Catalog catalog = load_catalog();
    for (const std::uint8_t seats : {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{4}}) {
        const NnueRowLayout layout(4);
        const std::vector<NnueRowInfo> info = layout.rows();
        NnueFrames frames;
        std::size_t affordable_seen = 0;
        for (const Decision& decision : random_decisions(catalog, seats, 11, 6)) {
            if (decision.phase != DecisionPhase::Main) continue;
            std::set<std::uint16_t> buyable;
            for (const TurnChoice& choice : decision_choices(decision, kPlies, catalog)) {
                if (choice.primary.target_card_id
                    && (choice.primary.family == PrimaryFamily::BuyVisible
                        || choice.primary.family == PrimaryFamily::BuyReserved)) {
                    buyable.insert(*choice.primary.target_card_id);
                }
            }
            extract_nnue_rows(observe_actor(decision), catalog, layout, frames);
            ASSERT_EQ(frames.count, seats);
            std::set<std::uint16_t> affordable;
            for (const std::uint16_t row : row_set(frames.frames[0])) {
                const NnueRowInfo& meaning = info[row];
                if (meaning.family == NnueFamily::CardRelation && meaning.seat_offset == 0
                    && meaning.value == 0) {
                    affordable.insert(static_cast<std::uint16_t>(meaning.card));
                }
            }
            EXPECT_EQ(affordable, buyable);
            affordable_seen += affordable.size();
        }
        EXPECT_GT(affordable_seen, 0U);
    }
}

TEST(NnueRows, RenamingSeatsLeavesEveryFrameUnchanged) {
    const Catalog catalog = load_catalog();
    for (const std::uint8_t seats : {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{4}}) {
        const NnueRowLayout layout(seats);
        NnueFrames original, moved;
        for (const Decision& decision : random_decisions(catalog, seats, 12, 3)) {
            extract_nnue_rows(observe_actor(decision), catalog, layout, original);
            const Decision other = renamed(decision, 1);
            extract_nnue_rows(observe_actor(other), catalog, layout, moved);
            for (std::uint8_t frame = 0; frame < seats; ++frame) {
                EXPECT_EQ(row_set(original.frames[frame]), row_set(moved.frames[frame]));
            }
        }
    }
}

TEST(NnueRows, AFrameHoldsOnlyWhatItsViewKnows) {
    const Catalog catalog = load_catalog();
    const NnueRowLayout layout(2);
    NnueFrames first, second;
    std::size_t concealed_seen = 0;
    for (const Decision& decision : random_decisions(catalog, 2, 13, 12)) {
        const std::uint8_t other = next_seat(decision.state, decision.state.current_player);
        Decision changed = decision;
        // Swap the other seat's concealed card with a deck card of its tier: another world
        // the actor cannot tell from this one.
        for (auto& reserve : changed.state.players[other].reserves) {
            if (!reserve || !reserve->concealed) continue;
            for (const auto unknown : changed.state.unknown_card_ids) {
                if (catalog.card(unknown).tier == reserve->tier) {
                    changed.state.unknown_card_ids.erase(unknown);
                    changed.state.unknown_card_ids.insert(*reserve->card_id);
                    reserve->card_id = unknown;
                    break;
                }
            }

            ++concealed_seen;
        }
        if (changed == decision) continue;
        extract_nnue_rows(observe_actor(decision), catalog, layout, first);
        extract_nnue_rows(observe_actor(changed), catalog, layout, second);
        for (std::uint8_t frame = 0; frame < 2; ++frame) {
            EXPECT_EQ(row_set(first.frames[frame]), row_set(second.frames[frame]));
        }
    }
    EXPECT_GT(concealed_seen, 0U);
}

TEST(NnueNetwork, WinSharesFollowTheSeatsWhenTheyAreRenamed) {
    const Catalog catalog = load_catalog();
    for (const std::uint8_t seats : {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{4}}) {
        const NnueNetwork network(random_weights(4, 21), catalog);
        for (const Decision& decision : random_decisions(catalog, seats, 14, 2)) {
            const auto shares = network.win_shares(observe_actor(decision));
            const auto moved = network.win_shares(observe_actor(renamed(decision, 1)));
            float total = 0.0F;
            for (std::uint8_t seat = 0; seat < seats; ++seat) {
                EXPECT_EQ(moved[(seat + 1) % seats], shares[seat]);
                total += shares[seat];
            }
            EXPECT_NEAR(total, 1.0F, 1e-5F);
        }
    }
}

TEST(NnueNetwork, IntegerScoresTrackTheFloatNetworkTheyWereRoundedFrom) {
    const Catalog catalog = load_catalog();
    constexpr std::uint32_t kWidth = 32, kHidden = 8;
    const NnueRowLayout layout(2);
    std::mt19937_64 engine(5);
    std::normal_distribution<float> normal;
    const auto filled = [&](const std::size_t count, const float scale) {
        std::vector<float> values(count);
        for (float& value : values) value = scale * normal(engine);
        return values;
    };
    const std::vector<float> table = filled(layout.size() * kWidth, 0.03F), bias = filled(kWidth, 0.3F);
    const std::vector<float> weights1 = filled(kHidden * 2 * kWidth, 0.2F), bias1 = filled(kHidden, 0.2F);
    const std::vector<float> weights2 = filled(kHidden * kHidden, 0.4F), bias2 = filled(kHidden, 0.2F);
    const std::vector<float> weights3 = filled(kHidden, 0.8F);
    const NnueNetwork network(
        quantize_nnue({2, kWidth, kHidden, kHidden, table, bias, weights1, bias1, weights2, bias2,
                       weights3, 0.05F}),
        catalog);
    const auto clip = [](const double value) { return std::clamp(value, 0.0, 1.0); };
    NnueFrames frames;
    double worst = 0.0;
    for (const Decision& decision : random_decisions(catalog, 2, 15, 4)) {
        const PlayerView view = observe_actor(decision);
        extract_nnue_rows(view, catalog, layout, frames);
        std::array<std::vector<double>, 2> lanes;
        for (std::size_t frame = 0; frame < 2; ++frame) {
            lanes[frame].assign(bias.begin(), bias.end());
            for (std::uint16_t index = 0; index < frames.frames[frame].count; ++index) {
                for (std::uint32_t lane = 0; lane < kWidth; ++lane) {
                    lanes[frame][lane] += table[frames.frames[frame].rows[index] * kWidth + lane];
                }
            }
            for (double& lane : lanes[frame]) lane = clip(lane);
        }
        std::array<double, 2> score{};
        for (std::size_t frame = 0; frame < 2; ++frame) {
            std::vector<double> hidden1(kHidden), hidden2(kHidden);
            for (std::uint32_t unit = 0; unit < kHidden; ++unit) {
                double sum = bias1[unit];
                for (std::uint32_t lane = 0; lane < kWidth; ++lane) {
                    sum += weights1[unit * 2 * kWidth + lane] * lanes[frame][lane]
                        + weights1[unit * 2 * kWidth + kWidth + lane] * lanes[1 - frame][lane];
                }
                hidden1[unit] = clip(sum);
            }
            for (std::uint32_t unit = 0; unit < kHidden; ++unit) {
                double sum = bias2[unit];
                for (std::uint32_t input = 0; input < kHidden; ++input) {
                    sum += weights2[unit * kHidden + input] * hidden1[input];
                }
                hidden2[unit] = clip(sum);
            }
            score[frame] = 0.05;
            for (std::uint32_t unit = 0; unit < kHidden; ++unit) score[frame] += weights3[unit] * hidden2[unit];
        }
        const double share = 1.0 / (1.0 + std::exp(score[1] - score[0]));
        worst = std::max(worst, std::abs(share - network.win_shares(view)[view.actor()]));
    }
    EXPECT_LT(worst, 0.03);
}

TEST(NnueNetwork, PackedTailKeepsExtremeProductsAndTheUnalignedRemainder) {
    // Both halves read all-127 activations. Large positive and negative terms
    // cancel to a small, unclipped score; dropping the last two lanes does not.
    NnueWeights w;
    w.seat_offsets = 2;
    w.width = 33;
    w.hidden1 = w.hidden2 = 5;  // one four-output block and one remaining unit
    w.table.resize(NnueRowLayout(2).size() * w.width);
    w.bias.assign(w.width, 127);
    std::vector<std::int8_t> row(2 * w.width, 127);
    std::fill_n(row.begin(), 32, -128);
    row[64] = 1;
    row[65] = 2;
    for (unsigned i = 0; i < w.hidden1; ++i) w.weights1.insert(w.weights1.end(), row.begin(), row.end());
    w.bias1 = {3756, 3757, 3758, 3759, 3760};  // hidden activations 73..77
    w.weights2.resize(25);
    for (unsigned i = 0; i < 5; ++i) w.weights2[5 * i + i] = 1;
    w.weights3 = {1, -2, 3, -4, 5};
    w.bias2.resize(5);
    NnueFrames frames{};
    frames.count = 2;
    const auto scores = NnueNetwork(std::move(w), load_catalog()).scores(frames);
    EXPECT_EQ(scores[0], 231);
    EXPECT_EQ(scores[1], 231);
}

TEST(NnueNetwork, RejectsATableThatCouldOverflowItsAccumulator) {
    const Catalog catalog = load_catalog();
    NnueWeights weights = random_weights(2, 22);
    EXPECT_LE(nnue_accumulator_bound(weights), 32767);
    // Sixteen seat-count rows of one offset can be active together.
    const NnueRowLayout layout(2);
    for (std::uint32_t row = 0; row < 134; ++row) {
        weights.table[(layout.base(NnueFamily::SeatCount) + row) * weights.width] = 3000;
    }
    EXPECT_GT(nnue_accumulator_bound(weights), 32767);
    EXPECT_THROW(NnueNetwork(weights, catalog), std::invalid_argument);
}

// Exercise both a full SIMD tile and its one-lane tail. Multiple deficit rows
// of one card only count once; at most twelve distinct market cards count.
TEST(NnueNetwork, BoundTakesTheLargestDistinctGroupsPerLane) {
    NnueWeights w;
    w.seat_offsets = 2;
    w.width = 33;
    const NnueRowLayout layout(2);
    w.table.resize(layout.size() * w.width);
    w.bias.resize(w.width);
    w.bias.back() = std::numeric_limits<std::int16_t>::min();
    for (std::size_t card = 0; card < kCardCount; ++card) {
        const auto row = layout.base(NnueFamily::CardRelation) + card * kNnueDeficitRows;
        for (std::size_t deficit = 0; deficit < kNnueDeficitRows; ++deficit) {
            w.table[(row + deficit) * w.width + w.width - 1] = -static_cast<int>(card + deficit);
        }
    }
    int expected = 32768;
    for (int i = 0; i < static_cast<int>(kMarketSlotCount); ++i)
        expected += kCardCount - 1 - i + kNnueDeficitRows - 1;
    EXPECT_EQ(nnue_accumulator_bound(w), expected);
}

TEST(NnueNetwork, RejectsATailThatCouldOverflowInt32) {
    const Catalog catalog = load_catalog();
    for (int layer = 0; layer < 3; ++layer) {
        NnueWeights weights = random_weights(2, 24);
        const std::int32_t edge = std::numeric_limits<std::int32_t>::max() - 126;
        std::int8_t& weight = layer == 0 ? weights.weights1[0] : layer == 1 ? weights.weights2[0] : weights.weights3[0];
        std::int32_t& bias = layer == 0 ? weights.bias1[0] : layer == 1 ? weights.bias2[0] : weights.bias3;
        // One input at 127 times a weight of one reaches the limit exactly.
        std::fill(weights.weights1.begin(), weights.weights1.begin() + 2 * weights.width, std::int8_t{0});
        std::fill(weights.weights2.begin(), weights.weights2.begin() + weights.hidden1, std::int8_t{0});
        std::fill(weights.weights3.begin(), weights.weights3.end(), std::int8_t{0});
        weight = 1;
        bias = edge - 1;
        EXPECT_NO_THROW(NnueNetwork(weights, catalog)) << layer;
        bias = edge;
        EXPECT_THROW(NnueNetwork(weights, catalog), std::invalid_argument) << layer;
        bias = -edge;
        EXPECT_THROW(NnueNetwork(weights, catalog), std::invalid_argument) << layer;
    }
}

TEST(NnueNetwork, AWeightsFileLoadsBackUnchangedAndOnlyForItsCatalog) {
    const Catalog catalog = load_catalog();
    const NnueWeights weights = random_weights(2, 23);
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "cppsml-nnue-test-weights.nnue";
    save_nnue(weights, catalog, path);
    EXPECT_EQ(NnueNetwork::load(path, catalog).weights(), weights);
    {
        std::ofstream out(path, std::ios::binary | std::ios::app);
        out.put('\0');
    }
    EXPECT_THROW(NnueNetwork::load(path, catalog), std::invalid_argument);
    save_nnue(weights, catalog, path);
    const std::filesystem::path other =
        std::filesystem::path(CPPSML_CATALOG).parent_path().parent_path().parent_path().parent_path()
        / "extern/splendor-game/data/standard-catalog-v1/catalog.json";
    EXPECT_THROW(NnueNetwork::load(path, Catalog::load(other)), std::invalid_argument);
    std::filesystem::remove(path);
}

// The actor's frame of `board` as a set.
std::set<std::uint16_t> actor_frame(const nnue_internal::NnueBoard& board, const Catalog& catalog,
                                    const NnueRowLayout& layout) {
    NnueFrames frames;
    nnue_internal::nnue_frames(board, catalog, layout, 1, frames);
    return row_set(frames.frames[0]);
}

TEST(NnueChoiceRows, AChoicesRowsTurnTheActorsFrameIntoItsConsequence) {
    // The consequence board is built from the engine's own step: the primary effect up to
    // its draw, the deck card that will refill a vacated slot, and the noble the turn
    // claims. A choice's signed rows applied to the frame before it give that board's frame.
    const Catalog catalog = load_catalog();
    std::size_t checked = 0, nobles = 0, cleanups = 0;
    for (const std::uint8_t seats : {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{4}}) {
        const NnueChoiceLayout layout(4);
        const NnueRowLayout& rows = layout.state();
        NnueChoiceRows choice_rows;
        for (const Decision& decision : random_decisions(catalog, seats, 31, 4)) {
            const PlayerView view = observe_actor(decision);
            const std::vector<TurnChoice> choices = decision_choices(decision, kPlies, catalog);
            extract_nnue_choice_rows(view, choices, catalog, layout, choice_rows);
            ASSERT_EQ(choice_rows.choices(), choices.size());
            const nnue_internal::NnueBoard board = nnue_internal::nnue_board(view, catalog, rows);
            const std::set<std::uint16_t> before = actor_frame(board, catalog, rows);
            for (std::size_t index = 0; index < choices.size(); ++index) {
                const TurnChoice& choice = choices[index];
                nnue_internal::NnueBoard expected = board;
                const std::uint8_t actor = decision.state.current_player;
                if (choice.phase == DecisionPhase::Main) {
                    const MainOutcome outcome = apply_main(decision, choice, kPlies, catalog);
                    // Only the actor's seat changes; other seats keep the view's knowledge.
                    expected.players[actor] = outcome.state.players[actor];
                    expected.bank = outcome.state.bank_tokens;
                    expected.market = outcome.state.market_card_ids;
                    // A vacated slot or a blind reservation takes the tier's top deck card;
                    // an ending turn leaves a refill undrawn, the rows do not.
                    const PrimaryFamily family = choice.primary.family;
                    if ((family == PrimaryFamily::ReserveVisible || family == PrimaryFamily::BuyVisible
                         || family == PrimaryFamily::ReserveBlind)
                        && expected.deck[*choice.primary.source_tier - 1U] > 0) {
                        --expected.deck[*choice.primary.source_tier - 1U];
                    }
                    // An ending turn's state already holds its forced noble.
                    if (outcome.terminal) expected.nobles = outcome.state.noble_ids;
                    if (choice.eligible_nobles != 0 && !outcome.terminal) {
                        // The turn's cleanup claims a noble: its prestige always, its slot
                        // when only one is eligible.
                        ++nobles;
                        PlayerState& player = expected.players[actor];
                        player.prestige = static_cast<std::uint16_t>(player.prestige + 3);
                        ++player.noble_count;
                        if (std::popcount(static_cast<unsigned>(choice.eligible_nobles)) == 1) {
                            for (std::size_t slot = 0; slot < kMaxVisibleNobles; ++slot) {
                                if (contains(choice.eligible_nobles, slot)) expected.nobles[slot].reset();
                            }
                        }
                    }
                    if (outcome.cleanup_count == 1 && !outcome.terminal) {
                        // A forced cleanup completes the turn: the engine's finished seat is
                        // the consequence's seat, up to a blind reservation's drawn identity.
                        const std::optional<std::uint16_t> drawn = outcome.draw
                            ? std::optional<std::uint16_t>(outcome.outcome_card_ids.front())
                            : std::nullopt;
                        const TurnStep step = resolve_main(outcome, drawn, kPlies, catalog);
                        const PlayerState& finished = step.decision.state.players[actor];
                        EXPECT_EQ(finished.tokens, expected.players[actor].tokens);
                        EXPECT_EQ(finished.prestige, expected.players[actor].prestige);
                        EXPECT_EQ(finished.noble_count, expected.players[actor].noble_count);
                        EXPECT_EQ(step.decision.state.noble_ids, expected.nobles);
                    }
                } else {
                    ++cleanups;
                    const TurnStep step = apply_cleanup(decision, choice, kPlies, catalog);
                    expected.players[actor] = step.decision.state.players[actor];
                    expected.bank = step.decision.state.bank_tokens;
                    expected.nobles = step.decision.state.noble_ids;
                }
                std::set<std::uint16_t> applied = before;
                for (std::uint32_t entry = choice_rows.offsets[index]; entry < choice_rows.offsets[index + 1];
                     ++entry) {
                    const std::int32_t code = choice_rows.entries[entry];
                    const auto row = static_cast<std::uint32_t>(std::abs(code) - 1);
                    if (row >= layout.identity_base()) {
                        EXPECT_GT(code, 0);
                        continue;
                    }
                    if (code > 0) {
                        EXPECT_TRUE(applied.insert(static_cast<std::uint16_t>(row)).second);
                    } else {
                        EXPECT_EQ(applied.erase(static_cast<std::uint16_t>(row)), 1U);
                    }
                }
                EXPECT_EQ(applied, actor_frame(expected, catalog, rows)) << choice_key(choice);
                ++checked;
            }
        }
    }
    EXPECT_GT(checked, 1000U);
    EXPECT_GT(nobles, 0U);
    EXPECT_GT(cleanups, 0U);
}

// The identity rows a choice lists, read through their published meanings, against the
// engine's own description of the choice.
TEST(NnueChoiceRows, IdentityRowsNameTheChoiceAndDistinctChoicesDiffer) {
    const Catalog catalog = load_catalog();
    const NnueChoiceLayout layout(2);
    const std::vector<NnueChoiceRowInfo> identity = layout.identity_rows();
    ASSERT_EQ(layout.size(), layout.identity_base() + identity.size());
    const auto kind_of = [](const TurnChoice& choice) {
        if (choice.phase == DecisionPhase::Cleanup) return NnueChoiceKind::Cleanup;
        switch (choice.primary.family) {
            case PrimaryFamily::Take: return NnueChoiceKind::Take;
            case PrimaryFamily::ReserveVisible: return NnueChoiceKind::ReserveVisible;
            case PrimaryFamily::ReserveBlind: return NnueChoiceKind::ReserveBlind;
            case PrimaryFamily::BuyVisible: return NnueChoiceKind::BuyVisible;
            case PrimaryFamily::BuyReserved: return NnueChoiceKind::BuyReserved;
            case PrimaryFamily::PassForced: return NnueChoiceKind::PassForced;
        }
        throw std::logic_error("unknown primary family");
    };
    NnueChoiceRows choice_rows;
    std::array<std::size_t, 7> families{};
    for (const Decision& decision : random_decisions(catalog, 2, 32, 12)) {
        const std::vector<TurnChoice> choices = decision_choices(decision, kPlies, catalog);
        extract_nnue_choice_rows(observe_actor(decision), choices, catalog, layout, choice_rows);
        std::set<std::vector<std::int32_t>> seen;
        for (std::size_t index = 0; index < choices.size(); ++index) {
            const TurnChoice& choice = choices[index];
            const Primary& primary = choice.primary;
            std::vector<std::int32_t> entries(choice_rows.entries.begin() + choice_rows.offsets[index],
                                              choice_rows.entries.begin() + choice_rows.offsets[index + 1]);
            std::vector<NnueChoiceRowInfo> named;
            for (const std::int32_t code : entries) {
                const auto row = static_cast<std::uint32_t>(std::abs(code) - 1);
                if (row < layout.identity_base()) continue;
                ASSERT_GT(code, 0);
                named.push_back(identity[row - layout.identity_base()]);
                ++families[static_cast<std::size_t>(named.back().family)];
            }
            const auto rows_of = [&](const NnueChoiceFamily family) {
                std::vector<NnueChoiceRowInfo> out;
                std::copy_if(named.begin(), named.end(), std::back_inserter(out),
                             [&](const NnueChoiceRowInfo& info) { return info.family == family; });
                return out;
            };
            const NnueChoiceKind kind = kind_of(choice);
            const auto kinds = rows_of(NnueChoiceFamily::Kind);
            ASSERT_EQ(kinds.size(), 1U);
            EXPECT_EQ(kinds[0].variable, static_cast<std::uint8_t>(kind));

            // A take names the shape of its gains, and whether it returns tokens.
            std::uint32_t colors = 0, gained = 0;
            bool returns = false;
            for (const std::int8_t delta : primary.token_delta) {
                if (delta > 0) ++colors, gained += static_cast<std::uint32_t>(delta);
                returns = returns || delta < 0;
            }
            const NnueTakeShape shape = gained == 0              ? NnueTakeShape::Null
                                        : colors == 1 && gained == 2 ? NnueTakeShape::TwoSame
                                        : colors == 1              ? NnueTakeShape::One
                                        : colors == 2              ? NnueTakeShape::TwoDistinct
                                                                   : NnueTakeShape::ThreeDistinct;
            std::set<std::uint8_t> shapes;
            for (const NnueChoiceRowInfo& info : rows_of(NnueChoiceFamily::TakeShape)) shapes.insert(info.variable);
            std::set<std::uint8_t> expected_shapes;
            if (kind == NnueChoiceKind::Take) {
                expected_shapes.insert(static_cast<std::uint8_t>(shape));
                if (returns) expected_shapes.insert(static_cast<std::uint8_t>(NnueTakeShape::WithReturn));
            }
            EXPECT_EQ(shapes, expected_shapes);

            const auto blind = rows_of(NnueChoiceFamily::BlindTier);
            ASSERT_EQ(blind.size(), kind == NnueChoiceKind::ReserveBlind ? 1U : 0U);
            if (!blind.empty()) EXPECT_EQ(blind[0].tier, static_cast<std::int8_t>(*primary.source_tier));

            const std::uint8_t gold =
                kind == NnueChoiceKind::Cleanup ? 0 : primary.payment[static_cast<std::size_t>(Color::Gold)];
            const auto paid = rows_of(NnueChoiceFamily::GoldPaid);
            ASSERT_EQ(paid.size(), gold > 0 ? 1U : 0U);
            if (!paid.empty()) EXPECT_EQ(paid[0].value, std::min<std::int16_t>(gold, 5));

            std::map<std::int8_t, std::int16_t> returned;
            for (const NnueChoiceRowInfo& info : rows_of(NnueChoiceFamily::Returned)) returned[info.color] = info.value;
            std::map<std::int8_t, std::int16_t> expected_returned;
            for (std::size_t color = 0; color < kTokenColorCount && kind == NnueChoiceKind::Cleanup; ++color) {
                if (choice.returned[color] > 0) {
                    expected_returned[static_cast<std::int8_t>(color)] = std::min<std::int16_t>(choice.returned[color], 3);
                }
            }
            EXPECT_EQ(returned, expected_returned);

            const auto noble = rows_of(NnueChoiceFamily::Noble);
            ASSERT_EQ(noble.size(), kind == NnueChoiceKind::Cleanup && choice.noble_slot ? 1U : 0U);
            if (!noble.empty()) EXPECT_EQ(noble[0].noble, *decision.state.noble_ids[*choice.noble_slot]);

            const int eligible = kind == NnueChoiceKind::Cleanup ? 0 : std::popcount(static_cast<unsigned>(choice.eligible_nobles));
            const auto claimable = rows_of(NnueChoiceFamily::Eligible);
            ASSERT_EQ(claimable.size(), eligible > 0 ? 1U : 0U);
            if (!claimable.empty()) EXPECT_EQ(claimable[0].value, eligible > 1 ? 2 : 1);

            std::sort(entries.begin(), entries.end());
            // Two legal choices with one consequence and one identity would be one choice
            // to the policy; only alternative gold payments of one purchase may coincide.
            if (!seen.insert(entries).second) {
                EXPECT_TRUE(primary.family == PrimaryFamily::BuyVisible || primary.family == PrimaryFamily::BuyReserved);
            }
        }
    }
    // Every family was exercised.
    for (std::size_t family = 0; family < families.size(); ++family) EXPECT_GT(families[family], 0U) << family;
}

// A float policy over the layout of `seat_offsets` offsets with small random weights.
struct RandomPolicy {
    std::uint8_t seat_offsets;
    std::uint32_t width;
    std::vector<float> table, bias, choice_table, choice_bias;

    RandomPolicy(const std::uint8_t seat_offsets_, const std::uint64_t seed, const std::uint32_t width_ = 24)
        : seat_offsets(seat_offsets_), width(width_) {
        const NnueChoiceLayout layout(seat_offsets);
        std::mt19937_64 engine(seed);
        std::normal_distribution<float> normal;
        const auto filled = [&](const std::size_t count, const float scale) {
            std::vector<float> values(count);
            for (float& value : values) value = scale * normal(engine);
            return values;
        };
        table = filled(layout.state().size() * width, 0.04F);
        bias = filled(width, 0.3F);
        choice_table = filled(layout.size() * width, 0.1F);
        choice_bias = filled(layout.size(), 0.1F);
    }

    NnuePolicyFloatWeights floats() const {
        return {seat_offsets, width, table, bias, choice_table, choice_bias};
    }

    // The float logits of `choices`, from the definition in nnue_policy.hpp.
    std::vector<double> logits(const PlayerView& view, const std::vector<TurnChoice>& choices,
                               const Catalog& catalog) const {
        const NnueChoiceLayout layout(seat_offsets);
        NnueFrames frames;
        extract_nnue_rows(view, catalog, layout.state(), frames);
        std::vector<double> h(bias.begin(), bias.end());
        for (std::uint16_t index = 0; index < frames.frames[0].count; ++index) {
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                h[lane] += table[frames.frames[0].rows[index] * width + lane];
            }
        }
        for (double& lane : h) lane = std::clamp(lane, 0.0, 1.0);
        NnueChoiceRows rows;
        extract_nnue_choice_rows(view, choices, catalog, layout, rows);
        std::vector<double> out(choices.size());
        for (std::size_t index = 0; index < choices.size(); ++index) {
            for (std::uint32_t entry = rows.offsets[index]; entry < rows.offsets[index + 1]; ++entry) {
                const std::int32_t code = rows.entries[entry];
                const std::size_t row = static_cast<std::size_t>(std::abs(code) - 1);
                double score = choice_bias[row];
                for (std::uint32_t lane = 0; lane < width; ++lane) score += choice_table[row * width + lane] * h[lane];
                out[index] += code > 0 ? score : -score;
            }
        }
        return out;
    }
};

TEST(NnuePolicy, IntegerLogitsTrackTheFloatPolicyTheyWereRoundedFrom) {
    const Catalog catalog = load_catalog();
    for (const std::uint8_t seats : {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{4}}) {
        const RandomPolicy policy(seats, 41);
        const NnuePolicyNetwork network(quantize_nnue_policy(policy.floats()), catalog);
        std::vector<float> logits;
        double worst = 0.0;
        for (const Decision& decision : random_decisions(catalog, seats, 42, 3)) {
            const PlayerView view = observe_actor(decision);
            const std::vector<TurnChoice> choices = decision_choices(decision, kPlies, catalog);
            network.logits(view, choices, logits);
            const std::vector<double> reference = policy.logits(view, choices, catalog);
            ASSERT_EQ(logits.size(), choices.size());
            for (std::size_t index = 0; index < choices.size(); ++index) {
                worst = std::max(worst, std::abs(logits[index] - reference[index]));
            }
        }
        EXPECT_LT(worst, 0.1) << static_cast<int>(seats) << " seats";
    }
}

TEST(NnuePolicy, RejectsChoiceRowsWhoseDotProductCouldOverflow) {
    const Catalog catalog = load_catalog();
    NnuePolicyWeights weights = quantize_nnue_policy(RandomPolicy(2, 43, 1024).floats());
    EXPECT_NO_THROW(NnuePolicyNetwork(weights, catalog));
    // 1024 lanes at the int16 limit, each times an activation of 127, leave int32.
    std::fill(weights.choice_table.begin(), weights.choice_table.begin() + weights.width, std::int16_t{32767});
    EXPECT_THROW(NnuePolicyNetwork(weights, catalog), std::invalid_argument);
}

TEST(NnuePolicy, AWeightsFileLoadsBackUnchangedAndOnlyForItsCatalog) {
    const Catalog catalog = load_catalog();
    const NnuePolicyWeights weights = quantize_nnue_policy(RandomPolicy(2, 44).floats());
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "cppsml-nnue-test-policy.nnue";
    save_nnue_policy(weights, catalog, path);
    EXPECT_EQ(NnuePolicyNetwork::load(path, catalog).weights(), weights);
    {
        std::ofstream out(path, std::ios::binary | std::ios::app);
        out.put('\0');
    }
    EXPECT_THROW(NnuePolicyNetwork::load(path, catalog), std::invalid_argument);
    save_nnue_policy(weights, catalog, path);
    const std::filesystem::path other =
        std::filesystem::path(CPPSML_CATALOG).parent_path().parent_path().parent_path().parent_path()
        / "extern/splendor-game/data/standard-catalog-v1/catalog.json";
    EXPECT_THROW(NnuePolicyNetwork::load(path, Catalog::load(other)), std::invalid_argument);
    std::filesystem::remove(path);
}

TEST(NnueActor, EvaluatesZeroSumUtilitiesAndThePolicysLogitsAtEverySeatCount) {
    const Catalog catalog = load_catalog();
    for (const std::uint8_t seats : {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{4}}) {
        const NnueNetwork value(random_weights(seats, 45), catalog);
        const NnuePolicyNetwork policy(quantize_nnue_policy(RandomPolicy(seats, 46).floats()), catalog);
        NnueActorEvaluator evaluator(value, policy, "test-actor");
        std::vector<float> logits;
        for (const Decision& decision : random_decisions(catalog, seats, 47, 2)) {
            const PlayerView view = observe_actor(decision);
            const std::vector<TurnChoice> choices = decision_choices(decision, kPlies, catalog);
            const SearchEvaluationInput input{view, choices};
            const std::vector<SearchEvaluation> evaluations = evaluator.evaluate({&input, 1});
            const std::array<float, kMaxPlayers> shares = value.win_shares(view);
            // The engine's outcome law on the expected shares: zero-sum at every seat count.
            float total = 0.0F;
            for (std::uint8_t seat = 0; seat < seats; ++seat) {
                EXPECT_NEAR(evaluations[0].utility[seat], (seats * shares[seat] - 1.0F) / (seats - 1.0F), 1e-5F);
                total += evaluations[0].utility[seat];
            }
            EXPECT_NEAR(total, 0.0F, 1e-5F);
            policy.logits(view, choices, logits);
            EXPECT_EQ(evaluations[0].policy_logits, logits);
        }
    }
    // A value network of another row layout cannot share the policy's frames.
    const NnuePolicyNetwork policy(quantize_nnue_policy(RandomPolicy(2, 46).floats()), catalog);
    EXPECT_THROW(NnueActorEvaluator(NnueNetwork(random_weights(3, 48), catalog), policy, "mismatch"),
                 std::invalid_argument);
}

}  // namespace
