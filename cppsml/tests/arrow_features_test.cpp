#include "cppsml/arrow/features.hpp"
#include "cppsml/arrow/supervised.hpp"
#include "cppsml/episode/supervised.hpp"
#include "cppsml/eat/features.hpp"
#include "splendor/catalog.hpp"
#include "cppsml/common/game.hpp"

#include "nanoarrow/nanoarrow.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace {

struct StreamDeleter {
    void operator()(ArrowArrayStream* stream) const noexcept {
        cppsml::arrow::release_arrow_stream(stream);
    }
};

using OwnedStream = std::unique_ptr<ArrowArrayStream, StreamDeleter>;

}  // namespace

// Regression test for the bulk-append offset bug: bulk-copying every
// candidate's floats before finishing any list element collapses every
// offset onto the last element, so only the outer `[B, K, width]` shape
// (checked by FeaturesTest) does not exercise the defect. This asserts the
// nested per-candidate/per-reference list lengths the Arrow stream must
// preserve.
TEST(ArrowFeaturesTest, CandidateAndReferenceListsPreservePerElementWidth) {
    using namespace cppsml;

    constexpr auto kReferenceWidth = std::tuple_size_v<
        decltype(EatFeatureRow::entity_reference_indices)::value_type>;
    constexpr std::uint64_t kExecutionRoot = 991;
    constexpr GroupWindow kWindow{0, 1};

    const std::string catalog_path =
        std::string(CPPSML_CATALOG);
    const Catalog catalog = Catalog::load(catalog_path);
    constexpr std::uint32_t max_game_plies = 2;
    TeacherConfig teacher;
    teacher.max_depth_plies = 2;
    const std::vector<SupervisedMatchup> matchups{{{{teacher, 0}, {teacher, 1}}, 1}};

    const SupervisedBatch batch = generate_supervised_initial_setup(
        catalog, max_game_plies, kExecutionRoot, matchups, kWindow);
    ASSERT_FALSE(batch.decisions.empty());
    for (const DecisionRecord& decision : batch.decisions) {
        ASSERT_GT(decision.candidate_count, 1)
            << "fixture must offer multiple candidates to exercise per-element offsets";
    }

    const arrow::ArrowStreamPair supervised = arrow::generate_supervised_arrow(
        catalog_path, max_game_plies, kExecutionRoot, matchups, kWindow, nullptr, 0);
    const OwnedStream episodes(static_cast<ArrowArrayStream*>(supervised.episodes));
    const OwnedStream decisions(static_cast<ArrowArrayStream*>(supervised.decisions));
    const OwnedStream features(static_cast<ArrowArrayStream*>(
        arrow::extract_eat_feature_arrow(decisions.get(), catalog_path, max_game_plies)));

    ArrowArrayStream* feature_stream = features.get();
    ArrowSchema schema{};
    ArrowError error{};
    ASSERT_EQ(ArrowArrayStreamGetSchema(feature_stream, &schema, &error), 0);
    ArrowArray array{};
    ASSERT_EQ(ArrowArrayStreamGetNext(feature_stream, &array, &error), 0);
    ASSERT_NE(array.release, nullptr);
    ASSERT_EQ(array.length, static_cast<std::int64_t>(batch.decisions.size()));

    const ArrowArray* candidates = array.children[2];
    const ArrowArray* candidate_items = candidates->children[0];
    const auto* candidate_offsets = static_cast<const std::int32_t*>(candidates->buffers[1]);
    const auto* item_offsets = static_cast<const std::int32_t*>(candidate_items->buffers[1]);

    const ArrowArray* references = array.children[3];
    const ArrowArray* reference_items = references->children[0];
    const auto* reference_offsets = static_cast<const std::int32_t*>(references->buffers[1]);
    const auto* reference_item_offsets =
        static_cast<const std::int32_t*>(reference_items->buffers[1]);

    const ArrowArray* eligible = array.children[6];
    const auto* eligible_offsets = static_cast<const std::int32_t*>(eligible->buffers[1]);
    const auto* eligible_item_offsets =
        static_cast<const std::int32_t*>(eligible->children[0]->buffers[1]);

    for (std::size_t row = 0; row < batch.decisions.size(); ++row) {
        const auto expected_candidates =
            static_cast<std::int32_t>(batch.decisions[row].candidate_count);

        const std::int32_t candidate_begin = candidate_offsets[row];
        const std::int32_t candidate_end = candidate_offsets[row + 1];
        EXPECT_EQ(candidate_end - candidate_begin, expected_candidates)
            << "row " << row << " outer candidate count";
        for (std::int32_t item = candidate_begin; item < candidate_end; ++item) {
            EXPECT_EQ(item_offsets[item + 1] - item_offsets[item], kEatCandidateWidth)
                << "row " << row << " candidate " << item << " inner width";
        }

        const std::int32_t reference_begin = reference_offsets[row];
        const std::int32_t reference_end = reference_offsets[row + 1];
        EXPECT_EQ(reference_end - reference_begin, expected_candidates)
            << "row " << row << " outer reference count";
        for (std::int32_t item = reference_begin; item < reference_end; ++item) {
            EXPECT_EQ(
                reference_item_offsets[item + 1] - reference_item_offsets[item],
                static_cast<std::int32_t>(kReferenceWidth))
                << "row " << row << " reference " << item << " inner width";
        }

        const std::int32_t eligible_begin = eligible_offsets[row];
        const std::int32_t eligible_end = eligible_offsets[row + 1];
        EXPECT_EQ(eligible_end - eligible_begin, expected_candidates)
            << "row " << row << " outer eligible-noble count";
        for (std::int32_t item = eligible_begin; item < eligible_end; ++item) {
            EXPECT_EQ(
                eligible_item_offsets[item + 1] - eligible_item_offsets[item],
                static_cast<std::int32_t>(kVisibleNobleCount))
                << "row " << row << " eligible nobles " << item << " inner width";
        }
    }

    array.release(&array);
    schema.release(&schema);
}

// The Arrow extractor writes rows straight into shared buffers from concurrent row
// chunks, so bitmap bytes, offsets and candidate merges meet at chunk, thread and batch
// boundaries. Every row must still equal the row extractor's output, and each input batch
// must yield one output batch of its rows.
TEST(ArrowFeaturesTest, MultiBatchStreamMatchesRowExtraction) {
    using namespace cppsml;

    constexpr std::uint64_t kExecutionRoot = 4242;
    constexpr std::uint32_t max_game_plies = 120;
    // Groups [0, 1) and [1, 10): a small batch, then one past a single worker's
    // row floor with a ragged final chunk.
    constexpr std::array<GroupWindow, 2> kWindows{{{0, 1}, {1, 9}}};
    const std::string catalog_path =
        std::string(CPPSML_CATALOG);
    const Catalog catalog = Catalog::load(catalog_path);
    TeacherConfig teacher;
    teacher.max_depth_plies = 2;
    const std::vector<SupervisedMatchup> matchups{{{{teacher, 0}, {teacher, 0}}, 10}};

    std::vector<std::vector<DecisionRecord>> expected_batches;
    std::vector<ArrowArray> inputs;
    ArrowSchema input_schema{};
    ArrowError error{};
    for (const GroupWindow& window : kWindows) {
        expected_batches.push_back(generate_supervised_initial_setup(
            catalog, max_game_plies, kExecutionRoot, matchups, window).decisions);
        const arrow::ArrowStreamPair supervised = arrow::generate_supervised_arrow(
            catalog_path, max_game_plies, kExecutionRoot, matchups, window, nullptr, 0);
        const OwnedStream episodes(static_cast<ArrowArrayStream*>(supervised.episodes));
        const OwnedStream decisions(static_cast<ArrowArrayStream*>(supervised.decisions));
        if (input_schema.release == nullptr) {
            ASSERT_EQ(ArrowArrayStreamGetSchema(decisions.get(), &input_schema, &error), 0);
        }
        ArrowArray array{};
        ASSERT_EQ(ArrowArrayStreamGetNext(decisions.get(), &array, &error), 0);
        ASSERT_EQ(array.length, static_cast<std::int64_t>(expected_batches.back().size()));
        inputs.push_back(array);
    }
    ASSERT_GT(expected_batches.back().size(), 512U) << "fixture must span two workers";
    ASSERT_NE(expected_batches.back().size() % 64, 0U) << "fixture must end mid-chunk";

    ArrowArrayStream* input = new ArrowArrayStream{};
    const OwnedStream input_owner(input);
    ASSERT_EQ(ArrowBasicArrayStreamInit(
                  input, &input_schema, static_cast<std::int64_t>(inputs.size())), 0);
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        ArrowBasicArrayStreamSetArray(input, static_cast<std::int64_t>(index), &inputs[index]);
    }
    const OwnedStream features(static_cast<ArrowArrayStream*>(
        arrow::extract_eat_feature_arrow(input, catalog_path, max_game_plies)));

    const auto offsets = [](const ArrowArray* list) {
        return static_cast<const std::int32_t*>(list->buffers[1]);
    };
    for (const std::vector<DecisionRecord>& expected_rows : expected_batches) {
        ArrowArray array{};
        ASSERT_EQ(ArrowArrayStreamGetNext(features.get(), &array, &error), 0);
        ASSERT_NE(array.release, nullptr);
        ASSERT_EQ(array.length, static_cast<std::int64_t>(expected_rows.size()));
        ArrowArray* const* field = array.children;
        const auto* entity_values =
            static_cast<const float*>(field[0]->children[0]->buffers[1]);
        const auto* mask_bits = static_cast<const std::uint8_t*>(
            field[1]->children[0]->buffers[1]);
        const ArrowArray* candidate_items = field[2]->children[0];
        const auto* candidate_values =
            static_cast<const float*>(candidate_items->children[0]->buffers[1]);
        const ArrowArray* reference_items = field[3]->children[0];
        const auto* reference_values =
            static_cast<const std::int64_t*>(reference_items->children[0]->buffers[1]);
        const ArrowArray* keys = field[4]->children[0];
        const auto* key_bytes = static_cast<const char*>(keys->buffers[2]);
        const auto* context_values =
            static_cast<const float*>(field[5]->children[0]->buffers[1]);
        const ArrowArray* eligible_items = field[6]->children[0];
        const auto* eligible_bits =
            static_cast<const std::uint8_t*>(eligible_items->children[0]->buffers[1]);
        const auto* pool_bits = static_cast<const std::uint8_t*>(
            field[7]->children[0]->buffers[1]);

        EatFeatureRow expected;
        for (std::size_t row = 0; row < expected_rows.size(); ++row) {
            const Decision decision{expected_rows[row].observation, expected_rows[row].phase};
            const std::vector<TurnChoice> choices =
                decision_choices(decision, max_game_plies, catalog);
            extract_eat_features(observe_actor(decision), choices, max_game_plies, catalog, expected);
            ASSERT_EQ(offsets(field[0])[row],
                      static_cast<std::int32_t>(row * kEatEntityCount * kEatEntityWidth));
            for (std::size_t entity = 0; entity < kEatEntityCount; ++entity) {
                const auto bit = static_cast<std::int64_t>(row * kEatEntityCount + entity);
                ASSERT_EQ(ArrowBitGet(mask_bits, bit), expected.entity_masks[entity])
                    << "row " << row << " entity " << entity;
                for (std::size_t column = 0; column < kEatEntityWidth; ++column) {
                    ASSERT_EQ(
                        entity_values[(row * kEatEntityCount + entity) * kEatEntityWidth + column],
                        expected.entity_tokens[entity][column])
                        << "row " << row << " entity " << entity << " column " << column;
                }
            }
            for (std::size_t card = 0; card < kCardCount; ++card) {
                ASSERT_EQ(ArrowBitGet(pool_bits, static_cast<std::int64_t>(row * kCardCount + card)),
                          expected.unknown_cards[card])
                    << "row " << row << " card " << card;
            }
            for (std::size_t column = 0; column < kEatDecisionContextWidth; ++column) {
                ASSERT_EQ(context_values[row * kEatDecisionContextWidth + column],
                          expected.decision_context[column]);
            }
            const std::int32_t first = offsets(field[2])[row];
            const auto count = static_cast<std::size_t>(offsets(field[2])[row + 1] - first);
            ASSERT_EQ(count, choices.size()) << "row " << row;
            for (const std::size_t list : {3UL, 4UL, 6UL}) {
                ASSERT_EQ(offsets(field[list])[row], first) << "row " << row << " field " << list;
            }
            for (std::size_t index = 0; index < count; ++index) {
                const std::size_t candidate = static_cast<std::size_t>(first) + index;
                ASSERT_EQ(offsets(candidate_items)[candidate],
                          static_cast<std::int32_t>(candidate * kEatCandidateWidth));
                for (std::size_t column = 0; column < kEatCandidateWidth; ++column) {
                    ASSERT_EQ(candidate_values[candidate * kEatCandidateWidth + column],
                              expected.candidate_action_tokens[index][column]);
                }
                ASSERT_EQ(offsets(reference_items)[candidate],
                          static_cast<std::int32_t>(candidate * kEatReferenceWidth));
                for (std::size_t column = 0; column < kEatReferenceWidth; ++column) {
                    ASSERT_EQ(reference_values[candidate * kEatReferenceWidth + column],
                              expected.entity_reference_indices[index][column]);
                }
                const std::int32_t key_begin = offsets(keys)[candidate];
                ASSERT_EQ(std::string(key_bytes + key_begin,
                                      static_cast<std::size_t>(
                                          offsets(keys)[candidate + 1] - key_begin)),
                          splendor::choice_key(choices[index]));
                ASSERT_EQ(offsets(eligible_items)[candidate],
                          static_cast<std::int32_t>(candidate * kVisibleNobleCount));
                for (std::size_t noble = 0; noble < kVisibleNobleCount; ++noble) {
                    ASSERT_EQ(ArrowBitGet(eligible_bits, static_cast<std::int64_t>(
                                  candidate * kVisibleNobleCount + noble)),
                              expected.eligible_nobles[index][noble])
                        << "row " << row << " candidate " << index;
                }
            }
        }
        array.release(&array);
    }
    ArrowArray end{};
    ASSERT_EQ(ArrowArrayStreamGetNext(features.get(), &end, &error), 0);
    EXPECT_EQ(end.release, nullptr) << "one output batch per input batch";
}
