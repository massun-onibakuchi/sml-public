#include "cppsml/arrow/features.hpp"

#include "decision_internal.hpp"
#include "cppsml/common/task_pool.hpp"
#include "splendor/detail/turn.hpp"
#include "cppsml/eat/features.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cppsml::arrow {
namespace {

using arrow_internal::allocate;
using arrow_internal::ArrayGuard;
using arrow_internal::BatchList;
using arrow_internal::check;
using arrow_internal::DecisionBatches;
using arrow_internal::SchemaGuard;

constexpr std::size_t kMinRowsPerThread = 256;
// Rows are claimed in chunks so faster cores take more of them. A chunk starts at a
// multiple of 8 rows, so the per-row entity-mask and pool bits of concurrent chunks never
// share a bitmap byte.
constexpr std::size_t kChunkRows = 64;
static_assert(kChunkRows % 8 == 0);
constexpr std::size_t kEntityValueCount = kEatEntityCount * kEatEntityWidth;
using EntityTokens = decltype(EatFeatureRow::entity_tokens);
using DecisionContext = decltype(EatFeatureRow::decision_context);
static_assert(sizeof(EntityTokens) == kEntityValueCount * sizeof(float));
static_assert(sizeof(DecisionContext) == kEatDecisionContextWidth * sizeof(float));

// Field order of `configure_eat_feature_schema`.
enum Field : std::size_t {
    kEntityTokens,
    kEntityMasks,
    kCandidateTokens,
    kReferences,
    kActionKeys,
    kDecisionContext,
    kEligibleNobles,
    kUnknownCards,
};

std::size_t select_worker_count(const std::size_t batch_rows) {
    const unsigned hardware = std::thread::hardware_concurrency();
    const std::size_t max_workers = hardware > 0 ? static_cast<std::size_t>(hardware) : 1;
    return std::max<std::size_t>(1, std::min(max_workers, batch_rows / kMinRowsPerThread));
}

std::int32_t offset_of(const std::size_t value) {
    return arrow_internal::offset_of(value, "EAT feature batch");
}

std::uint8_t* allocate_bits(ArrowArray* array, const std::size_t bit_count) {
    const std::size_t bytes = (bit_count + 7) / 8;
    std::uint8_t* bits = allocate<std::uint8_t>(array, 1, bytes);
    if (bytes > 0) std::memset(bits, 0, bytes);
    return bits;
}

void finish_fixed_list(ArrowArray* list, const std::size_t rows, const std::size_t width) {
    std::int32_t* offsets = allocate<std::int32_t>(list, 1, rows + 1);
    offset_of(rows * width);
    for (std::size_t row = 0; row <= rows; ++row) {
        offsets[row] = static_cast<std::int32_t>(row * width);
    }
    list->length = static_cast<std::int64_t>(rows);
    list->children[0]->length = static_cast<std::int64_t>(rows * width);
}

// One chunk's candidates in row order; the merge places them after earlier chunks'.
struct ChunkCandidates {
    std::vector<std::array<float, kEatCandidateWidth>> tokens;
    std::vector<std::array<std::int64_t, kEatReferenceWidth>> references;
    std::vector<std::array<bool, kVisibleNobleCount>> eligible;
    std::string key_bytes;
    std::vector<std::size_t> key_ends;
};

ArrowArray extract_batch(
    const ArrowSchema& schema,
    const DecisionBatches& decisions,
    const Catalog& catalog,
    const std::uint32_t max_game_plies) {
    const std::size_t rows = decisions.rows();
    ArrayGuard array;
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema, &error),
          "initialize EAT feature array");
    ArrowArray* const* fields = array.value.children;
    array.value.length = static_cast<std::int64_t>(rows);

    offset_of(rows * kEntityValueCount);
    auto* const entities = allocate<EntityTokens>(fields[kEntityTokens]->children[0], 1, rows);
    std::uint8_t* const mask_bits =
        allocate_bits(fields[kEntityMasks]->children[0], rows * kEatEntityCount);
    std::uint8_t* const pool_bits =
        allocate_bits(fields[kUnknownCards]->children[0], rows * kCardCount);
    auto* const contexts = allocate<DecisionContext>(fields[kDecisionContext]->children[0], 1, rows);
    finish_fixed_list(fields[kEntityTokens], rows, kEntityValueCount);
    finish_fixed_list(fields[kEntityMasks], rows, kEatEntityCount);
    finish_fixed_list(fields[kUnknownCards], rows, kCardCount);
    finish_fixed_list(fields[kDecisionContext], rows, kEatDecisionContextWidth);

    const std::size_t chunks = (rows + kChunkRows - 1) / kChunkRows;
    TaskPool pool(std::min(select_worker_count(rows), chunks) - 1);
    std::vector<ChunkCandidates> chunk_candidates(chunks);
    std::vector<std::size_t> row_candidates(rows);
    pool.for_each(chunks, [&](const std::size_t chunk) {
        ChunkCandidates& out = chunk_candidates[chunk];
        // Recycled across chunks: a refill overwrites choices in place without allocating.
        thread_local std::vector<TurnChoice> choices;
        const std::size_t row_end = std::min((chunk + 1) * kChunkRows, rows);
        for (std::size_t row = chunk * kChunkRows; row < row_end; ++row) {
            const Decision decision =
                decisions.decision(row, max_game_plies, catalog, "EAT features");
            detail::legal_choices(decision, catalog, choices);
            decltype(EatFeatureRow::entity_masks) masks;
            decltype(EatFeatureRow::unknown_cards) unknown;
            append_eat_features(observe_actor(decision), choices, catalog,
                                {entities[row], masks, unknown, contexts[row],
                                 out.tokens, out.references, out.eligible});
            for (std::size_t entity = 0; entity < kEatEntityCount; ++entity) {
                if (masks[entity]) ArrowBitSet(mask_bits, row * kEatEntityCount + entity);
            }
            for (std::size_t card = 0; card < kCardCount; ++card) {
                if (unknown[card]) ArrowBitSet(pool_bits, row * kCardCount + card);
            }
            for (const auto& choice : choices) {
                detail::append_choice_key(out.key_bytes, choice);
                out.key_ends.push_back(out.key_bytes.size());
            }
            row_candidates[row] = choices.size();
        }
    });

    std::vector<std::size_t> candidate_base(chunks + 1, 0);
    std::vector<std::size_t> key_base(chunks + 1, 0);
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        candidate_base[chunk + 1] = candidate_base[chunk] + chunk_candidates[chunk].tokens.size();
        key_base[chunk + 1] = key_base[chunk] + chunk_candidates[chunk].key_bytes.size();
    }
    const std::size_t candidates = candidate_base.back();
    offset_of(candidates * std::max(kEatCandidateWidth, kVisibleNobleCount));
    offset_of(key_base.back());

    std::vector<std::int32_t> row_offsets(rows + 1, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        row_offsets[row + 1] = row_offsets[row] + static_cast<std::int32_t>(row_candidates[row]);
    }
    for (const Field field : {kCandidateTokens, kReferences, kActionKeys, kEligibleNobles}) {
        std::memcpy(allocate<std::int32_t>(fields[field], 1, rows + 1), row_offsets.data(),
                    row_offsets.size() * sizeof(std::int32_t));
        fields[field]->length = static_cast<std::int64_t>(rows);
    }
    ArrowArray* const candidate_lists = fields[kCandidateTokens]->children[0];
    ArrowArray* const reference_lists = fields[kReferences]->children[0];
    ArrowArray* const eligible_lists = fields[kEligibleNobles]->children[0];
    ArrowArray* const keys = fields[kActionKeys]->children[0];
    float* const candidate_values =
        allocate<float>(candidate_lists->children[0], 1, candidates * kEatCandidateWidth);
    std::int64_t* const reference_values = allocate<std::int64_t>(
        reference_lists->children[0], 1, candidates * kEatReferenceWidth);
    std::uint8_t* const eligible_bits =
        allocate_bits(eligible_lists->children[0], candidates * kVisibleNobleCount);
    std::int32_t* const key_offsets = allocate<std::int32_t>(keys, 1, candidates + 1);
    char* const key_bytes = allocate<char>(keys, 2, key_base.back());
    finish_fixed_list(candidate_lists, candidates, kEatCandidateWidth);
    finish_fixed_list(reference_lists, candidates, kEatReferenceWidth);
    finish_fixed_list(eligible_lists, candidates, kVisibleNobleCount);
    keys->length = static_cast<std::int64_t>(candidates);
    key_offsets[0] = 0;

    pool.for_each(chunks, [&](const std::size_t chunk) {
        const ChunkCandidates& in = chunk_candidates[chunk];
        const std::size_t first = candidate_base[chunk];
        if (in.tokens.empty()) return;
        std::memcpy(candidate_values + first * kEatCandidateWidth, in.tokens.data(),
                    in.tokens.size() * sizeof(in.tokens.front()));
        std::memcpy(reference_values + first * kEatReferenceWidth, in.references.data(),
                    in.references.size() * sizeof(in.references.front()));
        if (!in.key_bytes.empty()) {
            std::memcpy(key_bytes + key_base[chunk], in.key_bytes.data(), in.key_bytes.size());
        }
        for (std::size_t index = 0; index < in.key_ends.size(); ++index) {
            key_offsets[first + index + 1] =
                static_cast<std::int32_t>(key_base[chunk] + in.key_ends[index]);
        }
    });
    // Eligible-noble rows are 3 bits wide, so chunks' ranges share bytes: pack serially.
    std::size_t bit = 0;
    for (const ChunkCandidates& in : chunk_candidates) {
        for (const auto& eligible : in.eligible) {
            for (const bool present : eligible) {
                if (present) ArrowBitSet(eligible_bits, bit);
                ++bit;
            }
        }
    }

    check(ArrowArrayFinishBuilding(&array.value, NANOARROW_VALIDATION_LEVEL_FULL, &error),
          "finish EAT feature array");
    ArrowArray finished{};
    ArrowArrayMove(&array.value, &finished);
    return finished;
}

}  // namespace

void* extract_eat_feature_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies) {
    const Catalog catalog = Catalog::load(catalog_path);
    if (max_game_plies == 0) {
        throw std::invalid_argument("max_game_plies must be positive");
    }
    DecisionBatches decisions(decision_stream);
    SchemaGuard feature_schema;
    arrow_internal::configure_eat_feature_schema(&feature_schema.value);
    BatchList batches;
    while (decisions.next()) {
        batches.arrays.push_back(ArrowArray{});
        batches.arrays.back() =
            extract_batch(feature_schema.value, decisions, catalog, max_game_plies);
    }
    return arrow_internal::release_batches(feature_schema.value, batches, "EAT feature");
}

}  // namespace cppsml::arrow
