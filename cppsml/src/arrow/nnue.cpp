#include "cppsml/arrow/nnue.hpp"

#include "decision_internal.hpp"
#include "cppsml/common/task_pool.hpp"
#include "cppsml/nnue/choice_rows.hpp"
#include "cppsml/nnue/network.hpp"
#include "cppsml/nnue/policy.hpp"
#include "cppsml/nnue/rows.hpp"
#include "splendor/detail/turn.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cppsml::arrow {
namespace {

using arrow_internal::allocate;
using arrow_internal::ArrayGuard;
using arrow_internal::check;
using arrow_internal::DecisionBatches;
using arrow_internal::offset_of;
using arrow_internal::SchemaGuard;

constexpr std::size_t kChunkRows = 256;

template <typename Body>
void run_chunks(std::unique_ptr<TaskPool>& pool, const std::size_t chunks, Body&& body) {
    const std::size_t max_threads = internal::threads_per_worker(1);
    if (chunks <= 1 || max_threads <= 1) {
        for (std::size_t chunk = 0; chunk < chunks; ++chunk) body(chunk);
        return;
    }
    if (!pool) pool = std::make_unique<TaskPool>(max_threads - 1);
    pool->for_each(chunks, std::forward<Body>(body));
}

Catalog load_catalog(const std::string& catalog_path, const std::uint32_t max_game_plies) {
    if (max_game_plies == 0) throw std::invalid_argument("max_game_plies must be positive");
    return Catalog::load(catalog_path);
}

template <typename Count>
void append_list_offsets(std::int32_t* offsets, std::size_t& at, const std::vector<Count>& counts) {
    for (const Count count : counts) {
        offsets[at + 1] = offsets[at] + static_cast<std::int32_t>(count);
        ++at;
    }
}

template <typename Values>
void append_values(typename Values::value_type* out, std::size_t& at, const Values& values) {
    if (!values.empty()) {
        std::memcpy(out + at, values.data(), values.size() * sizeof(typename Values::value_type));
    }
    at += values.size();
}

// Per-frame row counts, then all rows.
struct ChunkFrames {
    std::vector<std::uint16_t> frame_rows;
    std::vector<std::uint16_t> rows;
    std::vector<std::uint8_t> decision_frames;

    void append(const NnueFrames& frames) {
        decision_frames.push_back(frames.count);
        for (std::uint8_t frame = 0; frame < frames.count; ++frame) {
            const NnueFrame& active = frames.frames[frame];
            frame_rows.push_back(active.count);
            rows.insert(rows.end(), active.rows.begin(), active.rows.begin() + active.count);
        }
    }
};

ArrowArray extract_batch(
    const ArrowSchema& schema, const DecisionBatches& decisions, const Catalog& catalog,
    const std::uint32_t max_game_plies, const NnueRowLayout& layout,
    std::unique_ptr<TaskPool>& pool) {
    const std::size_t rows = decisions.rows();
    const std::size_t chunks = (rows + kChunkRows - 1) / kChunkRows;
    std::vector<ChunkFrames> chunk_frames(chunks);
    run_chunks(pool, chunks, [&](const std::size_t chunk) {
        ChunkFrames& out = chunk_frames[chunk];
        NnueFrames frames;
        const std::size_t end = std::min((chunk + 1) * kChunkRows, rows);
        for (std::size_t row = chunk * kChunkRows; row < end; ++row) {
            const Decision decision =
                decisions.decision(row, max_game_plies, catalog, "NNUE rows");
            extract_nnue_rows(observe_actor(decision), catalog, layout, frames);
            out.append(frames);
        }
    });

    std::size_t frame_total = 0, row_total = 0;
    for (const ChunkFrames& chunk : chunk_frames) {
        frame_total += chunk.frame_rows.size();
        row_total += chunk.rows.size();
    }
    offset_of(row_total, "NNUE row batch");

    ArrayGuard array;
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema, &error), "initialize NNUE row array");
    ArrowArray* const decision_list = array.value.children[0];
    ArrowArray* const frame_list = decision_list->children[0];
    ArrowArray* const values = frame_list->children[0];
    std::int32_t* const decision_offsets = allocate<std::int32_t>(decision_list, 1, rows + 1);
    std::int32_t* const frame_offsets = allocate<std::int32_t>(frame_list, 1, frame_total + 1);
    std::uint16_t* const row_values = allocate<std::uint16_t>(values, 1, row_total);
    std::size_t decision = 0, frame = 0, value = 0;
    decision_offsets[0] = 0;
    frame_offsets[0] = 0;
    for (const ChunkFrames& chunk : chunk_frames) {
        append_list_offsets(decision_offsets, decision, chunk.decision_frames);
        append_list_offsets(frame_offsets, frame, chunk.frame_rows);
        append_values(row_values, value, chunk.rows);
    }
    array.value.length = static_cast<std::int64_t>(rows);
    decision_list->length = static_cast<std::int64_t>(rows);
    frame_list->length = static_cast<std::int64_t>(frame_total);
    values->length = static_cast<std::int64_t>(row_total);
    check(ArrowArrayFinishBuildingDefault(&array.value, &error),
          "finish NNUE row array");
    ArrowArray finished{};
    ArrowArrayMove(&array.value, &finished);
    return finished;
}

struct ChunkChoices {
    ChunkFrames frames;
    std::vector<std::uint32_t> decision_choices;
    std::vector<std::uint32_t> choice_entries;
    std::vector<std::int32_t> entries;
    std::string key_bytes;
    std::vector<std::uint32_t> key_lengths;
};

ArrowArray extract_choice_batch(
    const ArrowSchema& schema, const DecisionBatches& decisions, const Catalog& catalog,
    const std::uint32_t max_game_plies, const NnueChoiceLayout& layout,
    std::unique_ptr<TaskPool>& pool) {
    const std::size_t rows = decisions.rows();
    const std::size_t chunks = (rows + kChunkRows - 1) / kChunkRows;
    std::vector<ChunkChoices> chunk_out(chunks);
    run_chunks(pool, chunks, [&](const std::size_t chunk) {
        ChunkChoices& out = chunk_out[chunk];
        NnueFrames frames;
        NnueChoiceRows choice_rows;
        const std::size_t end = std::min((chunk + 1) * kChunkRows, rows);
        for (std::size_t row = chunk * kChunkRows; row < end; ++row) {
            const Decision decision =
                decisions.decision(row, max_game_plies, catalog, "NNUE choice rows");
            const PlayerView view = observe_actor(decision);
            extract_nnue_rows(view, catalog, layout.state(), frames);
            out.frames.append(frames);
            const std::vector<TurnChoice> choices = decision_choices(decision, max_game_plies, catalog);
            extract_nnue_choice_rows(view, choices, catalog, layout, choice_rows);
            out.decision_choices.push_back(static_cast<std::uint32_t>(choices.size()));
            for (std::size_t index = 0; index < choices.size(); ++index) {
                out.choice_entries.push_back(choice_rows.offsets[index + 1] - choice_rows.offsets[index]);
                const std::size_t before = out.key_bytes.size();
                splendor::detail::append_choice_key(out.key_bytes, choices[index]);
                out.key_lengths.push_back(static_cast<std::uint32_t>(out.key_bytes.size() - before));
            }
            out.entries.insert(out.entries.end(), choice_rows.entries.begin(), choice_rows.entries.end());
        }
    });

    std::size_t frame_total = 0, row_total = 0, choice_total = 0, entry_total = 0, key_total = 0;
    for (const ChunkChoices& chunk : chunk_out) {
        frame_total += chunk.frames.frame_rows.size();
        row_total += chunk.frames.rows.size();
        choice_total += chunk.choice_entries.size();
        entry_total += chunk.entries.size();
        key_total += chunk.key_bytes.size();
    }
    offset_of(row_total, "NNUE choice frame batch");
    offset_of(entry_total, "NNUE choice row batch");
    offset_of(key_total, "NNUE choice key batch");

    ArrayGuard array;
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema, &error), "initialize NNUE choice array");
    ArrowArray* const frame_decisions = array.value.children[0];
    ArrowArray* const frame_lists = frame_decisions->children[0];
    ArrowArray* const frame_values = frame_lists->children[0];
    ArrowArray* const choice_decisions = array.value.children[1];
    ArrowArray* const choice_lists = choice_decisions->children[0];
    ArrowArray* const choice_values = choice_lists->children[0];
    ArrowArray* const key_decisions = array.value.children[2];
    ArrowArray* const keys = key_decisions->children[0];
    std::int32_t* const frame_decision_offsets = allocate<std::int32_t>(frame_decisions, 1, rows + 1);
    std::int32_t* const frame_offsets = allocate<std::int32_t>(frame_lists, 1, frame_total + 1);
    std::uint16_t* const row_values = allocate<std::uint16_t>(frame_values, 1, row_total);
    std::int32_t* const choice_decision_offsets = allocate<std::int32_t>(choice_decisions, 1, rows + 1);
    std::int32_t* const choice_offsets = allocate<std::int32_t>(choice_lists, 1, choice_total + 1);
    std::int32_t* const entry_values = allocate<std::int32_t>(choice_values, 1, entry_total);
    std::int32_t* const key_decision_offsets = allocate<std::int32_t>(key_decisions, 1, rows + 1);
    std::int32_t* const key_offsets = allocate<std::int32_t>(keys, 1, choice_total + 1);
    char* const key_bytes = allocate<char>(keys, 2, key_total);
    frame_decision_offsets[0] = frame_offsets[0] = choice_decision_offsets[0] = choice_offsets[0] = 0;
    key_decision_offsets[0] = key_offsets[0] = 0;
    std::size_t decision_at = 0, frame_at = 0, choice_decision_at = 0, choice_at = 0;
    std::size_t key_decision_at = 0, key_at = 0, row_at = 0, entry_at = 0, byte_at = 0;
    for (const ChunkChoices& chunk : chunk_out) {
        append_list_offsets(frame_decision_offsets, decision_at, chunk.frames.decision_frames);
        append_list_offsets(frame_offsets, frame_at, chunk.frames.frame_rows);
        append_list_offsets(choice_decision_offsets, choice_decision_at, chunk.decision_choices);
        append_list_offsets(choice_offsets, choice_at, chunk.choice_entries);
        append_list_offsets(key_decision_offsets, key_decision_at, chunk.decision_choices);
        append_list_offsets(key_offsets, key_at, chunk.key_lengths);
        append_values(key_bytes, byte_at, chunk.key_bytes);
        append_values(row_values, row_at, chunk.frames.rows);
        append_values(entry_values, entry_at, chunk.entries);
    }
    array.value.length = static_cast<std::int64_t>(rows);
    frame_decisions->length = choice_decisions->length = static_cast<std::int64_t>(rows);
    key_decisions->length = static_cast<std::int64_t>(rows);
    keys->length = static_cast<std::int64_t>(choice_total);
    frame_lists->length = static_cast<std::int64_t>(frame_total);
    frame_values->length = static_cast<std::int64_t>(row_total);
    choice_lists->length = static_cast<std::int64_t>(choice_total);
    choice_values->length = static_cast<std::int64_t>(entry_total);
    check(ArrowArrayFinishBuildingDefault(&array.value, &error),
          "finish NNUE choice array");
    ArrowArray finished{};
    ArrowArrayMove(&array.value, &finished);
    return finished;
}

ArrowArray evaluate_batch(
    const ArrowSchema& schema, const DecisionBatches& decisions, const std::uint32_t max_game_plies,
    const NnueNetwork& network, std::unique_ptr<TaskPool>& pool) {
    const std::size_t rows = decisions.rows();
    const std::size_t chunks = (rows + kChunkRows - 1) / kChunkRows;
    // Two-seat states: frames = kPlayerCount.
    constexpr std::size_t kFrames = kPlayerCount;
    offset_of(rows * kFrames, "NNUE share batch");
    ArrayGuard array;
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema, &error), "initialize NNUE share array");
    ArrowArray* const list = array.value.children[0];
    std::int32_t* const offsets = allocate<std::int32_t>(list, 1, rows + 1);
    float* const shares = allocate<float>(list->children[0], 1, rows * kFrames);
    for (std::size_t row = 0; row <= rows; ++row) {
        offsets[row] = static_cast<std::int32_t>(row * kFrames);
    }
    run_chunks(pool, chunks, [&](const std::size_t chunk) {
        const std::size_t end = std::min((chunk + 1) * kChunkRows, rows);
        for (std::size_t row = chunk * kChunkRows; row < end; ++row) {
            const Decision decision =
                decisions.decision(row, max_game_plies, network.catalog(), "NNUE evaluations");
            const PlayerView view = observe_actor(decision);
            const std::array<float, kMaxPlayers> by_seat = network.win_shares(view);
            for (std::size_t frame = 0; frame < kFrames; ++frame) {
                shares[row * kFrames + frame] = by_seat[(view.actor() + frame) % kFrames];
            }
        }
    });
    array.value.length = static_cast<std::int64_t>(rows);
    list->length = static_cast<std::int64_t>(rows);
    list->children[0]->length = static_cast<std::int64_t>(rows * kFrames);
    check(ArrowArrayFinishBuildingDefault(&array.value, &error),
          "finish NNUE share array");
    ArrowArray finished{};
    ArrowArrayMove(&array.value, &finished);
    return finished;
}

}  // namespace

void* nnue_row_table_arrow(const std::uint8_t seat_offsets, const std::string& catalog_path) {
    const Catalog catalog = Catalog::load(catalog_path);
    const std::vector<NnueRowInfo> rows = NnueRowLayout(seat_offsets).rows();
    SchemaGuard schema;
    arrow_internal::configure_nnue_row_table_schema(&schema.value);
    ArrayGuard array;
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema.value, &error),
          "initialize NNUE row table");
    check(ArrowArrayStartAppending(&array.value), "start NNUE row table");
    ArrowArray* const* fields = array.value.children;
    for (const NnueRowInfo& row : rows) {
        const std::string_view family = nnue_family_name(row.family);
        check(ArrowArrayAppendString(
                  fields[0], {family.data(), static_cast<std::int64_t>(family.size())}),
              "append NNUE row family");
        check(ArrowArrayAppendUInt(fields[1], row.variable), "append NNUE row field");
        const std::int64_t integers[] = {row.seat_offset, row.zone, row.color, row.tier,
                                         row.card, row.noble, row.value};
        for (std::size_t index = 0; index < std::size(integers); ++index) {
            check(ArrowArrayAppendInt(fields[2 + index], integers[index]), "append NNUE row field");
        }
        check(ArrowArrayAppendUInt(fields[9], row.ordered ? 1 : 0), "append NNUE row field");
        check(ArrowArrayAppendUInt(fields[10], row.group), "append NNUE row field");
        check(ArrowArrayAppendUInt(fields[11], row.pool), "append NNUE row field");
        check(ArrowArrayAppendUInt(fields[12], row.pool_capacity), "append NNUE row field");
        std::int64_t attributes[] = {-1, -1, -1};
        if (row.card >= 0) {
            const Card& card = catalog.card(static_cast<std::uint16_t>(row.card));
            attributes[0] = card.tier;
            attributes[1] = static_cast<std::int64_t>(card.bonus);
            attributes[2] = card.prestige;
        }
        for (std::size_t index = 0; index < std::size(attributes); ++index) {
            check(ArrowArrayAppendInt(fields[13 + index], attributes[index]), "append NNUE row field");
        }
        check(ArrowArrayFinishElement(&array.value), "finish NNUE row");
    }
    check(ArrowArrayFinishBuildingDefault(&array.value, &error), "finish NNUE row table");
    return arrow_internal::make_stream(schema.value, std::span(&array.value, 1), "NNUE row table");
}

void* extract_nnue_rows_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::uint8_t seat_offsets) {
    const Catalog catalog = load_catalog(catalog_path, max_game_plies);
    const NnueRowLayout layout(seat_offsets);
    std::unique_ptr<TaskPool> pool;
    return arrow_internal::map_decision_batches(
        decision_stream, arrow_internal::configure_nnue_frames_schema,
        [&](const ArrowSchema& schema, const DecisionBatches& decisions) {
            return extract_batch(schema, decisions, catalog, max_game_plies, layout, pool);
        },
        "NNUE row");
}

void* nnue_choice_row_table_arrow(const std::uint8_t seat_offsets) {
    const std::vector<NnueChoiceRowInfo> rows = NnueChoiceLayout(seat_offsets).identity_rows();
    SchemaGuard schema;
    arrow_internal::configure_nnue_choice_row_table_schema(&schema.value);
    ArrayGuard array;
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema.value, &error),
          "initialize NNUE choice row table");
    check(ArrowArrayStartAppending(&array.value), "start NNUE choice row table");
    ArrowArray* const* fields = array.value.children;
    for (const NnueChoiceRowInfo& row : rows) {
        const std::string_view family = nnue_choice_family_name(row.family);
        check(ArrowArrayAppendString(
                  fields[0], {family.data(), static_cast<std::int64_t>(family.size())}),
              "append NNUE choice row family");
        check(ArrowArrayAppendUInt(fields[1], row.variable), "append NNUE choice row field");
        const std::int64_t integers[] = {row.color, row.tier, row.noble, row.value};
        for (std::size_t index = 0; index < std::size(integers); ++index) {
            check(ArrowArrayAppendInt(fields[2 + index], integers[index]), "append NNUE choice row field");
        }
        check(ArrowArrayAppendUInt(fields[6], row.ordered ? 1 : 0), "append NNUE choice row field");
        check(ArrowArrayAppendUInt(fields[7], row.group), "append NNUE choice row field");
        check(ArrowArrayFinishElement(&array.value), "finish NNUE choice row");
    }
    check(ArrowArrayFinishBuildingDefault(&array.value, &error), "finish NNUE choice row table");
    return arrow_internal::make_stream(
        schema.value, std::span(&array.value, 1), "NNUE choice row table");
}

void* extract_nnue_choice_rows_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::uint8_t seat_offsets) {
    const Catalog catalog = load_catalog(catalog_path, max_game_plies);
    const NnueChoiceLayout layout(seat_offsets);
    std::unique_ptr<TaskPool> pool;
    return arrow_internal::map_decision_batches(
        decision_stream, arrow_internal::configure_nnue_choice_rows_schema,
        [&](const ArrowSchema& schema, const DecisionBatches& decisions) {
            return extract_choice_batch(schema, decisions, catalog, max_game_plies, layout, pool);
        },
        "NNUE choice row");
}

void* evaluate_nnue_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::string& weights_path) {
    const NnueNetwork network =
        NnueNetwork::load(weights_path, load_catalog(catalog_path, max_game_plies));
    std::unique_ptr<TaskPool> pool;
    return arrow_internal::map_decision_batches(
        decision_stream, arrow_internal::configure_nnue_share_schema,
        [&](const ArrowSchema& schema, const DecisionBatches& decisions) {
            return evaluate_batch(schema, decisions, max_game_plies, network, pool);
        },
        "NNUE share");
}

namespace {

ArrowArray policy_batch(
    const ArrowSchema& schema, const DecisionBatches& decisions, const std::uint32_t max_game_plies,
    const NnuePolicyNetwork& network, std::unique_ptr<TaskPool>& pool) {
    const std::size_t rows = decisions.rows();
    const std::size_t chunks = (rows + kChunkRows - 1) / kChunkRows;
    std::vector<std::vector<std::uint32_t>> chunk_counts(chunks);
    std::vector<std::vector<float>> chunk_logits(chunks);
    run_chunks(pool, chunks, [&](const std::size_t chunk) {
        std::vector<float> logits;
        const std::size_t end = std::min((chunk + 1) * kChunkRows, rows);
        for (std::size_t row = chunk * kChunkRows; row < end; ++row) {
            const Decision decision =
                decisions.decision(row, max_game_plies, network.catalog(), "NNUE policy");
            const std::vector<TurnChoice> choices =
                decision_choices(decision, max_game_plies, network.catalog());
            network.logits(observe_actor(decision), choices, logits);
            chunk_counts[chunk].push_back(static_cast<std::uint32_t>(logits.size()));
            chunk_logits[chunk].insert(chunk_logits[chunk].end(), logits.begin(), logits.end());
        }
    });
    std::size_t total = 0;
    for (const std::vector<float>& logits : chunk_logits) total += logits.size();
    offset_of(total, "NNUE logit batch");
    ArrayGuard array;
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema, &error), "initialize NNUE logit array");
    ArrowArray* const list = array.value.children[0];
    std::int32_t* const offsets = allocate<std::int32_t>(list, 1, rows + 1);
    float* const values = allocate<float>(list->children[0], 1, total);
    offsets[0] = 0;
    std::size_t decision = 0, value = 0;
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        append_list_offsets(offsets, decision, chunk_counts[chunk]);
        append_values(values, value, chunk_logits[chunk]);
    }
    array.value.length = static_cast<std::int64_t>(rows);
    list->length = static_cast<std::int64_t>(rows);
    list->children[0]->length = static_cast<std::int64_t>(total);
    check(ArrowArrayFinishBuildingDefault(&array.value, &error),
          "finish NNUE logit array");
    ArrowArray finished{};
    ArrowArrayMove(&array.value, &finished);
    return finished;
}

}  // namespace

void* evaluate_nnue_policy_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::string& weights_path) {
    const NnuePolicyNetwork network =
        NnuePolicyNetwork::load(weights_path, load_catalog(catalog_path, max_game_plies));
    std::unique_ptr<TaskPool> pool;
    return arrow_internal::map_decision_batches(
        decision_stream, arrow_internal::configure_nnue_logits_schema,
        [&](const ArrowSchema& schema, const DecisionBatches& decisions) {
            return policy_batch(schema, decisions, max_game_plies, network, pool);
        },
        "NNUE logit");
}

}  // namespace cppsml::arrow
