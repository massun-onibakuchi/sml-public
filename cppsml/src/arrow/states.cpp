#include "cppsml/arrow/states.hpp"
#include "cppsml/arrow/stream.hpp"

#include "schema_internal.hpp"
#include "state_internal.hpp"
#include "stream_internal.hpp"
#include "splendor/detail/episode.hpp"
#include "splendor/seed.hpp"
#include "cppsml/episode/start.hpp"
#include "cppsml/common/game.hpp"
#include "nanoarrow/nanoarrow.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cppsml::arrow {
namespace {

using arrow_internal::ArrayGuard;
using arrow_internal::check;
using arrow_internal::SchemaGuard;
using arrow_internal::ViewGuard;

void require_schema(ArrowArrayStream* stream, SchemaGuard& schema) {
    ArrowError error{};
    check(ArrowArrayStreamGetSchema(stream, &schema.value, &error), "read start-state schema");
    SchemaGuard expected;
    arrow_internal::configure_start_state_schema(&expected.value);
    if (!arrow_internal::schema_equal(schema.value, expected.value)) {
        throw std::invalid_argument(
            "start-state Arrow schema does not match sml-start-states-v2");
    }
}

std::vector<EpisodeStart> read_all(ArrowArrayStream* stream) {
    SchemaGuard schema;
    require_schema(stream, schema);
    ArrowError error{};
    ViewGuard view;
    check(ArrowArrayViewInitFromSchema(&view.value, &schema.value, &error),
          "initialize start-state view");
    std::vector<EpisodeStart> output;
    while (true) {
        ArrayGuard array;
        check(ArrowArrayStreamGetNext(stream, &array.value, &error), "read start-state batch");
        if (!array.value.release) break;
        check(ArrowArrayViewSetArray(&view.value, &array.value, &error),
              "set start-state batch");
        for (std::int64_t row = 0; row < array.value.length; ++row) {
            const std::int64_t state_row = view.value.children[1]->offset + row;
            output.push_back(EpisodeStart{
                ArrowArrayViewGetUIntUnsafe(view.value.children[0], row),
                arrow_internal::decode_state(view.value.children[1], state_row),
            });
            // A start is a complete world the environment draws from; a seat's view
            // (any null identity) cannot be played.
            if (!omniscient(output.back().state)) {
                throw std::invalid_argument(
                    "start state " + std::to_string(output.back().coordinate)
                    + " is a view, not a complete world");
            }
        }
    }
    if (output.empty()) throw std::invalid_argument("start-state stream is empty");
    return output;
}

void append_start(ArrowArray* array, const EpisodeStart& start) {
    check(ArrowArrayAppendUInt(array->children[0], start.coordinate),
          "append start coordinate");
    arrow_internal::append_state(array->children[1], start.state);
    check(ArrowArrayFinishElement(array), "finish start state");
}

// One finished array as a single-batch stream; the stream takes the schema and array.
void* single_batch_stream(SchemaGuard& schema, ArrayGuard& array, const char* name) {
    ArrowError error{};
    check(ArrowArrayFinishBuilding(&array.value, NANOARROW_VALIDATION_LEVEL_FULL, &error),
          std::string("finish ") + name + " array");
    return arrow_internal::make_stream(schema.value, std::span(&array.value, 1), name);
}

// An empty array of `schema`, ready to append `rows` rows.
void start_array(SchemaGuard& schema, ArrayGuard& array, const std::size_t rows) {
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema.value, &error), "initialize array");
    check(ArrowArrayStartAppending(&array.value), "start appending");
    check(ArrowArrayReserve(&array.value, static_cast<std::int64_t>(rows)), "reserve rows");
}

void* encode_sampled_provenance(const std::vector<SampledState>& states) {
    SchemaGuard schema;
    arrow_internal::configure_sampled_provenance_schema(&schema.value);
    ArrayGuard array;
    start_array(schema, array, states.size());
    ArrowArray** columns = array.value.children;
    for (std::size_t index = 0; index < states.size(); ++index) {
        const SampledState& row = states[index];
        check(ArrowArrayAppendUInt(columns[0], index), "append start coordinate");
        check(ArrowArrayAppendUInt(columns[1], row.trajectory), "append trajectory");
        check(ArrowArrayAppendUInt(columns[2], row.start_coordinate), "append source start");
        check(ArrowArrayAppendUInt(columns[3], row.stratum), "append stratum");
        check(ArrowArrayAppendUInt(columns[4], row.seat_behaviors[0]), "append behavior");
        check(ArrowArrayAppendUInt(columns[5], row.seat_behaviors[1]), "append behavior");
        check(ArrowArrayAppendDouble(columns[6], row.seat_uniform_mix[0]), "append mix");
        check(ArrowArrayAppendDouble(columns[7], row.seat_uniform_mix[1]), "append mix");
        check(ArrowArrayAppendUInt(columns[8], row.rollout_plies), "append rollout plies");
        check(ArrowArrayAppendUInt(columns[9], row.candidate_count), "append candidates");
        check(ArrowArrayFinishElement(&array.value), "finish provenance row");
    }
    return single_batch_stream(schema, array, "sampled provenance");
}

}  // namespace

void* encode_start_states(const std::vector<EpisodeStart>& starts) {
    SchemaGuard schema;
    arrow_internal::configure_start_state_schema(&schema.value);
    ArrayGuard array;
    start_array(schema, array, starts.size());
    for (const EpisodeStart& start : starts) append_start(&array.value, start);
    return single_batch_stream(schema, array, "start-state");
}

void* import_start_states_arrow(
    void* state_stream,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies) {
    if (!state_stream) throw std::invalid_argument("start-state Arrow stream is null");
    const Catalog catalog = Catalog::load(catalog_path);
    if (max_game_plies == 0) {
        throw std::invalid_argument("max_game_plies must be positive");
    }
    std::vector<EpisodeStart> starts = read_all(
        static_cast<ArrowArrayStream*>(state_stream));
    for (std::size_t index = 0; index < starts.size(); ++index) {
        if (starts[index].coordinate != index) {
            throw std::invalid_argument("start coordinates must be contiguous from zero");
        }
        if (const ValidationResult result = validate_state(
                starts[index].state, max_game_plies, catalog); !result) {
            throw std::invalid_argument(
                "invalid supplied state " + std::to_string(index) + ": " + result.message);
        }
    }
    return encode_start_states(starts);
}

std::vector<EpisodeStart> decode_start_states(void* state_stream) {
    if (!state_stream) throw std::invalid_argument("start-state Arrow stream is null");
    return read_all(static_cast<ArrowArrayStream*>(state_stream));
}

std::vector<EpisodeStart> decode_selected_start_states(
    void* state_stream,
    const std::span<const std::uint64_t> group_coordinates) {
    if (!state_stream) throw std::invalid_argument("selected start-state stream is null");
    if (group_coordinates.empty()) {
        throw std::invalid_argument("selected start coordinates are empty");
    }
    std::vector<EpisodeStart> rows = read_all(static_cast<ArrowArrayStream*>(state_stream));
    const std::unordered_set<std::uint64_t> expected(
        group_coordinates.begin(), group_coordinates.end());
    std::unordered_map<std::uint64_t, State> by_coordinate;
    for (EpisodeStart& row : rows) {
        if (!expected.contains(row.coordinate)) {
            throw std::invalid_argument("selected start-state stream contains an unrequested row");
        }
        if (!by_coordinate.emplace(row.coordinate, std::move(row.state)).second) {
            throw std::invalid_argument("selected start-state stream contains a duplicate row");
        }
    }
    if (by_coordinate.size() != expected.size()) {
        throw std::invalid_argument("selected start-state stream is missing a requested row");
    }
    std::vector<EpisodeStart> output;
    output.reserve(group_coordinates.size());
    for (const std::uint64_t coordinate : group_coordinates) {
        output.push_back(EpisodeStart{coordinate, by_coordinate.at(coordinate)});
    }
    return output;
}

namespace {

StateSamplerConfig sampler_config(
    const std::vector<RulePolicy>& behaviors,
    const std::vector<std::uint32_t>& behavior_weights,
    const std::vector<SamplerStratum>& strata,
    const double max_uniform_mix,
    const std::uint32_t min_rollout_plies,
    const std::uint32_t max_start_ply) {
    if (behaviors.size() != behavior_weights.size()) {
        throw std::invalid_argument("sampler behaviors and weights are not aligned");
    }
    StateSamplerConfig config;
    for (std::size_t index = 0; index < behaviors.size(); ++index) {
        config.behaviors.push_back(SamplerBehavior{behaviors[index], behavior_weights[index]});
    }
    config.strata = strata;
    config.max_uniform_mix = max_uniform_mix;
    config.min_rollout_plies = min_rollout_plies;
    config.max_start_ply = max_start_ply;
    return config;
}

}  // namespace

ValidationResult validate_sampling(
    const std::uint32_t max_game_plies,
    const std::vector<RulePolicy>& behaviors,
    const std::vector<std::uint32_t>& behavior_weights,
    const std::vector<SamplerStratum>& strata,
    const double max_uniform_mix,
    const std::uint32_t min_rollout_plies,
    const std::uint32_t max_start_ply) {
    return validate_state_sampler_config(
        sampler_config(
            behaviors, behavior_weights, strata, max_uniform_mix, min_rollout_plies,
            max_start_ply),
        max_game_plies);
}

SampledStatesArrow sample_states_arrow(
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::uint64_t sampling_root,
    const std::uint64_t trajectory_count,
    const std::vector<RulePolicy>& behaviors,
    const std::vector<std::uint32_t>& behavior_weights,
    const std::vector<SamplerStratum>& strata,
    const double max_uniform_mix,
    const std::uint32_t min_rollout_plies,
    const std::uint32_t max_start_ply,
    void* selected_state_stream,
    const std::uint64_t state_count,
    const std::uint16_t parallel_workers) {
    if (trajectory_count == 0) {
        throw std::invalid_argument("sampler trajectory_count must be positive");
    }
    const StateSamplerConfig config = sampler_config(
        behaviors, behavior_weights, strata, max_uniform_mix, min_rollout_plies, max_start_ply);

    const Catalog catalog = Catalog::load(catalog_path);
    const std::vector<EpisodeStart> starts = selected_state_stream
        ? decode_selected_start_states(
              selected_state_stream,
              selected_start_coordinates(
                  sampling_root, "group-start", 0, trajectory_count, state_count))
        : internal::initial_setup_starts(
              catalog, max_game_plies, sampling_root, 0, trajectory_count);
    SampledStates sampled = sample_reachable_states(
        catalog, max_game_plies, sampling_root, config, starts, 0, parallel_workers);

    SampledStatesArrow output;
    output.stratum_attempts = std::move(sampled.stratum_attempts);
    if (sampled.states.empty()) {
        std::string attempts;
        for (const std::uint64_t count : output.stratum_attempts) {
            attempts += (attempts.empty() ? "" : ",") + std::to_string(count);
        }
        throw std::invalid_argument(
            "sampler emitted no state; per-stratum attempts [" + attempts + "]");
    }
    std::vector<EpisodeStart> emitted;
    emitted.reserve(sampled.states.size());
    for (SampledState& row : sampled.states) {
        emitted.push_back(EpisodeStart{emitted.size(), std::move(row.state)});
    }
    // Provenance reads only the moved-from rows' ancestry fields.
    output.provenance = encode_sampled_provenance(sampled.states);
    try {
        output.states = encode_start_states(emitted);
    } catch (...) {
        release_arrow_stream(output.provenance);
        throw;
    }
    return output;
}

}  // namespace cppsml::arrow
