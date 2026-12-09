#include "cppsml/arrow/states.hpp"
#include "cppsml/arrow/stream.hpp"

#include "schema_internal.hpp"
#include "state_internal.hpp"
#include "stream_internal.hpp"
#include "splendor/detail/episode.hpp"
#include "splendor/seed.hpp"
#include "cppsml/common/start.hpp"
#include "cppsml/common/game.hpp"
#include "nanoarrow/nanoarrow.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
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
            "start-state Arrow schema does not match sml-start-states-v3");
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
            std::optional<std::string> first_choice;
            if (!ArrowArrayViewIsNull(view.value.children[2], row)) {
                const ArrowStringView key = ArrowArrayViewGetStringUnsafe(view.value.children[2], row);
                first_choice.emplace(key.data, static_cast<std::size_t>(key.size_bytes));
            }
            output.push_back(EpisodeStart{
                ArrowArrayViewGetUIntUnsafe(view.value.children[0], row),
                arrow_internal::decode_state(view.value.children[1], state_row),
                std::move(first_choice),
            });
            // Starts must be omniscient; a seat's view cannot be played.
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
    if (start.first_choice) {
        const std::string& key = *start.first_choice;
        check(ArrowArrayAppendString(
                  array->children[2], {key.data(), static_cast<std::int64_t>(key.size())}),
              "append fork first choice");
    } else {
        check(ArrowArrayAppendNull(array->children[2], 1), "append absent first choice");
    }
    check(ArrowArrayFinishElement(array), "finish start state");
}

// Takes the schema and array.
void* single_batch_stream(SchemaGuard& schema, ArrayGuard& array, const char* name) {
    ArrowError error{};
    check(ArrowArrayFinishBuildingDefault(&array.value, &error),
          std::string("finish ") + name + " array");
    return arrow_internal::make_stream(schema.value, std::span(&array.value, 1), name);
}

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

void* encode_start_states(const std::vector<EpisodeStart>& starts) {
    SchemaGuard schema;
    arrow_internal::configure_start_state_schema(&schema.value);
    ArrayGuard array;
    start_array(schema, array, starts.size());
    for (const EpisodeStart& start : starts) append_start(&array.value, start);
    return single_batch_stream(schema, array, "start-state");
}

}  // namespace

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
        if (starts[index].first_choice) {
            const Decision decision{starts[index].state, DecisionPhase::Main};
            (void)find_choice(
                decision_choices(decision, max_game_plies, catalog), *starts[index].first_choice);
        }
    }
    return encode_start_states(starts);
}

void* fork_starts_arrow(
    void* source_stream,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies) {
    if (!source_stream) throw std::invalid_argument("fork-source Arrow stream is null");
    if (max_game_plies == 0) throw std::invalid_argument("max_game_plies must be positive");
    const Catalog catalog = Catalog::load(catalog_path);
    auto* stream = static_cast<ArrowArrayStream*>(source_stream);
    ArrowError error{};
    SchemaGuard schema;
    check(ArrowArrayStreamGetSchema(stream, &schema.value, &error), "read fork-source schema");
    SchemaGuard expected;
    arrow_internal::configure_fork_source_schema(&expected.value);
    if (!arrow_internal::schema_equal(schema.value, expected.value)) {
        throw std::invalid_argument("fork-source Arrow schema does not match sml-fork-source-v1");
    }
    ViewGuard view;
    check(ArrowArrayViewInitFromSchema(&view.value, &schema.value, &error),
          "initialize fork-source view");
    const auto text = [](const ArrowArrayView* column, const std::int64_t row) {
        const ArrowStringView value = ArrowArrayViewGetStringUnsafe(column, row);
        return std::string(value.data, static_cast<std::size_t>(value.size_bytes));
    };
    std::vector<EpisodeStart> starts;
    std::optional<std::uint64_t> episode;
    bool ended = false;
    Decision decision;
    detail::EpisodeSeeds seeds;
    std::vector<TurnChoice> choices;
    while (true) {
        ArrayGuard array;
        check(ArrowArrayStreamGetNext(stream, &array.value, &error), "read fork-source batch");
        if (!array.value.release) break;
        check(ArrowArrayViewSetArray(&view.value, &array.value, &error), "set fork-source batch");
        ArrowArrayView* const* columns = view.value.children;
        for (std::int64_t row = 0; row < array.value.length; ++row) {
            const std::uint64_t id = ArrowArrayViewGetUIntUnsafe(columns[0], row);
            if (!episode || *episode != id) {
                episode = id;
                ended = false;
                seeds = detail::EpisodeSeeds(ArrowArrayViewGetUIntUnsafe(columns[2], row));
                decision = Decision{
                    initial_state(catalog, kPlayerCount, max_game_plies,
                                  ArrowArrayViewGetUIntUnsafe(columns[1], row)),
                    DecisionPhase::Main};
            }
            const std::string where = "episode " + std::to_string(id);
            if (ended || detail::play_forced(decision, choices, seeds, max_game_plies, catalog)) {
                throw std::invalid_argument(where + " ended before a recorded decision");
            }
            if (observe_actor(decision).state()
                != arrow_internal::decode_state(columns[3], columns[3]->offset + row)) {
                throw std::invalid_argument(where + " departs from its recorded observation");
            }
            if (ArrowArrayViewGetIntUnsafe(columns[5], row) != 0) {
                if (decision.phase != DecisionPhase::Main) {
                    throw std::invalid_argument(where + ": a fork starts at a MAIN decision");
                }
                std::optional<std::string> first_choice;
                if (!ArrowArrayViewIsNull(columns[6], row)) {
                    first_choice = text(columns[6], row);
                    (void)find_choice(choices, *first_choice);
                }
                starts.push_back(EpisodeStart{starts.size(), decision.state, std::move(first_choice)});
            }
            ended = detail::play_choice(
                        decision, find_choice(choices, text(columns[4], row)), seeds,
                        max_game_plies, catalog)
                        .has_value();
        }
    }
    if (starts.empty()) throw std::invalid_argument("fork source marks no fork");
    return encode_start_states(starts);
}

std::vector<EpisodeStart> decode_selected_start_states(
    void* state_stream,
    const std::span<const std::uint64_t> group_coordinates,
    const ForkStarts forks) {
    if (!state_stream) throw std::invalid_argument("selected start-state stream is null");
    if (group_coordinates.empty()) {
        throw std::invalid_argument("selected start coordinates are empty");
    }
    std::vector<EpisodeStart> rows = read_all(static_cast<ArrowArrayStream*>(state_stream));
    const std::unordered_set<std::uint64_t> expected(
        group_coordinates.begin(), group_coordinates.end());
    std::unordered_map<std::uint64_t, EpisodeStart> by_coordinate;
    for (EpisodeStart& row : rows) {
        if (!expected.contains(row.coordinate)) {
            throw std::invalid_argument("selected start-state stream contains an unrequested row");
        }
        if (row.first_choice && forks == ForkStarts::Reject) {
            throw std::invalid_argument("only self-play plays a start with a first choice");
        }
        const std::uint64_t coordinate = row.coordinate;
        if (!by_coordinate.emplace(coordinate, std::move(row)).second) {
            throw std::invalid_argument("selected start-state stream contains a duplicate row");
        }
    }
    if (by_coordinate.size() != expected.size()) {
        throw std::invalid_argument("selected start-state stream is missing a requested row");
    }
    std::vector<EpisodeStart> output;
    output.reserve(group_coordinates.size());
    for (const std::uint64_t coordinate : group_coordinates) {
        output.push_back(by_coordinate.at(coordinate));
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
