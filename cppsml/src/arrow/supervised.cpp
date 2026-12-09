#include "cppsml/arrow/supervised.hpp"
#include "cppsml/arrow/self_play.hpp"
#include "cppsml/arrow/states.hpp"

#include "schema_internal.hpp"
#include "self_play_internal.hpp"
#include "state_internal.hpp"
#include "stream_internal.hpp"
#include "splendor/action_tree.hpp"
#include "cppsml/episode/fixed_state.hpp"
#include "cppsml/episode/self_play.hpp"
#include "cppsml/common/start.hpp"
#include "cppsml/actor/actor.hpp"
#include "cppsml/common/game.hpp"
#include "nanoarrow/nanoarrow.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cppsml::arrow {
namespace {

using arrow_internal::append_unsigned_list;
using arrow_internal::ArrayGuard;
using arrow_internal::check;
using arrow_internal::SchemaGuard;

SchemaGuard episode_schema() {
    SchemaGuard schema;
    arrow_internal::configure_episode_schema(&schema.value);
    return schema;
}

SchemaGuard decision_schema() {
    SchemaGuard schema;
    arrow_internal::configure_decision_schema(&schema.value);
    return schema;
}

SchemaGuard self_play_episode_schema() {
    SchemaGuard schema;
    arrow_internal::configure_self_play_episode_schema(&schema.value);
    return schema;
}

SchemaGuard self_play_decision_schema() {
    SchemaGuard schema;
    arrow_internal::configure_self_play_decision_schema(&schema.value);
    return schema;
}

SchemaGuard fixed_state_search_schema() {
    SchemaGuard schema;
    arrow_internal::configure_fixed_state_search_schema(&schema.value);
    return schema;
}

void append_string_list(
    ArrowArray* array,
    const std::vector<std::string>& values) {
    for (const std::string& value : values) {
        const ArrowStringView item{
            value.data(), static_cast<std::int64_t>(value.size())};
        check(ArrowArrayAppendString(array->children[0], item), "append list string");
    }
    check(ArrowArrayFinishElement(array), "finish string list");
}

// Shared by supervised and self-play sources, schema order.
template <typename Episode>
void append_episode_columns(ArrowArray* array, const Episode& episode) {
    check(ArrowArrayAppendUInt(array->children[0], episode.group_id), "append group id");
    check(ArrowArrayAppendUInt(array->children[1], episode.orientation), "append orientation");
    check(ArrowArrayAppendUInt(array->children[2], episode.start_coordinate), "append coordinate");
    check(ArrowArrayAppendUInt(array->children[3], episode.episode_seed), "append episode seed");
    check(ArrowArrayAppendUInt(array->children[4], episode.decision_count), "append count");
    check(ArrowArrayAppendUInt(
              array->children[5], static_cast<std::uint8_t>(episode.terminal.reason)),
          "append terminal reason");
    if (const std::optional<std::uint8_t> winner = sole_winner(episode.terminal.winners)) {
        check(ArrowArrayAppendUInt(array->children[6], *winner), "append winner");
    } else {
        check(ArrowArrayAppendNull(array->children[6], 1), "append winner null");
    }
    append_unsigned_list(
        array->children[7], std::span(episode.terminal.final_prestige).first(kPlayerCount));
    append_unsigned_list(
        array->children[8], std::span(episode.terminal.purchased_cards).first(kPlayerCount));
}

void append_episode(ArrowArray* array, const SupervisedEpisodeRecord& episode) {
    append_episode_columns(array, episode);
    append_unsigned_list(array->children[9], episode.seat_teacher_indices);
    check(ArrowArrayFinishElement(array), "finish episode");
}

void append_self_play_episode(
    ArrowArray* array,
    const SelfPlayEpisodeRecord& episode) {
    append_episode_columns(array, episode);
    check(ArrowArrayAppendUInt(array->children[9], episode.start_game_ply),
          "append start game ply");
    check(ArrowArrayAppendUInt(array->children[10], episode.turn_count), "append turn count");
    check(ArrowArrayFinishElement(array), "finish self-play episode");
}

template <typename Probability>
void append_decision_prefix(ArrowArray* array, const PolicyDecisionRecord<Probability>& decision) {
    check(ArrowArrayAppendUInt(array->children[0], decision.group_id), "append group id");
    check(ArrowArrayAppendUInt(array->children[1], decision.orientation), "append orientation");
    check(ArrowArrayAppendUInt(array->children[2], decision.decision_ordinal), "append ordinal");
    arrow_internal::append_state(array->children[3], decision.observation);
    check(ArrowArrayAppendUInt(array->children[4], decision.candidate_count),
          "append candidate count");
    const ArrowStringView action_key{
        decision.selected_action_key.data(),
        static_cast<std::int64_t>(decision.selected_action_key.size())};
    check(ArrowArrayAppendString(array->children[5], action_key), "append action key");
    for (const double probability : decision.policy_target) {
        check(ArrowArrayAppendDouble(array->children[6]->children[0], probability),
              "append policy target");
    }
    check(ArrowArrayFinishElement(array->children[6]), "finish policy target");
    check(ArrowArrayAppendUInt(
              array->children[7], decision.phase == DecisionPhase::Main ? 0 : 1),
          "append decision phase");
}

void append_decision(ArrowArray* array, const DecisionRecord& decision) {
    append_decision_prefix(array, decision);
    check(ArrowArrayFinishElement(array), "finish decision");
}

void append_mean_action_values(
    ArrowArray* list, const std::vector<std::optional<double>>& values) {
    for (const auto& value : values) {
        if (value) {
            check(ArrowArrayAppendDouble(list->children[0], *value), "append mean action value");
        } else {
            check(ArrowArrayAppendNull(list->children[0], 1), "append mean action value null");
        }
    }
    check(ArrowArrayFinishElement(list), "finish mean action values");
}

template <typename Probability>
void append_self_play_decision_fields(
    ArrowArray* array,
    const SearchedDecisionRecord<Probability>& record) {
    append_decision_prefix(array, record.decision);
    append_unsigned_list(array->children[8], record.visit_counts);
    append_unsigned_list(array->children[9], record.noise_visit_counts);
    check(ArrowArrayAppendUInt(array->children[10], record.root_visit_total),
          "append root visit total");
    check(ArrowArrayAppendUInt(array->children[11], record.noise_visit_total),
          "append noise visit total");
    check(ArrowArrayAppendDouble(array->children[12], record.root_value),
          "append root value");
    check(ArrowArrayAppendUInt(array->children[13], record.completed_simulations),
          "append completed simulations");
    append_string_list(array->children[14], record.candidate_keys);
    for (const float prior : record.root_priors) {
        check(ArrowArrayAppendDouble(array->children[15]->children[0], prior),
              "append root prior");
    }
    check(ArrowArrayFinishElement(array->children[15]), "finish root priors");
    check(ArrowArrayAppendUInt(array->children[16], record.model_simulations),
          "append model simulations");
}

void append_self_play_decision(
    ArrowArray* array,
    const SelfPlayDecisionRecord& record) {
    append_self_play_decision_fields(array, record);
    check(ArrowArrayAppendUInt(array->children[17], record.turn_ordinal),
          "append turn ordinal");
    check(ArrowArrayAppendUInt(array->children[18], record.full_search ? 1 : 0),
          "append full search");
    check(ArrowArrayAppendUInt(array->children[19], record.root_resolved ? 1 : 0),
          "append root resolved");
    check(ArrowArrayAppendDouble(array->children[20], record.root_evaluator_value),
          "append root evaluator value");
    append_mean_action_values(array->children[21], record.mean_action_values);
    check(ArrowArrayFinishElement(array), "finish self-play decision");
}

void append_fixed_state_search(
    ArrowArray* array,
    const FixedStateSearchRecord& record) {
    append_self_play_decision_fields(array, record.base);
    append_mean_action_values(array->children[17], record.base.mean_action_values);
    check(ArrowArrayAppendDouble(array->children[18], record.root_evaluator_value),
          "append root evaluator value");
    for (const ActionNode& node : record.tree) {
        check(ArrowArrayAppendUInt(
                  array->children[19]->children[0], static_cast<std::uint8_t>(node.family)),
              "append tree family");
        check(ArrowArrayAppendUInt(array->children[20]->children[0], node.intent),
              "append tree intent");
        check(ArrowArrayAppendUInt(array->children[21]->children[0], node.null ? 1 : 0),
              "append null take");
    }
    for (const std::int64_t column : {19, 20, 21}) {
        check(ArrowArrayFinishElement(array->children[column]), "finish tree column");
    }
    check(ArrowArrayFinishElement(array), "finish fixed-state search row");
}

// Drop growth slack in retained arrays.
void shrink_buffers(ArrowArray* array) {
    for (std::int64_t i = 0; i < array->n_buffers; ++i) {
        ArrowBuffer* buffer = ArrowArrayBuffer(array, i);
        if (buffer->size_bytes > 0) {
            check(ArrowBufferResize(buffer, buffer->size_bytes, 1), "ArrowBufferResize");
        }
    }
    for (std::int64_t i = 0; i < array->n_children; ++i) shrink_buffers(array->children[i]);
}

template <typename Record, typename Append>
void build_array(
    const SchemaGuard& schema,
    const std::vector<Record>& records,
    Append append,
    ArrayGuard& array,
    const bool shrink) {
    ArrowError error{};
    check(ArrowArrayInitFromSchema(&array.value, &schema.value, &error),
          "ArrowArrayInitFromSchema");
    check(ArrowArrayStartAppending(&array.value), "ArrowArrayStartAppending");
    check(ArrowArrayReserve(&array.value, static_cast<std::int64_t>(records.size())),
          "ArrowArrayReserve");
    for (const Record& record : records) append(&array.value, record);
    if (shrink) shrink_buffers(&array.value);
    check(ArrowArrayFinishBuildingDefault(&array.value, &error),
          "ArrowArrayFinishBuilding");
}

template <typename Record, typename Append>
void* record_stream(SchemaGuard schema, const std::vector<Record>& records, Append append) {
    ArrayGuard array;
    build_array(schema, records, append, array, false);
    return arrow_internal::make_stream(schema.value, std::span(&array.value, 1), "record");
}

ArrowStreamPair make_supervised_streams(const SupervisedBatch& batch) {
    ArrowStreamPair output;
    try {
        output.episodes = record_stream(episode_schema(), batch.episodes, append_episode);
        output.decisions = record_stream(decision_schema(), batch.decisions, append_decision);
    } catch (...) {
        release_arrow_stream(output.episodes);
        throw;
    }
    return output;
}

}  // namespace

ArrowStreamPair generate_supervised_arrow(
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::uint64_t execution_root,
    const std::vector<SupervisedMatchup>& matchups,
    const GroupWindow window,
    void* selected_state_stream,
    const std::uint64_t state_count) {
    const Catalog catalog = Catalog::load(catalog_path);
    if (!selected_state_stream) {
        return make_supervised_streams(generate_supervised_initial_setup(
            catalog, max_game_plies, execution_root, matchups, window));
    }
    const std::vector<EpisodeStart> starts = decode_selected_start_states(
        selected_state_stream,
        selected_start_coordinates(
            execution_root, "group-start", window.begin, window.count, state_count));
    return make_supervised_streams(generate_supervised_from_starts(
        catalog, max_game_plies, execution_root, matchups, starts, window.begin));
}

void build_self_play_decision_array(
    const std::vector<SelfPlayDecisionRecord>& records, ArrowArray* out) {
    ArrayGuard array;
    build_array(self_play_decision_schema(), records, append_self_play_decision, array, true);
    ArrowArrayMove(&array.value, out);
}

void build_self_play_episode_array(
    const std::vector<SelfPlayEpisodeRecord>& records, ArrowArray* out) {
    ArrayGuard array;
    build_array(self_play_episode_schema(), records, append_self_play_episode, array, true);
    ArrowArrayMove(&array.value, out);
}

void* search_states_arrow(
    void* state_stream,
    const std::uint64_t* coordinates,
    const std::size_t coordinate_count,
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const ActorSource& actor,
    const std::string& runtime_library_path,
    const SearchConfig& search_config,
    const std::uint64_t execution_root,
    const std::uint16_t concurrent_roots,
    const float* const belief_weights) {
    require_fixed_state_search(search_config, concurrent_roots);
    const Catalog catalog = Catalog::load(catalog_path);
    const auto starts = decode_selected_start_states(
        state_stream, std::span<const std::uint64_t>(coordinates, coordinate_count));
    // Fixed-state targets train the leaf law.
    if (actor_policy_law(actor) != PolicyLaw::Leaf) {
        throw std::invalid_argument("fixed-state targets search with leaf-law actors only");
    }
    std::vector<std::vector<ConcealedBelief>> beliefs;
    if (belief_weights) {
        constexpr std::size_t kRoot = (kPlayerCount - 1) * kReserveSlotsPerPlayer * kCardCount;
        beliefs.resize(starts.size());
        for (std::size_t row = 0; row < starts.size(); ++row) {
            const std::uint8_t actor_seat = starts[row].state.current_player;
            for (std::size_t k = 0; k + 1 < kPlayerCount; ++k) {
                const auto seat = static_cast<std::uint8_t>((actor_seat + 1 + k) % kPlayerCount);
                for (std::uint8_t slot = 0; slot < kReserveSlotsPerPlayer; ++slot) {
                    const float* weights =
                        belief_weights + row * kRoot + (k * kReserveSlotsPerPlayer + slot) * kCardCount;
                    ConcealedBelief entry{seat, slot, {}};
                    bool any = false;
                    for (std::size_t card = 0; card < kCardCount; ++card) {
                        if (!(weights[card] >= 0.0F) || !std::isfinite(weights[card])) {
                            throw std::invalid_argument("belief weights must be finite and nonnegative");
                        }
                        entry.weight[card] = weights[card];
                        any = any || weights[card] > 0.0F;
                    }
                    if (any) beliefs[row].push_back(entry);
                }
            }
        }
    }
    const OpenedActor opened = open_actor(actor, catalog, ActorRuntime{runtime_library_path});
    const std::vector<FixedStateSearchRecord> records = search_fixed_states(
        starts, catalog, max_game_plies, search_config, *opened.evaluator, execution_root,
        concurrent_roots, beliefs);
    return record_stream(fixed_state_search_schema(), records, append_fixed_state_search);
}

}  // namespace cppsml::arrow
