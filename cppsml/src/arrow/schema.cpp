#include "schema_internal.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace cppsml::arrow_internal {
namespace {

void set_nonnullable(ArrowSchema* schema) {
    schema->flags &= ~ARROW_FLAG_NULLABLE;
}

void set_field(
    ArrowSchema* schema,
    const char* name,
    const ArrowType type,
    const bool nullable = false) {
    check(ArrowSchemaSetType(schema, type), "ArrowSchemaSetType");
    check(ArrowSchemaSetName(schema, name), "ArrowSchemaSetName");
    if (!nullable) set_nonnullable(schema);
}

void set_struct(ArrowSchema* schema, const char* name, const std::int64_t child_count) {
    check(ArrowSchemaSetTypeStruct(schema, child_count), "ArrowSchemaSetTypeStruct");
    check(ArrowSchemaSetName(schema, name), "ArrowSchemaSetName");
    set_nonnullable(schema);
}

void set_list(
    ArrowSchema* schema,
    const char* name,
    const ArrowType element_type,
    const bool element_nullable = false) {
    set_field(schema, name, NANOARROW_TYPE_LIST);
    set_field(schema->children[0], "item", element_type, element_nullable);
}

// One reserve slot: vacant (null), or a card by tier whose identity is null exactly when
// the observer cannot see it. `concealed` marks a blind reservation not yet public.
void configure_reserve_schema(ArrowSchema* schema) {
    check(ArrowSchemaSetTypeStruct(schema, 3), "ArrowSchemaSetTypeStruct");
    check(ArrowSchemaSetName(schema, "item"), "ArrowSchemaSetName");
    set_field(schema->children[0], "tier", NANOARROW_TYPE_UINT8);
    set_field(schema->children[1], "card_id", NANOARROW_TYPE_UINT16, true);
    set_field(schema->children[2], "concealed", NANOARROW_TYPE_BOOL);
}

void configure_player_schema(ArrowSchema* schema) {
    set_struct(schema, "item", 6);
    set_list(schema->children[0], "tokens", NANOARROW_TYPE_UINT8);
    set_list(schema->children[1], "bonuses", NANOARROW_TYPE_UINT8);
    set_field(schema->children[2], "prestige", NANOARROW_TYPE_UINT16);
    set_field(schema->children[3], "purchased_cards", NANOARROW_TYPE_UINT8);
    set_field(schema->children[4], "noble_count", NANOARROW_TYPE_UINT8);
    set_field(schema->children[5], "reserves", NANOARROW_TYPE_LIST);
    configure_reserve_schema(schema->children[5]->children[0]);
}

// `sml-decision-state-2p-v2`: a state with the knowledge it carries. A decision row stores the
// acting seat's observation; a start state stores the complete world.
void configure_state_schema(ArrowSchema* schema, const char* name) {
    set_struct(schema, name, 10);
    set_field(schema->children[0], "current_player", NANOARROW_TYPE_UINT8);
    set_field(schema->children[1], "starting_player", NANOARROW_TYPE_UINT8);
    set_field(schema->children[2], "game_ply", NANOARROW_TYPE_UINT32);
    set_field(schema->children[3], "endgame_triggered", NANOARROW_TYPE_BOOL);
    set_field(schema->children[4], "endgame_trigger_player", NANOARROW_TYPE_UINT8, true);
    set_field(schema->children[5], "players", NANOARROW_TYPE_LIST);
    configure_player_schema(schema->children[5]->children[0]);
    set_list(schema->children[6], "bank_tokens", NANOARROW_TYPE_UINT8);
    set_list(schema->children[7], "market_card_ids", NANOARROW_TYPE_UINT16, true);
    set_list(schema->children[8], "unknown_card_ids", NANOARROW_TYPE_UINT16);
    set_list(schema->children[9], "noble_ids", NANOARROW_TYPE_UINT16, true);
}

bool strings_equal(const char* left, const char* right) noexcept {
    if (!left || !right) {
        const char* present = left ? left : right;
        return !present || present[0] == '\0';
    }
    return std::strcmp(left, right) == 0;
}

bool schema_equal_impl(
    const ArrowSchema& left,
    const ArrowSchema& right,
    const bool compare_name) noexcept {
    if (!strings_equal(left.format, right.format)
        || (compare_name && !strings_equal(left.name, right.name))
        || left.flags != right.flags
        || left.n_children != right.n_children
        || static_cast<bool>(left.dictionary) != static_cast<bool>(right.dictionary)) {
        return false;
    }
    const bool list_children = strings_equal(left.format, "+l")
        || strings_equal(left.format, "+L");
    for (std::int64_t index = 0; index < left.n_children; ++index) {
        if (!schema_equal_impl(
                *left.children[index], *right.children[index], !list_children)) {
            return false;
        }
    }
    if (left.dictionary
        && !schema_equal_impl(*left.dictionary, *right.dictionary, true)) {
        return false;
    }
    return true;
}

void configure_common_episode_schema(
    ArrowSchema* schema,
    const std::int64_t child_count) {
    set_struct(schema, "", child_count);
    set_field(schema->children[0], "group_id", NANOARROW_TYPE_UINT64);
    set_field(schema->children[1], "orientation", NANOARROW_TYPE_UINT8);
    set_field(schema->children[2], "start_coordinate", NANOARROW_TYPE_UINT64);
    set_field(schema->children[3], "episode_seed", NANOARROW_TYPE_UINT64);
    set_field(schema->children[4], "decision_count", NANOARROW_TYPE_UINT32);
    set_field(schema->children[5], "terminal_reason", NANOARROW_TYPE_UINT8);
    set_field(schema->children[6], "winner_seat", NANOARROW_TYPE_UINT8, true);
    set_list(schema->children[7], "final_prestige", NANOARROW_TYPE_UINT16);
    set_list(schema->children[8], "purchased_cards", NANOARROW_TYPE_UINT8);
}

// One staged decision: the acting seat's observation of its state, its target over its
// legal choices in key order, and its phase, `0` MAIN, `1` CLEANUP.
void configure_decision_prefix(
    ArrowSchema* schema,
    const std::int64_t child_count,
    const ArrowType policy_target_type = NANOARROW_TYPE_FLOAT) {
    set_struct(schema, "", child_count);
    set_field(schema->children[0], "group_id", NANOARROW_TYPE_UINT64);
    set_field(schema->children[1], "orientation", NANOARROW_TYPE_UINT8);
    set_field(schema->children[2], "decision_ordinal", NANOARROW_TYPE_UINT32);
    configure_state_schema(schema->children[3], "observation");
    set_field(schema->children[4], "candidate_count", NANOARROW_TYPE_UINT16);
    set_field(schema->children[5], "selected_action_key", NANOARROW_TYPE_STRING);
    set_list(schema->children[6], "policy_target", policy_target_type);
    set_field(schema->children[7], "decision_phase", NANOARROW_TYPE_UINT8);
}

}  // namespace

void check(const int code, const std::string_view operation) {
    if (code != NANOARROW_OK) {
        throw std::runtime_error(std::string(operation) + " failed with errno "
                                 + std::to_string(code));
    }
}

void configure_episode_schema(ArrowSchema* schema) {
    configure_common_episode_schema(schema, 10);
    set_list(schema->children[9], "seat_teacher_indices", NANOARROW_TYPE_UINT16);
}

void configure_self_play_episode_schema(ArrowSchema* schema) {
    configure_common_episode_schema(schema, 11);
    set_field(schema->children[9], "start_game_ply", NANOARROW_TYPE_UINT32);
    set_field(schema->children[10], "turn_count", NANOARROW_TYPE_UINT32);
}

void configure_decision_schema(ArrowSchema* schema) {
    configure_decision_prefix(schema, 8);
}

namespace {
void configure_self_play_decision_fields(
    ArrowSchema* schema,
    const std::int64_t child_count,
    const ArrowType policy_target_type = NANOARROW_TYPE_FLOAT) {
    configure_decision_prefix(schema, child_count, policy_target_type);
    set_list(schema->children[8], "visit_counts", NANOARROW_TYPE_UINT64);
    set_list(schema->children[9], "noise_visit_counts", NANOARROW_TYPE_UINT64);
    set_field(schema->children[10], "root_visit_total", NANOARROW_TYPE_UINT64);
    set_field(schema->children[11], "noise_visit_total", NANOARROW_TYPE_UINT64);
    set_field(schema->children[12], "root_value", NANOARROW_TYPE_FLOAT);
    set_field(schema->children[13], "completed_simulations", NANOARROW_TYPE_UINT32);
    set_list(schema->children[14], "candidate_keys", NANOARROW_TYPE_STRING);
    // The evaluator's choice-aligned root priors before noise, and the model simulations
    // the invocation ran: the blind-reserve diagnostics stored targets cannot recover.
    set_list(schema->children[15], "root_priors", NANOARROW_TYPE_FLOAT);
    set_field(schema->children[16], "model_simulations", NANOARROW_TYPE_UINT32);
}
}  // namespace

void configure_self_play_decision_schema(ArrowSchema* schema) {
    configure_self_play_decision_fields(schema, 22);
    set_field(schema->children[17], "turn_ordinal", NANOARROW_TYPE_UINT32);
    // The turn's scheduled playout-cap class, the root's exact resolution, and the
    // evaluator's root value, which a trajectory consumer reads beside the search value.
    set_field(schema->children[18], "full_search", NANOARROW_TYPE_BOOL);
    set_field(schema->children[19], "root_resolved", NANOARROW_TYPE_BOOL);
    set_field(schema->children[20], "root_evaluator_value", NANOARROW_TYPE_FLOAT);
    // Each choice's mean backed-up value, null where unvisited: with the visits, the
    // statistics improvement targets are computed from.
    set_list(schema->children[21], "mean_action_values", NANOARROW_TYPE_DOUBLE, true);
}

void configure_fixed_state_search_schema(ArrowSchema* schema) {
    configure_self_play_decision_fields(schema, 22, NANOARROW_TYPE_DOUBLE);
    set_list(schema->children[17], "mean_action_values", NANOARROW_TYPE_DOUBLE, true);
    set_field(schema->children[18], "root_evaluator_value", NANOARROW_TYPE_FLOAT);
    // Each candidate's place in the root decision's action tree (`action_tree`).
    set_list(schema->children[19], "tree_family", NANOARROW_TYPE_UINT8);
    set_list(schema->children[20], "tree_intent", NANOARROW_TYPE_UINT16);
    set_list(schema->children[21], "null_take", NANOARROW_TYPE_BOOL);
}

void configure_start_state_schema(ArrowSchema* schema) {
    set_struct(schema, "", 2);
    set_field(schema->children[0], "start_coordinate", NANOARROW_TYPE_UINT64);
    configure_state_schema(schema->children[1], "state");
}

void configure_sampled_provenance_schema(ArrowSchema* schema) {
    set_struct(schema, "", 10);
    set_field(schema->children[0], "start_coordinate", NANOARROW_TYPE_UINT64);
    set_field(schema->children[1], "trajectory", NANOARROW_TYPE_UINT64);
    set_field(schema->children[2], "source_start_coordinate", NANOARROW_TYPE_UINT64);
    set_field(schema->children[3], "stratum", NANOARROW_TYPE_UINT32);
    set_field(schema->children[4], "seat0_behavior", NANOARROW_TYPE_UINT32);
    set_field(schema->children[5], "seat1_behavior", NANOARROW_TYPE_UINT32);
    set_field(schema->children[6], "seat0_uniform_mix", NANOARROW_TYPE_DOUBLE);
    set_field(schema->children[7], "seat1_uniform_mix", NANOARROW_TYPE_DOUBLE);
    set_field(schema->children[8], "rollout_plies", NANOARROW_TYPE_UINT32);
    set_field(schema->children[9], "candidate_count", NANOARROW_TYPE_UINT16);
}

void configure_eat_feature_schema(ArrowSchema* schema) {
    set_struct(schema, "", 8);
    set_list(schema->children[0], "entity_tokens", NANOARROW_TYPE_FLOAT);
    set_list(schema->children[1], "entity_masks", NANOARROW_TYPE_BOOL);
    set_field(schema->children[2], "candidate_action_tokens", NANOARROW_TYPE_LIST);
    set_list(schema->children[2]->children[0], "item", NANOARROW_TYPE_FLOAT);
    set_field(schema->children[3], "entity_reference_indices", NANOARROW_TYPE_LIST);
    set_list(schema->children[3]->children[0], "item", NANOARROW_TYPE_INT64);
    set_list(schema->children[4], "action_keys", NANOARROW_TYPE_STRING);
    set_list(schema->children[5], "decision_context", NANOARROW_TYPE_FLOAT);
    set_field(schema->children[6], "eligible_nobles", NANOARROW_TYPE_LIST);
    set_list(schema->children[6]->children[0], "item", NANOARROW_TYPE_BOOL);
    set_list(schema->children[7], "unknown_cards", NANOARROW_TYPE_BOOL);
}

void configure_nnue_row_table_schema(ArrowSchema* schema) {
    set_struct(schema, "", 16);
    set_field(schema->children[0], "family", NANOARROW_TYPE_STRING);
    set_field(schema->children[1], "variable", NANOARROW_TYPE_UINT8);
    set_field(schema->children[2], "seat_offset", NANOARROW_TYPE_INT8);
    set_field(schema->children[3], "zone", NANOARROW_TYPE_INT8);
    set_field(schema->children[4], "color", NANOARROW_TYPE_INT8);
    set_field(schema->children[5], "tier", NANOARROW_TYPE_INT8);
    set_field(schema->children[6], "card", NANOARROW_TYPE_INT16);
    set_field(schema->children[7], "noble", NANOARROW_TYPE_INT16);
    set_field(schema->children[8], "value", NANOARROW_TYPE_INT16);
    set_field(schema->children[9], "ordered", NANOARROW_TYPE_BOOL);
    set_field(schema->children[10], "group", NANOARROW_TYPE_UINT32);
    set_field(schema->children[11], "pool", NANOARROW_TYPE_UINT32);
    set_field(schema->children[12], "pool_capacity", NANOARROW_TYPE_UINT16);
    set_field(schema->children[13], "card_tier", NANOARROW_TYPE_INT8);
    set_field(schema->children[14], "card_bonus", NANOARROW_TYPE_INT8);
    set_field(schema->children[15], "card_prestige", NANOARROW_TYPE_INT8);
}

void configure_nnue_frames_schema(ArrowSchema* schema) {
    set_struct(schema, "", 1);
    set_field(schema->children[0], "frames", NANOARROW_TYPE_LIST);
    set_list(schema->children[0]->children[0], "item", NANOARROW_TYPE_UINT16);
}

void configure_nnue_share_schema(ArrowSchema* schema) {
    set_struct(schema, "", 1);
    set_list(schema->children[0], "share", NANOARROW_TYPE_FLOAT);
}

void configure_nnue_choice_row_table_schema(ArrowSchema* schema) {
    set_struct(schema, "", 8);
    set_field(schema->children[0], "family", NANOARROW_TYPE_STRING);
    set_field(schema->children[1], "variable", NANOARROW_TYPE_UINT8);
    set_field(schema->children[2], "color", NANOARROW_TYPE_INT8);
    set_field(schema->children[3], "tier", NANOARROW_TYPE_INT8);
    set_field(schema->children[4], "noble", NANOARROW_TYPE_INT16);
    set_field(schema->children[5], "value", NANOARROW_TYPE_INT16);
    set_field(schema->children[6], "ordered", NANOARROW_TYPE_BOOL);
    set_field(schema->children[7], "group", NANOARROW_TYPE_UINT32);
}

void configure_nnue_choice_rows_schema(ArrowSchema* schema) {
    set_struct(schema, "", 3);
    set_field(schema->children[0], "frames", NANOARROW_TYPE_LIST);
    set_list(schema->children[0]->children[0], "item", NANOARROW_TYPE_UINT16);
    set_field(schema->children[1], "choices", NANOARROW_TYPE_LIST);
    set_list(schema->children[1]->children[0], "item", NANOARROW_TYPE_INT32);
    set_list(schema->children[2], "action_keys", NANOARROW_TYPE_STRING);
}

void configure_nnue_logits_schema(ArrowSchema* schema) {
    set_struct(schema, "", 1);
    set_list(schema->children[0], "logits", NANOARROW_TYPE_FLOAT);
}

bool schema_equal(const ArrowSchema& left, const ArrowSchema& right) noexcept {
    return schema_equal_impl(left, right, true);
}

}  // namespace cppsml::arrow_internal
