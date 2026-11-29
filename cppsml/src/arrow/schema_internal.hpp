#pragma once

#include "nanoarrow/nanoarrow.h"

#include <string_view>

namespace cppsml::arrow_internal {

void check(int code, std::string_view operation);
void configure_episode_schema(ArrowSchema* schema);
void configure_self_play_episode_schema(ArrowSchema* schema);
void configure_decision_schema(ArrowSchema* schema);
void configure_self_play_decision_schema(ArrowSchema* schema);
void configure_fixed_state_search_schema(ArrowSchema* schema);
void configure_start_state_schema(ArrowSchema* schema);
// One sampled start state's rollout ancestry, aligned with its emitted start coordinate.
void configure_sampled_provenance_schema(ArrowSchema* schema);
void configure_eat_feature_schema(ArrowSchema* schema);
// One record per NNUE table row: what the row means (`NnueRowInfo`) and, for a row that
// names a card, the card's tier, bonus colour and prestige.
void configure_nnue_row_table_schema(ArrowSchema* schema);
// `frames`: per decision, each frame's active NNUE rows.
void configure_nnue_frames_schema(ArrowSchema* schema);
// `share`: per decision, each frame's expected win share.
void configure_nnue_share_schema(ArrowSchema* schema);
// One record per NNUE choice identity row (`NnueChoiceRowInfo`).
void configure_nnue_choice_row_table_schema(ArrowSchema* schema);
// `frames` as above, `choices`: per decision, each legal choice's signed choice rows, and
// `action_keys`: their keys.
void configure_nnue_choice_rows_schema(ArrowSchema* schema);
// `logits`: per decision, each legal choice's policy logit.
void configure_nnue_logits_schema(ArrowSchema* schema);
bool schema_equal(const ArrowSchema& left, const ArrowSchema& right) noexcept;

// Appends one list element whose items are `values`.
template <typename Range>
void append_unsigned_list(ArrowArray* array, const Range& values) {
    for (const auto value : values) {
        check(ArrowArrayAppendUInt(array->children[0], value), "append list integer");
    }
    check(ArrowArrayFinishElement(array), "finish integer list");
}

}  // namespace cppsml::arrow_internal
