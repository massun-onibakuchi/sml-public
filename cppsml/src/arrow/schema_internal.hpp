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
// sml-fork-source-v1: per episode rows contiguous, decision order.
void configure_fork_source_schema(ArrowSchema* schema);
// Aligned with emitted start coordinate.
void configure_sampled_provenance_schema(ArrowSchema* schema);
void configure_eat_feature_schema(ArrowSchema* schema);
void configure_nnue_row_table_schema(ArrowSchema* schema);
void configure_nnue_frames_schema(ArrowSchema* schema);
void configure_nnue_share_schema(ArrowSchema* schema);
void configure_nnue_choice_row_table_schema(ArrowSchema* schema);
void configure_nnue_choice_rows_schema(ArrowSchema* schema);
void configure_nnue_logits_schema(ArrowSchema* schema);
bool schema_equal(const ArrowSchema& left, const ArrowSchema& right) noexcept;

template <typename Range>
void append_unsigned_list(ArrowArray* array, const Range& values) {
    for (const auto value : values) {
        check(ArrowArrayAppendUInt(array->children[0], value), "append list integer");
    }
    check(ArrowArrayFinishElement(array), "finish integer list");
}

}  // namespace cppsml::arrow_internal
