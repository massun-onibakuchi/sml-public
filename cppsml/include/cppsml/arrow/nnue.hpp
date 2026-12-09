#pragma once

#include <cstdint>
#include <string>

// Bulk NNUE surfaces (docs/specs/nnue.md#boundaries): Arrow C streams, no per-row host objects.
namespace cppsml::arrow {

// Row order: `NnueRowInfo` fields, family name, and card tier/bonus colour/prestige (-1 for
// non-card rows). Sufficient for trainer parameter sharing.
void* nnue_row_table_arrow(std::uint8_t seat_offsets, const std::string& catalog_path);

// `frames`: active rows per seat, frame order. Decisions are actor observations.
void* extract_nnue_rows_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    std::uint8_t seat_offsets);

// `share` per frame.
void* evaluate_nnue_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const std::string& weights_path);

// Row order from the identity base.
void* nnue_choice_row_table_arrow(std::uint8_t seat_offsets);

// `choices`: signed choice rows per legal choice, engine order; `action_keys` aligned.
void* extract_nnue_choice_rows_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    std::uint8_t seat_offsets);

// `logits` per legal choice, engine order.
void* evaluate_nnue_policy_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const std::string& weights_path);

}  // namespace cppsml::arrow
