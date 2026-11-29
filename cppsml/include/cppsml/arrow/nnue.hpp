#pragma once

#include <cstdint>
#include <string>

// The NNUE-form evaluator's bulk surfaces (docs/specs/nnue.md#boundaries): Arrow C streams
// in and out, no per-row host objects. Weight files are written by the NNUE family
// (`write_nnue_weights`, `write_nnue_policy_weights`).
namespace cppsml::arrow {

std::string nnue_row_contract();
std::string nnue_value_contract();

// One record per table row of the layout holding `seat_offsets` seat offsets, in row
// order: the fields of `NnueRowInfo`, its family by name, and for a row that names a card
// the card's tier, bonus colour and prestige in the catalog at `catalog_path` (-1 for
// every other row). A trainer shares parameters between rows from this table alone.
void* nnue_row_table_arrow(std::uint8_t seat_offsets, const std::string& catalog_path);

// Per decision of the stream, `frames`: one list of active table rows per seated seat, in
// frame order. Decisions are the acting seat's own observations.
void* extract_nnue_rows_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    std::uint8_t seat_offsets);

// Per decision of the stream, `share`: each frame's expected win share under the integer
// weights at `weights_path`.
void* evaluate_nnue_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const std::string& weights_path);

std::string nnue_choice_row_contract();

// One record per identity row of the choice layout (`NnueChoiceRowInfo`), in row order
// from the layout's identity base.
void* nnue_choice_row_table_arrow(std::uint8_t seat_offsets);

// Per decision of the stream, `frames` as `extract_nnue_rows_arrow`, `choices`: one list
// per legal choice, in the engine's choice order, of its signed choice rows
// (docs/specs/nnue.md#choice-rows), and `action_keys`: those choices' keys in that order.
void* extract_nnue_choice_rows_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    std::uint8_t seat_offsets);

std::string nnue_policy_contract();
// Per decision of the stream, `logits`: one per legal choice, in the engine's choice order,
// under the integer policy weights at `weights_path`.
void* evaluate_nnue_policy_arrow(
    void* decision_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    const std::string& weights_path);

}  // namespace cppsml::arrow
