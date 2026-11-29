"""Native-owned EAT feature layout and WDL semantics, independent of the network."""

from splendor_ai import bindings

EAT_INPUT_CONTRACT = bindings.EAT_FEATURE_CONTRACT
EAT_ONNX_INTERFACE = bindings.EAT_ONNX_INTERFACE_CONTRACT
WDL_CLASS_ORDER = ("loss", "draw", "win")
# The acting seat's utility of each WDL class: a distribution's value is p(win) - p(loss).
WDL_UTILITY = (-1.0, 0.0, 1.0)
_LAYOUT = dict(bindings.EAT_LAYOUT)
PLAYER_COUNT = _LAYOUT["player_count"]
TIER_COUNT = _LAYOUT["tier_count"]
RESERVE_SLOTS_PER_PLAYER = _LAYOUT["reserve_slots_per_player"]
VISIBLE_NOBLE_COUNT = _LAYOUT["visible_noble_count"]
# Entity rows: bank, the seats from the actor in cyclic order, the market, the nobles,
# each seat's reserves (actor's first), then the tier summaries: the encoded state. The
# actor's unknown pool is card-id membership (`unknown_cards`) over the pool table
# (`pool_card_tokens`, each catalog card's row, the same in every decision); the pooled
# composition of a tier's unknown cards is added to that tier's summary row.
PLAYER_ROW_BASE = _LAYOUT["player_row_base"]
NOBLE_ROW_BASE = _LAYOUT["noble_row_base"]
RESERVE_ROW_BASE = _LAYOUT["reserve_row_base"]
TIER_ROW_BASE = _LAYOUT["tier_row_base"]
ENTITY_COUNT = _LAYOUT["entity_count"]
CARD_COUNT = _LAYOUT["card_count"]
ENTITY_WIDTH = _LAYOUT["entity_width"]
ENTITY_KINDS = bindings.EAT_ENTITY_KINDS
CARD_ZONES = bindings.EAT_CARD_ZONES
ENTITY_COLUMN_BASES = bindings.EAT_ENTITY_COLUMNS
_COLUMN_BASES = dict(ENTITY_COLUMN_BASES)
# Candidate rows: the effect one-hot `[buy, reserve, resource_only]`, then the net
# token movement.
CANDIDATE_WIDTH = _LAYOUT["candidate_width"]
CANDIDATE_REFERENCE_WIDTH = _LAYOUT["reference_width"]
TARGET_REFERENCE_COLUMN = _LAYOUT["target_reference"]
NOBLE_REFERENCE_COLUMN = _LAYOUT["noble_reference"]
# Per reference column: the entity-row ranges `[first, end)` it may name, with the kind a
# row there carries.
CANDIDATE_REFERENCE_RANGES = tuple(
    tuple(
        ((first, last), kind)
        for owner, first, last, kind in bindings.EAT_REFERENCE_RANGES
        if owner == column
    )
    for column in range(CANDIDATE_REFERENCE_WIDTH)
)
# Per reference column: the contiguous state-row span `[low, end)` covering its ranges; a
# reference value is an absolute entity row, so the span's first row is what zero names.
CANDIDATE_REFERENCE_SPANS = tuple(
    (min(first for (first, _), _ in ranges), max(end for (_, end), _ in ranges))
    for ranges in CANDIDATE_REFERENCE_RANGES
)
# The staged decision phase one-hot `[main, cleanup]`.
DECISION_CONTEXT_WIDTH = _LAYOUT["decision_context_width"]
KIND_COLUMNS = {
    kind: _COLUMN_BASES["kind"] + ordinal for ordinal, kind in enumerate(ENTITY_KINDS)
}
ZONE_COLUMNS = {
    zone: _COLUMN_BASES["zone"] + ordinal for ordinal, zone in enumerate(CARD_ZONES)
}
SEAT_COLUMN_BASE = _COLUMN_BASES["seat"]
CARD_KIND_COLUMN = KIND_COLUMNS["card"]
UNKNOWN_ZONE_COLUMN = ZONE_COLUMNS["unknown"]
CONCEALED_COLUMN = _COLUMN_BASES["concealed"]
TIER_COLUMN_BASE = _COLUMN_BASES["tier"]
POOL_SIZE_COLUMN = _COLUMN_BASES["pool_size"]
DECK_COUNT_COLUMN = _COLUMN_BASES["deck_count"]
PLAYER_KIND_COLUMN = KIND_COLUMNS["player"]
# The acting seat is relative seat 0.
ACTOR_SEAT_COLUMN = SEAT_COLUMN_BASE
BANK_ROW = _LAYOUT["bank_row"]
MARKET_ROW_BASE = _LAYOUT["market_row_base"]


__all__ = [
    "ACTOR_SEAT_COLUMN",
    "BANK_ROW",
    "CANDIDATE_REFERENCE_RANGES",
    "CANDIDATE_REFERENCE_SPANS",
    "CANDIDATE_REFERENCE_WIDTH",
    "CANDIDATE_WIDTH",
    "CARD_COUNT",
    "CARD_KIND_COLUMN",
    "CARD_ZONES",
    "CONCEALED_COLUMN",
    "DECISION_CONTEXT_WIDTH",
    "DECK_COUNT_COLUMN",
    "EAT_INPUT_CONTRACT",
    "EAT_ONNX_INTERFACE",
    "ENTITY_COLUMN_BASES",
    "ENTITY_COUNT",
    "ENTITY_KINDS",
    "ENTITY_WIDTH",
    "KIND_COLUMNS",
    "MARKET_ROW_BASE",
    "NOBLE_REFERENCE_COLUMN",
    "NOBLE_ROW_BASE",
    "PLAYER_COUNT",
    "PLAYER_KIND_COLUMN",
    "PLAYER_ROW_BASE",
    "POOL_SIZE_COLUMN",
    "RESERVE_ROW_BASE",
    "RESERVE_SLOTS_PER_PLAYER",
    "SEAT_COLUMN_BASE",
    "TARGET_REFERENCE_COLUMN",
    "TIER_COLUMN_BASE",
    "TIER_COUNT",
    "TIER_ROW_BASE",
    "UNKNOWN_ZONE_COLUMN",
    "VISIBLE_NOBLE_COUNT",
    "WDL_CLASS_ORDER",
    "WDL_UTILITY",
    "ZONE_COLUMNS",
]
