from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import splendor_ai.bindings as bindings
from splendor_ai.bindings import derive64
from splendor_ai.eat.layout import (
    CANDIDATE_WIDTH,
    CARD_COUNT,
    ENTITY_COUNT,
    ENTITY_WIDTH,
    KIND_COLUMNS,
    PLAYER_COUNT,
)
from splendor_game import Catalog


CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def test_native_seed_vector() -> None:
    assert derive64(0, "setup", (0,)) == 18121471032913467554


def test_native_eat_feature_arrow_surface_is_runnable() -> None:
    from splendor_ai.bindings._cppsml import (
        _extract_eat_features_arrow,
        _generate_supervised_arrow,
    )

    max_game_plies = 1
    teacher = {
        "contract": "teacher-engine-builder-topk-minimax-v2",
        "max_depth_plies": 2,
        "root_top_k": 2,
        "opponent_top_k": 2,
        "self_continuation_top_k": 2,
        "depth2_opponent_scale": 1.0,
        "depth3_self_weight": 0.5,
        "prior_probability_floor": 1e-12,
        "output_temperature": 1.0,
    }
    _, decisions = _generate_supervised_arrow(
        str(CATALOG),
        max_game_plies,
        991,
        [
            {
                "teachers": [{"config": teacher, "index": 0}] * 2,
                "group_count": 1,
            }
        ],
        0,
        1,
        None,
        0,
    )
    features = _extract_eat_features_arrow(
        str(CATALOG), max_game_plies, decisions
    ).read_all()

    assert features.column_names == [
        "entity_tokens",
        "entity_masks",
        "candidate_action_tokens",
        "entity_reference_indices",
        "action_keys",
        "decision_context",
        "eligible_nobles",
        "unknown_cards",
    ]
    assert features.num_rows == 2
    for row in features.to_pylist():
        assert len(row["entity_tokens"]) == ENTITY_COUNT * ENTITY_WIDTH
        assert len(row["entity_masks"]) == ENTITY_COUNT
        # A fresh setup leaves 78 of the 90 cards in the deck.
        assert len(row["unknown_cards"]) == CARD_COUNT
        assert sum(row["unknown_cards"]) == 78
        assert row["decision_context"] == [1.0, 0.0]
        assert all(key.startswith("main|") for key in row["action_keys"])
        assert len(row["candidate_action_tokens"]) == len(row["action_keys"])
        assert all(len(candidate) == 9 for candidate in row["candidate_action_tokens"])
        assert len(row["entity_reference_indices"]) == len(row["action_keys"])
        assert all(
            len(reference) == 2 for reference in row["entity_reference_indices"]
        )
        assert len(row["eligible_nobles"]) == len(row["action_keys"])
        assert all(len(eligible) == 3 for eligible in row["eligible_nobles"])


_MARKET_ROW = 3
_ABSENT_MARKET_ROW = 5
_KINDLESS_MARKET_ROW = 4
_NOBLE_ROW = 15
_KINDLESS_NOBLE_ROW = 16
_ABSENT_NOBLE_ROW = 17
_TIER_ROW = 24
_CARDLIKE_TIER_ROW = 25


def _eat_flat_probe(
    references: object,
    *,
    context: tuple[float, float] = (0.0, 1.0),
    eligible: object | None = None,
) -> None:
    """The runtime library path is unloadable on purpose: a batch the native
    interface accepts only fails afterwards with RuntimeError, so ValueError
    proves the reference rules rejected the tensors themselves.
    """
    from splendor_ai.bindings._cppsml import _evaluate_eat_onnx_flat

    entities = np.zeros((1, ENTITY_COUNT, ENTITY_WIDTH), dtype=np.float32)
    masks = np.zeros((1, ENTITY_COUNT), dtype=np.uint8)
    for row, kind in (
        (_MARKET_ROW, "card"),
        (_NOBLE_ROW, "noble"),
        (_TIER_ROW, "tier"),
        (_CARDLIKE_TIER_ROW, "card"),
    ):
        masks[0, row] = 1
        entities[0, row, KIND_COLUMNS[kind]] = 1.0
    masks[0, _KINDLESS_MARKET_ROW] = 1
    masks[0, _KINDLESS_NOBLE_ROW] = 1
    candidates = np.zeros((1, 2, CANDIDATE_WIDTH), dtype=np.float32)
    action_masks = np.array([[1, 0]], dtype=np.uint8)
    eligible_nobles = (
        np.zeros((1, 2, 3), dtype=np.uint8) if eligible is None else eligible
    )
    _evaluate_eat_onnx_flat(
        "missing.onnx",
        "missing-onnxruntime-library",
        1,
        2,
        entities.reshape(-1),
        masks.reshape(-1),
        candidates.reshape(-1),
        np.ascontiguousarray(references, dtype=np.int64).reshape(-1),
        action_masks.reshape(-1),
        np.asarray(context, dtype=np.float32),
        np.ascontiguousarray(eligible_nobles, dtype=np.uint8).reshape(-1),
        np.zeros(CARD_COUNT, dtype=np.uint8),
        np.zeros(CARD_COUNT * ENTITY_WIDTH, dtype=np.float32),
    )


def test_native_eat_interface_enforces_entity_reference_rules() -> None:
    valid = [[[_MARKET_ROW, _NOBLE_ROW], [-1, -1]]]
    with pytest.raises(RuntimeError, match="ONNX Runtime"):
        _eat_flat_probe(valid)
    with pytest.raises(ValueError, match="entity_reference_indices has an invalid"):
        _eat_flat_probe([[[_MARKET_ROW, _NOBLE_ROW]]])
    rejected = (
        ([[[_MARKET_ROW, -1], [_MARKET_ROW, -1]]], "padded EAT action"),
        ([[[-1, -1], [-1, _NOBLE_ROW]]], "padded EAT action"),
        ([[[2, -1], [-1, -1]]], "invalid target reference"),
        ([[[21, -1], [-1, -1]]], "invalid target reference"),
        ([[[-1, 18], [-1, -1]]], "invalid noble reference"),
        ([[[_ABSENT_MARKET_ROW, -1], [-1, -1]]], "absent entity or one of another kind"),
        ([[[_KINDLESS_MARKET_ROW, -1], [-1, -1]]], "absent entity or one of another kind"),
        ([[[-1, _ABSENT_NOBLE_ROW], [-1, -1]]], "absent or non-noble"),
        ([[[-1, _KINDLESS_NOBLE_ROW], [-1, -1]]], "absent or non-noble"),
        # A tier-summary target must carry the tier kind; a card row there is rejected.
        ([[[_CARDLIKE_TIER_ROW, -1], [-1, -1]]], "another kind"),
    )
    for references, message in rejected:
        with pytest.raises(ValueError, match=message):
            _eat_flat_probe(references)


def test_native_eat_interface_routes_nobles_by_phase() -> None:
    """MAIN routes an eligible set of present nobles; CLEANUP names one noble."""
    eligible = np.zeros((1, 2, 3), dtype=np.uint8)
    eligible[0, 0, 0] = 1
    with pytest.raises(RuntimeError, match="ONNX Runtime"):
        _eat_flat_probe([[[_MARKET_ROW, -1], [-1, -1]]], context=(1.0, 0.0), eligible=eligible)
    # A blind reservation targets a tier summary row of the tier kind.
    with pytest.raises(RuntimeError, match="ONNX Runtime"):
        _eat_flat_probe([[[_TIER_ROW, -1], [-1, -1]]], context=(1.0, 0.0), eligible=eligible)
    absent = eligible.copy()
    absent[0, 0, _ABSENT_NOBLE_ROW - _NOBLE_ROW] = 1
    padded = np.zeros((1, 2, 3), dtype=np.uint8)
    padded[0, 1, 0] = 1
    rejected = (
        ({"context": (1.0, 0.0)}, [[[_MARKET_ROW, _NOBLE_ROW], [-1, -1]]], "noble routing"),
        ({"eligible": eligible}, [[[_MARKET_ROW, -1], [-1, -1]]], "noble routing"),
        ({"context": (1.0, 0.0), "eligible": absent}, [[[-1, -1], [-1, -1]]], "absent"),
        ({"context": (1.0, 0.0), "eligible": padded}, [[[-1, -1], [-1, -1]]], "padded"),
        ({"context": (1.0, 1.0)}, [[[-1, -1], [-1, -1]]], "phase one-hot"),
    )
    for options, references, message in rejected:
        with pytest.raises(ValueError, match=message):
            _eat_flat_probe(references, **options)


def test_privileged_features_identify_the_other_seats_concealed_reserve() -> None:
    """A critic row names the card the actor cannot see; the actor row does not."""
    import json
    import random

    from splendor_ai.bindings._cppsml import AnalysisEpisode
    from splendor_ai.eat.layout import (
        CONCEALED_COLUMN,
        DECK_COUNT_COLUMN,
        POOL_SIZE_COLUMN,
        RESERVE_ROW_BASE,
        RESERVE_SLOTS_PER_PLAYER,
        SEAT_COLUMN_BASE,
        TIER_ROW_BASE,
    )

    episode = AnalysisEpisode(Catalog(CATALOG), PLAYER_COUNT, 120, 7, 8)
    chooser = random.Random(7)
    # Let the first seat reserve blind once, then reach the other seat's next decision.
    while True:
        assert not episode.is_terminal()
        keys = episode.choices()
        blind = [key for key in keys if "|reserve_blind|" in key]
        if episode.current_player() == 0 and blind:
            episode.select(blind[0])
            break
        episode.select(chooser.choice(keys))
    while episode.current_player() != 1:
        episode.select(chooser.choice(episode.choices()))
    board = json.loads(episode.observe(1))
    concealed = [
        reserve for reserve in board["players"][0]["reserves"] if reserve["concealed"]
    ]
    assert concealed and concealed[0]["card_id"] is None

    seen = episode.features()
    privileged = episode.privileged_features()
    # The opponent (relative seat 1) reserve rows: the actor's view carries no attributes
    # beyond tier and ownership, the privileged view the card itself.
    rows = slice(
        RESERVE_ROW_BASE + RESERVE_SLOTS_PER_PLAYER,
        RESERVE_ROW_BASE + 2 * RESERVE_SLOTS_PER_PLAYER,
    )
    seen_rows = seen["entity_tokens"][rows][seen["entity_masks"][rows]]
    privileged_rows = privileged["entity_tokens"][rows][privileged["entity_masks"][rows]]
    assert len(seen_rows) == len(privileged_rows) == len(board["players"][0]["reserves"])
    hidden = seen_rows[:, CONCEALED_COLUMN] > 0.5
    assert hidden.any()
    assert (privileged_rows[:, CONCEALED_COLUMN] == seen_rows[:, CONCEALED_COLUMN]).all()
    assert (privileged_rows[:, SEAT_COLUMN_BASE + 1] == 1.0).all()
    assert not np.array_equal(seen_rows[hidden], privileged_rows[hidden])
    # The identified card leaves the pool: fewer unknown cards, and the tier summary's
    # pool size equals its deck count only under the privileged view.
    assert privileged["unknown_cards"].sum() == seen["unknown_cards"].sum() - hidden.sum()
    assert (privileged["unknown_cards"] <= seen["unknown_cards"]).all()
    tiers = privileged["entity_tokens"][TIER_ROW_BASE : TIER_ROW_BASE + 3]
    assert (tiers[:, POOL_SIZE_COLUMN] == tiers[:, DECK_COUNT_COLUMN]).all()
    seen_tiers = seen["entity_tokens"][TIER_ROW_BASE : TIER_ROW_BASE + 3]
    assert (seen_tiers[:, POOL_SIZE_COLUMN] > seen_tiers[:, DECK_COUNT_COLUMN]).any()
    # The decision itself is unchanged.
    for name in ("candidate_action_tokens", "entity_reference_indices", "eligible_nobles",
                 "decision_context", "entity_masks"):
        assert np.array_equal(privileged[name], seen[name]), name


def test_a_native_extension_missing_a_contract_names_the_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale = SimpleNamespace()
    monkeypatch.setattr(bindings, "_native", stale)

    with pytest.raises(ImportError, match="build_ext"):
        bindings.EAT_FEATURE_CONTRACT
