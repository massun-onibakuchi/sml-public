from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from splendor_ai.eat.model import EatPolicyValueModel, EatTensorBatch, build_eat_model, load_eat_checkpoint, save_eat_checkpoint
from splendor_ai.eat.config import EAT_MODEL_CONTRACT, REFERENCE_ARCHITECTURE, resolve_eat_model_config
from splendor_ai.eat.layout import (
    CANDIDATE_REFERENCE_WIDTH,
    CANDIDATE_WIDTH,
    CARD_COUNT,
    CONCEALED_COLUMN,
    DECISION_CONTEXT_WIDTH,
    DECK_COUNT_COLUMN,
    ENTITY_COUNT,
    ENTITY_WIDTH,
    KIND_COLUMNS,
    PLAYER_COUNT,
    POOL_SIZE_COLUMN,
    SEAT_COLUMN_BASE,
    TIER_COLUMN_BASE,
    TIER_COUNT,
    TIER_ROW_BASE,
    ZONE_COLUMNS,
)
from tests.helpers import ARCHITECTURE_VARIANTS

SMALL_CONFIG = {
    "contract": EAT_MODEL_CONTRACT,
    "width": 32,
    "state_layers": 2,
    "attention_heads": 4,
    "feed_forward_width": 64,
    "dropout": 0.0,
}
ARCHITECTURES = {"reference": None, **ARCHITECTURE_VARIANTS}
# Variant modules start inert (zero bias tables and output projections).
_INERT_VARIANT_PARAMETERS = ("variants.",)
MARKET_ROWS = range(3, 15)
NOBLE_ROWS = range(15, 18)
ACTOR_RESERVE_ROWS = range(18, 21)
OPPONENT_RESERVE_ROWS = range(21, 24)
TIER_ROWS = range(24, 27)
DECK_TIER_SIZES = (40, 30, 20)
TIER_CARDS = tuple(
    range(sum(DECK_TIER_SIZES[:tier]), sum(DECK_TIER_SIZES[: tier + 1]))
    for tier in range(TIER_COUNT)
)
REFERENCES = ((3, 15), (18, -1), (-1, -1), (14, 17))
MAIN_ELIGIBLE = (
    (True, False, False),
    (False, False, False),
    (True, True, False),
    (False, True, True),
)


def _pool_table() -> Tensor:
    """A tier's cards share one token: pooling fewer changes only the count."""
    table = torch.zeros((CARD_COUNT, ENTITY_WIDTH))
    table[:, KIND_COLUMNS["card"]] = 1.0
    table[:, ZONE_COLUMNS["unknown"]] = 1.0
    for tier, cards in enumerate(TIER_CARDS):
        table[cards.start : cards.stop, TIER_COLUMN_BASE + tier] = 1.0
        table[cards.start : cards.stop, ENTITY_WIDTH - 1] = 0.25 * (tier + 1)
    return table


def _entity_rows(
    seed: int, deck_counts: tuple[int, int, int] = DECK_TIER_SIZES
) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.rand((ENTITY_COUNT, ENTITY_WIDTH), generator=generator)
    tokens[:, KIND_COLUMNS["bank"] : KIND_COLUMNS["tier"] + 1] = 0.0
    tokens[:, ZONE_COLUMNS["market"] : ZONE_COLUMNS["unknown"] + 1] = 0.0
    tokens[:, TIER_COLUMN_BASE : TIER_COLUMN_BASE + TIER_COUNT] = 0.0
    tokens[:, SEAT_COLUMN_BASE : SEAT_COLUMN_BASE + 2] = 0.0
    tokens[0, KIND_COLUMNS["bank"]] = 1.0
    tokens[1:3, KIND_COLUMNS["player"]] = 1.0
    # Row 1 is the actor.
    tokens[1, SEAT_COLUMN_BASE] = 1.0
    tokens[2, SEAT_COLUMN_BASE + 1] = 1.0
    tokens[NOBLE_ROWS.start : NOBLE_ROWS.stop, KIND_COLUMNS["noble"]] = 1.0
    zones = {
        **{row: ("market", None) for row in MARKET_ROWS},
        **{row: ("reserve", 0) for row in ACTOR_RESERVE_ROWS},
        **{row: ("reserve", 1) for row in OPPONENT_RESERVE_ROWS},
    }
    for row, (zone, owner) in zones.items():
        tokens[row, KIND_COLUMNS["card"]] = 1.0
        tokens[row, ZONE_COLUMNS[zone]] = 1.0
        tokens[row, TIER_COLUMN_BASE + row % TIER_COUNT] = 1.0
        if owner is not None:
            tokens[row, SEAT_COLUMN_BASE + owner] = 1.0
    for tier, row in enumerate(TIER_ROWS):
        tokens[row] = 0.0
        tokens[row, KIND_COLUMNS["tier"]] = 1.0
        tokens[row, TIER_COLUMN_BASE + tier] = 1.0
        tokens[row, POOL_SIZE_COLUMN] = deck_counts[tier] / DECK_TIER_SIZES[tier]
        tokens[row, DECK_COUNT_COLUMN] = deck_counts[tier] / DECK_TIER_SIZES[tier]
    masks = torch.ones(ENTITY_COUNT, dtype=torch.bool)
    unknown = torch.zeros(CARD_COUNT, dtype=torch.bool)
    for cards, present in zip(TIER_CARDS, deck_counts, strict=True):
        unknown[cards.start : cards.start + present] = True
    return tokens, masks, unknown


def _dense_batch(
    seed: int = 11,
    *,
    deck_counts: tuple[int, int, int] = DECK_TIER_SIZES,
    references: Sequence[Sequence[int]] = REFERENCES,
    legal: tuple[int, ...] | None = None,
    phases: tuple[str, str] = ("cleanup", "cleanup"),
) -> EatTensorBatch:
    generator = torch.Generator().manual_seed(seed + 1)
    states = [_entity_rows(seed + row, deck_counts) for row in range(2)]
    width = len(references)
    action_masks = torch.zeros((len(states), width), dtype=torch.bool)
    for row, count in enumerate(legal or (width,) * len(states)):
        action_masks[row, :count] = True
    row_references = (
        torch.tensor(references, dtype=torch.int64)
        .expand(len(states), width, CANDIDATE_REFERENCE_WIDTH)
        .clone()
    )
    contexts = torch.zeros((len(states), DECISION_CONTEXT_WIDTH))
    eligible = torch.zeros((len(states), width, 3), dtype=torch.bool)
    for row, phase in enumerate(phases):
        if phase == "main":
            contexts[row, 0] = 1.0
            row_references[row, :, 1] = -1
            for action in range(int(action_masks[row].sum())):
                eligible[row, action] = torch.tensor(
                    MAIN_ELIGIBLE[action % len(MAIN_ELIGIBLE)]
                )
        else:
            contexts[row, 1] = 1.0
    return EatTensorBatch(
        torch.stack([tokens for tokens, _, _ in states]),
        torch.stack([masks for _, masks, _ in states]),
        torch.rand((len(states), width, CANDIDATE_WIDTH), generator=generator) - 0.5,
        row_references,
        action_masks,
        contexts,
        eligible,
        torch.stack([unknown for _, _, unknown in states]),
        _pool_table(),
    )


def _model(architecture: str, seed: int) -> EatPolicyValueModel:
    variant = ARCHITECTURES[architecture]
    model = build_eat_model(
        SMALL_CONFIG if variant is None else {**SMALL_CONFIG, "architecture": variant}, seed
    )
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith(_INERT_VARIANT_PARAMETERS):
                parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
    return model


@pytest.fixture(scope="module", params=list(ARCHITECTURES))
def small_model(request: pytest.FixtureRequest) -> EatPolicyValueModel:
    return _model(request.param, 17).eval()


def test_checkpoint_loading_preserves_rng_and_stochastic_predictions(tmp_path: Path) -> None:
    model = build_eat_model(dict(SMALL_CONFIG, dropout=0.1), 17)
    checkpoint = save_eat_checkpoint(tmp_path / "model.pt", model)
    batch = _dense_batch(phases=("main", "cleanup"))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(619)
        before = torch.get_rng_state()
        expected = model(*batch.model_args())
        torch.set_rng_state(before)

        restored = load_eat_checkpoint(checkpoint)

        assert torch.equal(torch.get_rng_state(), before)
        actual = restored(*batch.model_args())
        for observed, wanted in zip(actual, expected, strict=True):
            torch.testing.assert_close(observed, wanted, rtol=0.0, atol=0.0)


def test_entity_and_candidate_permutations_preserve_corresponding_predictions(
    small_model: EatPolicyValueModel,
) -> None:
    batch = _dense_batch(phases=("main", "cleanup"))
    generator = torch.Generator().manual_seed(3)
    order = torch.arange(ENTITY_COUNT)
    for block in (MARKET_ROWS, NOBLE_ROWS, ACTOR_RESERVE_ROWS):
        order[block.start : block.stop] = block.start + torch.randperm(
            len(block), generator=generator
        )
    remap = torch.empty(ENTITY_COUNT, dtype=torch.int64)
    remap[order] = torch.arange(ENTITY_COUNT)
    references = batch.entity_reference_indices
    candidate_order = torch.randperm(references.shape[1], generator=generator)
    noble_order = order[NOBLE_ROWS.start : NOBLE_ROWS.stop] - NOBLE_ROWS.start
    with torch.inference_mode():
        expected_policy, expected_wdl = small_model(*batch.model_args())
        entity_policy, entity_wdl = small_model(
            *replace(
                batch,
                entity_tokens=batch.entity_tokens[:, order],
                entity_masks=batch.entity_masks[:, order],
                entity_reference_indices=torch.where(
                    references < 0, references, remap[references.clamp_min(0)]
                ),
                eligible_nobles=batch.eligible_nobles[..., noble_order],
            ).model_args()
        )
        candidate_policy, candidate_wdl = small_model(
            *replace(
                batch,
                candidate_action_tokens=batch.candidate_action_tokens[:, candidate_order],
                entity_reference_indices=references[:, candidate_order],
                action_masks=batch.action_masks[:, candidate_order],
                eligible_nobles=batch.eligible_nobles[:, candidate_order],
            ).model_args()
        )
    torch.testing.assert_close(entity_policy, expected_policy, rtol=1.0e-5, atol=1.0e-6)
    torch.testing.assert_close(entity_wdl, expected_wdl, rtol=1.0e-5, atol=1.0e-6)
    torch.testing.assert_close(
        candidate_policy, expected_policy[:, candidate_order], rtol=1.0e-5, atol=1.0e-6
    )
    torch.testing.assert_close(candidate_wdl, expected_wdl, rtol=0.0, atol=0.0)


def test_retargeting_a_reference_moves_only_its_own_candidate_logit(
    small_model: EatPolicyValueModel,
) -> None:
    batch = _dense_batch()
    retargeted = batch.entity_reference_indices.clone()
    retargeted[:, 0, 0] = MARKET_ROWS.start + 1
    with torch.inference_mode():
        expected_policy, expected_wdl = small_model(*batch.model_args())
        policy, wdl = small_model(
            *replace(batch, entity_reference_indices=retargeted).model_args()
        )
    assert not torch.isclose(policy[:, 0], expected_policy[:, 0]).any()
    torch.testing.assert_close(
        policy[:, 1:], expected_policy[:, 1:], rtol=1.0e-6, atol=1.0e-6
    )
    torch.testing.assert_close(wdl, expected_wdl, rtol=0.0, atol=0.0)


def test_main_rows_route_their_eligible_noble_set_not_a_selected_noble(
    small_model: EatPolicyValueModel,
) -> None:
    """An empty set reads the null noble, a singleton that noble, as CLEANUP does."""
    batch = _dense_batch(phases=("main", "main"))
    changed = batch.eligible_nobles.clone()
    changed[:, 1] = torch.tensor((True, False, True))
    with torch.inference_mode():
        expected_policy, expected_wdl = small_model(*batch.model_args())
        policy, wdl = small_model(*replace(batch, eligible_nobles=changed).model_args())
    assert not torch.isclose(policy[:, 1], expected_policy[:, 1]).any()
    others = [0, 2, 3]
    torch.testing.assert_close(
        policy[:, others], expected_policy[:, others], rtol=1.0e-6, atol=1.0e-6
    )
    torch.testing.assert_close(wdl, expected_wdl, rtol=0.0, atol=0.0)

    # Zero-init phase projection: MAIN and CLEANUP agree when noble slots do.
    model = build_eat_model(SMALL_CONFIG, 41).eval()
    cleanup_phase = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    empty = replace(batch, eligible_nobles=torch.zeros_like(batch.eligible_nobles))
    singleton = torch.zeros_like(batch.eligible_nobles)
    singleton[..., 0] = True
    named = batch.entity_reference_indices.clone()
    named[..., 1] = 15
    pairs = (
        (empty, replace(empty, decision_context=cleanup_phase)),
        (
            replace(batch, eligible_nobles=singleton),
            replace(
                empty, decision_context=cleanup_phase, entity_reference_indices=named
            ),
        ),
    )
    with torch.inference_mode():
        for main, cleanup in pairs:
            main_policy, main_wdl = model(*main.model_args())
            cleanup_policy, cleanup_wdl = model(*cleanup.model_args())
            legal = main.action_masks
            torch.testing.assert_close(
                main_policy[legal], cleanup_policy[legal], rtol=1.0e-6, atol=1.0e-6
            )
            torch.testing.assert_close(main_wdl, cleanup_wdl, rtol=0.0, atol=0.0)


def test_absent_entities_padding_and_null_references_cannot_reach_legal_logits(
    small_model: EatPolicyValueModel,
) -> None:
    batch = _dense_batch(
        deck_counts=(40, 12, 0),
        references=(*REFERENCES, (5, 16)),
        legal=(len(REFERENCES), len(REFERENCES)),
    )
    # Rows 10-12 and 21-23 are absent, so the noise hits masked rows.
    batch.entity_masks[:, [10, 11, 12, 21, 22, 23]] = False
    legal = batch.action_masks
    noisy_entities = batch.entity_tokens.clone()
    noisy_entities[~batch.entity_masks] = torch.randn_like(
        noisy_entities[~batch.entity_masks]
    )
    with torch.inference_mode():
        expected_policy, expected_wdl = small_model(*batch.model_args())
        noisy_policy, noisy_wdl = small_model(
            *replace(batch, entity_tokens=noisy_entities).model_args()
        )
    assert torch.equal(
        torch.softmax(expected_policy, dim=-1)[~legal],
        torch.zeros_like(expected_policy[~legal]),
    )
    torch.testing.assert_close(
        noisy_policy[legal], expected_policy[legal], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(noisy_wdl, expected_wdl, rtol=0.0, atol=0.0)
    null_target = batch.entity_reference_indices[0, :, 0] < 0
    nulls = small_model.candidate_null_references.detach().clone()
    with torch.no_grad():
        small_model.candidate_null_references[0].add_(1.0)
    try:
        with torch.inference_mode():
            shifted_policy, shifted_wdl = small_model(*batch.model_args())
    finally:
        with torch.no_grad():
            small_model.candidate_null_references.copy_(nulls)
    changed = ~torch.isclose(shifted_policy, expected_policy, rtol=1.0e-6, atol=1.0e-6)
    assert torch.equal(changed & legal, null_target.expand_as(legal) & legal)
    torch.testing.assert_close(shifted_wdl, expected_wdl, rtol=0.0, atol=0.0)


def test_remaining_deck_counts_change_predictions_at_equal_composition(
    small_model: EatPolicyValueModel,
) -> None:
    outputs = []
    for tier_one in (DECK_TIER_SIZES[0], 12, 0):
        batch = _dense_batch(deck_counts=(tier_one, *DECK_TIER_SIZES[1:]))
        with torch.inference_mode():
            policy, wdl = small_model(*batch.model_args())
        assert torch.isfinite(policy).all() and torch.isfinite(wdl).all()
        outputs.append((policy, wdl))
    for index, (policy, wdl) in enumerate(outputs[1:], start=1):
        assert not torch.allclose(policy, outputs[index - 1][0])
        assert not torch.allclose(wdl, outputs[index - 1][1])


def test_equal_size_pools_of_different_cards_change_predictions(
    small_model: EatPolicyValueModel,
) -> None:
    batch = _dense_batch(deck_counts=(20, *DECK_TIER_SIZES[1:]))
    table = batch.pool_card_tokens.clone()
    table[:, ENTITY_WIDTH - 1] = torch.linspace(0.0, 1.0, CARD_COUNT)
    batch = replace(batch, pool_card_tokens=table)
    swapped = batch.unknown_cards.clone()
    tier_one = TIER_CARDS[0]
    swapped[:, tier_one.start : tier_one.stop] = ~swapped[:, tier_one.start : tier_one.stop]
    assert torch.equal(swapped.sum(dim=1), batch.unknown_cards.sum(dim=1))
    with torch.inference_mode():
        policy, wdl = small_model(*batch.model_args())
        other_policy, other_wdl = small_model(
            *replace(batch, unknown_cards=swapped).model_args()
        )
    assert not torch.allclose(wdl, other_wdl)
    assert not torch.allclose(policy[batch.action_masks], other_policy[batch.action_masks])


@pytest.mark.parametrize("architecture", list(ARCHITECTURES))
def test_packed_training_entry_matches_dense_inference_entry(architecture: str) -> None:
    """A divergence would train one function and ship another."""
    model = _model(architecture, 29)
    with torch.no_grad():
        model.context_projection.weight.normal_(
            generator=torch.Generator().manual_seed(4), std=0.2
        )
    batch = _dense_batch(
        deck_counts=(40, 12, 0), legal=(len(REFERENCES), 2), phases=("main", "cleanup")
    )
    batch.entity_masks[:, [10, 11, 12, 21, 22, 23]] = False
    action_masks = batch.action_masks
    rows, width = action_masks.shape
    pad_index = torch.nonzero(action_masks.reshape(-1)).squeeze(-1)
    packed_candidates = batch.candidate_action_tokens.reshape(rows * width, -1)[
        pad_index
    ]
    packed_references = batch.entity_reference_indices.reshape(
        rows * width, CANDIDATE_REFERENCE_WIDTH
    )[pad_index]
    packed_eligible = batch.eligible_nobles.reshape(rows * width, 3)[pad_index]
    entity_masks = batch.entity_masks
    present = torch.nonzero(entity_masks)
    packed_entities = batch.entity_tokens[present[:, 0], present[:, 1]]
    entity_pad_index = present[:, 0] * ENTITY_COUNT + present[:, 1]

    def gradients(outputs) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        (outputs[0][action_masks].square().sum() + outputs[1].square().sum()).backward()
        return {
            name: parameter.grad.clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }

    dense = model(*batch.model_args())
    packed = model.forward_packed(
        packed_entities,
        entity_pad_index,
        batch.unknown_cards,
        batch.pool_card_tokens,
        packed_candidates,
        packed_references,
        pad_index,
        action_masks,
        batch.decision_context,
        packed_eligible,
    )
    torch.testing.assert_close(packed[0], dense[0], rtol=1.0e-5, atol=1.0e-6)
    torch.testing.assert_close(packed[1], dense[1], rtol=1.0e-5, atol=1.0e-6)
    value = model.value_packed(
        packed_entities, entity_pad_index, batch.unknown_cards,
        batch.pool_card_tokens, batch.decision_context,
    )
    torch.testing.assert_close(value, packed[1], rtol=0, atol=0)
    assert torch.all(packed[0][~action_masks] == -1.0e9)
    dense_gradients = gradients(dense)
    packed_gradients = gradients(packed)
    assert set(packed_gradients) == set(dense_gradients)
    for name, expected in dense_gradients.items():
        torch.testing.assert_close(
            packed_gradients[name], expected, rtol=1.0e-4, atol=1.0e-6
        )


@pytest.mark.parametrize("context", [False, True])
def test_candidate_pool_readout_is_packed_dense_and_enumeration_invariant(context) -> None:
    config = {**SMALL_CONFIG, "value_readout": {"kind": "candidate_pool", "heads": 4}}
    model = build_eat_model({**config, "action_context": {"heads": 4}} if context else config, 31).eval()
    if context:
        # Activate the inert set residual.
        torch.nn.init.normal_(model.action_set_update.weight, std=0.2)
    batch = _dense_batch(
        deck_counts=(40, 12, 0), legal=(len(REFERENCES), 2), phases=("main", "cleanup")
    )
    action_masks = batch.action_masks
    rows, width = action_masks.shape
    pad_index = torch.nonzero(action_masks.reshape(-1)).squeeze(-1)
    present = torch.nonzero(batch.entity_masks)
    with torch.inference_mode():
        dense = model(*batch.model_args())
        packed = model.forward_packed(
            batch.entity_tokens[present[:, 0], present[:, 1]],
            present[:, 0] * ENTITY_COUNT + present[:, 1],
            batch.unknown_cards,
            batch.pool_card_tokens,
            batch.candidate_action_tokens.reshape(rows * width, -1)[pad_index],
            batch.entity_reference_indices.reshape(rows * width, -1)[pad_index],
            pad_index,
            action_masks,
            batch.decision_context,
            batch.eligible_nobles.reshape(rows * width, 3)[pad_index],
        )
        order = torch.randperm(width, generator=torch.Generator().manual_seed(5))
        permuted = model(
            *replace(
                batch,
                candidate_action_tokens=batch.candidate_action_tokens[:, order],
                entity_reference_indices=batch.entity_reference_indices[:, order],
                action_masks=action_masks[:, order],
                eligible_nobles=batch.eligible_nobles[:, order],
            ).model_args()
        )
        noisy = batch.candidate_action_tokens.clone()
        noisy[~action_masks] = torch.randn_like(noisy[~action_masks])
        padded = model(*replace(batch, candidate_action_tokens=noisy).model_args())
        retargeted = batch.entity_reference_indices.clone()
        retargeted[:, 0, 0] = MARKET_ROWS.start + 1
        moved = model(*replace(batch, entity_reference_indices=retargeted).model_args())
    for observed, expected in zip(packed, dense, strict=True):
        torch.testing.assert_close(observed, expected, rtol=1.0e-5, atol=1.0e-6)
    torch.testing.assert_close(permuted[0], dense[0][:, order], rtol=1.0e-5, atol=1.0e-6)
    torch.testing.assert_close(permuted[1], dense[1], rtol=1.0e-5, atol=1.0e-6)
    torch.testing.assert_close(padded[1], dense[1], rtol=0.0, atol=0.0)
    assert not torch.allclose(moved[1], dense[1])
    with pytest.raises(ValueError, match="needs the candidates"):
        model.value_packed(
            batch.entity_tokens[present[:, 0], present[:, 1]],
            present[:, 0] * ENTITY_COUNT + present[:, 1],
            batch.unknown_cards,
            batch.pool_card_tokens,
            batch.decision_context,
        )


def test_masked_joint_losses_differentiate_policy_state_and_value_paths() -> None:
    model = build_eat_model(SMALL_CONFIG, 23)
    batch = _dense_batch(phases=("main", "cleanup"))
    policy, wdl = model(*batch.model_args())
    policy_targets = torch.zeros(policy.shape[0], dtype=torch.long)
    wdl_targets = torch.arange(wdl.shape[0]) % 3
    loss = F.cross_entropy(policy, policy_targets) + F.cross_entropy(wdl, wdl_targets)
    loss.backward()
    for prefix in (
        "entity_embedding",
        "candidate_embedding",
        "candidate_null_references",
        "deck_pool",
        "state_blocks",
        "policy_cross_attention",
        "value_query",
        "value_state_norm",
        "value_cross_attention",
        "value_head",
        "context_projection",
    ):
        gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if name.startswith(prefix)
        ]
        assert gradients
        assert any(
            gradient is not None
            and torch.isfinite(gradient).all()
            and torch.count_nonzero(gradient)
            for gradient in gradients
        )


def test_fresh_entity_embedding_starts_inert_to_concealment() -> None:
    """Archived no-blind rows never set the flag or separate U from D."""
    known = torch.rand((8, ENTITY_WIDTH), generator=torch.Generator().manual_seed(3))
    known[:, CONCEALED_COLUMN] = 0.0
    concealed = known.clone()
    concealed[:, CONCEALED_COLUMN] = 1.0
    shifted = known.clone()
    total = known[:, POOL_SIZE_COLUMN] + known[:, DECK_COUNT_COLUMN]
    shifted[:, POOL_SIZE_COLUMN] = total * 0.75
    shifted[:, DECK_COUNT_COLUMN] = total * 0.25
    embedding = build_eat_model(SMALL_CONFIG, 11).entity_embedding
    with torch.no_grad():
        reference = embedding(known)
        torch.testing.assert_close(embedding(concealed), reference, rtol=0, atol=1e-6)
        torch.testing.assert_close(embedding(shifted), reference, rtol=0, atol=1e-6)


def test_entity_embedding_registers_as_the_first_child_module() -> None:
    """Positional optimizer states of published checkpoints must keep mapping."""
    model = build_eat_model(SMALL_CONFIG, 3)
    first, module = next(iter(model.named_children()))
    assert first == "entity_embedding"
    assert module is model.entity_embedding


@pytest.mark.parametrize("architecture", ["relation_bias", "player_conditioned_pool"])
def test_structural_variants_start_as_the_reference_network(architecture: str) -> None:
    """Up to explicit-attention kernel rounding."""
    batch = _dense_batch(deck_counts=(40, 12, 0), phases=("main", "cleanup"))
    reference = build_eat_model(SMALL_CONFIG, 41).eval()
    variant = build_eat_model(
        {**SMALL_CONFIG, "architecture": ARCHITECTURES[architecture]}, 41
    ).eval()
    assert [name for name, _ in reference.named_parameters()] == [
        name for name, _ in variant.named_parameters()
    ][: len(list(reference.parameters()))]
    with torch.inference_mode():
        for observed, expected in zip(
            variant(*batch.model_args()), reference(*batch.model_args()), strict=True
        ):
            torch.testing.assert_close(observed, expected, rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.parametrize(
    ("architecture", "message"),
    [
        (dict(REFERENCE_ARCHITECTURE), "reference architecture omits"),
        ({**REFERENCE_ARCHITECTURE, "feed_forward": "relu"}, "feed_forward"),
        ({**REFERENCE_ARCHITECTURE, "relation_bias": 1}, "relation_bias"),
        ({"relation_bias": True}, "fields do not match"),
        (
            {**REFERENCE_ARCHITECTURE, "relation_bias": True, "opportunity": True},
            "fields do not match",
        ),
    ],
)
def test_architecture_member_has_one_spelling_per_network(
    architecture: dict[str, Any], message: str
) -> None:
    """The reference omits the member, keeping its artifact digests."""
    assert "architecture" not in resolve_eat_model_config(SMALL_CONFIG)
    with pytest.raises(ValueError, match=message):
        resolve_eat_model_config({**SMALL_CONFIG, "architecture": architecture})


def test_prepared_cache_with_a_foreign_feature_width_is_rebuilt(tmp_path: Path) -> None:
    pytest.importorskip("splendor_ai.bindings._cppsml")
    from splendor_ai.preparation.cache import open_prepared_cache, prepare_training_cache
    from splendor_ai.sources.supervised import generate_supervised_source
    from tests.test_training import SPLIT, _source_request

    source = generate_supervised_source(_source_request(), tmp_path / "source")
    cache = prepare_training_cache([source.root], SPLIT, tmp_path / "cache")
    segment = cache.root.parent / "segments" / cache.manifest["segments"][0]
    np.save(
        segment / "entity_tokens.npy",
        np.zeros((cache.manifest["row_count"], 16), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="shape or dtype"):
        open_prepared_cache(cache.root)
    rebuilt = prepare_training_cache([source.root], SPLIT, tmp_path / "cache")
    batch = rebuilt.batch([0])
    assert batch["entity_tokens"].shape == (len(batch["entity_pad_index"]), ENTITY_WIDTH)
    assert batch["pool_card_tokens"].shape == (CARD_COUNT, ENTITY_WIDTH)


def test_dense_candidate_pool_actor_has_shape_only_row_counts(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.eat.config import EAT_CHECKPOINT_CONTRACT
    from splendor_ai.eat.onnx_export import publish_onnx_actor

    model = build_eat_model({**SMALL_CONFIG, "value_readout": {"kind": "candidate_pool", "heads": 4}}, 23)
    checkpoint = save_eat_checkpoint(tmp_path / "weights.pt", model)
    actor = publish_onnx_actor(model, {"kind": EAT_CHECKPOINT_CONTRACT, "payload_sha256": sha256_file(checkpoint)},
                               tmp_path / "actor", row_layout="dense")
    graph = onnx.load(actor.root / "model.onnx")
    assert {v.key: v.value for v in graph.metadata_props}["sml.row_layout"] == "dense"
    assert {n.op_type for n in graph.graph.node}.isdisjoint({"NonZero", "Compress", "ScatterND"})


def test_published_actor_matches_pytorch_natively_on_blind_reserve_decisions(
    tmp_path: Path,
) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    cppsml = pytest.importorskip("splendor_ai.bindings._cppsml")
    from splendor_ai.bindings.onnx_runtime import runtime_library
    from splendor_ai.eat.onnx_export import _assert_inference_parity, _native_outputs
    from splendor_ai.training.checkpoint import export_onnx_model
    from tests.helpers import blind_reserve_rows, pack_eat_rows

    model = build_eat_model(SMALL_CONFIG, 23).eval()
    actor = export_onnx_model(
        save_eat_checkpoint(tmp_path / "eat.pt", model), tmp_path / "onnx"
    )
    graph = actor.root / "model.onnx"
    probe = pack_eat_rows(blind_reserve_rows(16))
    present = probe.entity_tokens[probe.entity_masks]
    concealed_owners = present[present[:, CONCEALED_COLUMN] > 0.5][
        :, SEAT_COLUMN_BASE : SEAT_COLUMN_BASE + PLAYER_COUNT
    ].argmax(-1)
    assert set(concealed_owners.tolist()) == set(range(PLAYER_COUNT))
    targets = probe.entity_reference_indices[..., 0][probe.action_masks]
    assert ((targets >= TIER_ROW_BASE) & (targets < TIER_ROW_BASE + TIER_COUNT)).any()
    with torch.inference_mode():
        expected = model(*probe.model_args())
    _assert_inference_parity(
        expected, _native_outputs(graph, runtime_library(), probe), probe.action_masks
    )

    with pytest.raises(ValueError, match="unknown_cards is not boolean"):
        cppsml._evaluate_eat_onnx_flat(
            str(graph),
            str(runtime_library()),
            1,
            1,
            np.ascontiguousarray(probe.entity_tokens[0].numpy()).reshape(-1),
            np.ones(ENTITY_COUNT, dtype=np.uint8),
            np.zeros(CANDIDATE_WIDTH, dtype=np.float32),
            np.full(CANDIDATE_REFERENCE_WIDTH, -1, dtype=np.int64),
            np.ones(1, dtype=np.uint8),
            np.array([1.0, 0.0], dtype=np.float32),
            np.zeros(3, dtype=np.uint8),
            np.full(CARD_COUNT, 2, dtype=np.uint8),
            np.ascontiguousarray(probe.pool_card_tokens.numpy()).reshape(-1),
        )
    for key, value in (
        ("sml.wdl_class_order", "win,draw,loss"),
        ("sml.row_layout", None),
        ("sml.row_layout", "padded"),
    ):
        tampered = tmp_path / "tampered.onnx"
        tampered_graph = onnx.load(graph)
        metadata = {item.key: item.value for item in tampered_graph.metadata_props}
        if value is None:
            del metadata[key]
        else:
            metadata[key] = value
        onnx.helper.set_model_props(tampered_graph, metadata)
        onnx.save(tampered_graph, tampered)
        with pytest.raises(ValueError, match="metadata is incompatible"):
            _native_outputs(tampered, runtime_library(), probe)


def test_arch_v2_state_seat_multihead_depth_and_value_residual_parity_and_export(tmp_path: Path) -> None:
    """ArchV2 preserves packed/dense/value_packed parity, permutation invariance, dense export, and CudaGraph FP16."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.eat.config import EAT_CHECKPOINT_CONTRACT
    from splendor_ai.eat.onnx_export import (
        _check_mixed_outputs, _create_session, _mixed_graph, _probe, _run_session, publish_onnx_actor,
    )

    config = {
        **SMALL_CONFIG,
        "architecture": {
            "relation_bias": False,
            "unknown_pool": "seat_multihead",
            "feed_forward": "swiglu",
            "attention_gate": True,
            "value_residual": True,
            "depth_readout": True,
        },
        "value_readout": {"kind": "state_seat", "queries": 4},
    }
    model = build_eat_model(config, 37)
    with torch.no_grad():
        # Activate zero-initialized seat pool and depth query so all branches contribute.
        torch.nn.init.normal_(model.seat_pool_output.weight, std=0.1)
        torch.nn.init.normal_(model.depth_policy_query, std=0.2)
        torch.nn.init.normal_(model.depth_value_query, std=0.2)
    batch = _dense_batch(deck_counts=(40, 12, 0), legal=(len(REFERENCES), 2), phases=("main", "cleanup"))
    batch.entity_masks[:, [10, 11, 12, 21, 22, 23]] = False
    rows, width = batch.action_masks.shape
    pad_index = torch.nonzero(batch.action_masks.reshape(-1)).squeeze(-1)
    present = torch.nonzero(batch.entity_masks)
    packed_entities = batch.entity_tokens[present[:, 0], present[:, 1]]
    entity_pad_index = present[:, 0] * ENTITY_COUNT + present[:, 1]

    dense = model(*batch.model_args())
    packed = model.forward_packed(
        packed_entities, entity_pad_index, batch.unknown_cards, batch.pool_card_tokens,
        batch.candidate_action_tokens.reshape(rows * width, -1)[pad_index],
        batch.entity_reference_indices.reshape(rows * width, -1)[pad_index],
        pad_index, batch.action_masks, batch.decision_context,
        batch.eligible_nobles.reshape(rows * width, 3)[pad_index],
    )
    value_only = model.value_packed(
        packed_entities, entity_pad_index, batch.unknown_cards, batch.pool_card_tokens, batch.decision_context
    )
    torch.testing.assert_close(packed[0], dense[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(packed[1], dense[1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(value_only, packed[1], rtol=0.0, atol=1e-6)

    # Dense ONNX export has no NonZero/Compress/ScatterND and passes CudaGraph mixed-FP16 drift gate.
    model.eval()
    ckpt = save_eat_checkpoint(tmp_path / "v2.pt", model)
    source_ref = {"kind": EAT_CHECKPOINT_CONTRACT, "payload_sha256": sha256_file(ckpt)}
    for layout in ("packed", "dense"):
        actor = publish_onnx_actor(model, source_ref, tmp_path / f"actor-{layout}", row_layout=layout)
        strict = onnx.load(actor.root / "model.onnx")
        if layout == "dense":
            assert {n.op_type for n in strict.graph.node}.isdisjoint({"NonZero", "Compress", "ScatterND"})
        half = _mixed_graph(model, strict, layout)
        half_path = tmp_path / f"half-{layout}.onnx"
        onnx.save(half, half_path)
        session = _create_session(half_path, ["CPUExecutionProvider"])
        empty_tier = _probe(2, 4, (4, 2))
        empty_tier.unknown_cards[:, empty_tier.pool_card_tokens[:, TIER_COLUMN_BASE] > 0.5] = False
        for probe in (_probe(2, 1, (1, 1)), empty_tier, _probe(1, 557, (557,))):
            with torch.inference_mode():
                expected = model(*probe.model_args())
            policy, wdl = _run_session(session, probe)
            wdl_prob = wdl.double().softmax(-1)
            _check_mixed_outputs(expected, policy, wdl_prob[:, 2] - wdl_prob[:, 0], probe.action_masks)


def test_eat_v3_depth_attention_and_policy_gate_parity_invariance_and_export(tmp_path: Path) -> None:
    """EAT-V3 (depth_attention, policy_gate, post-L0 seat_multihead, state_seat) preserves packed/dense/
    value_packed parity, within-block entity permutation invariance, dense ONNX export, and mixed-FP16 drift."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.eat.config import EAT_CHECKPOINT_CONTRACT
    from splendor_ai.eat.onnx_export import (
        _check_mixed_outputs, _create_session, _mixed_graph, _probe, _run_session, publish_onnx_actor,
    )

    config = {
        **SMALL_CONFIG,
        "architecture": {
            "relation_bias": False,
            "unknown_pool": "seat_multihead",
            "feed_forward": "swiglu",
            "attention_gate": True,
            "value_residual": True,
            "depth_attention": True,
            "depth_readout": True,
            "policy_gate": True,
        },
        "value_readout": {"kind": "state_seat", "queries": 4},
    }
    model = build_eat_model(config, 41)
    with torch.no_grad():
        torch.nn.init.normal_(model.seat_pool_output.weight, std=0.1)
        torch.nn.init.normal_(model.depth_policy_query, std=0.2)
        torch.nn.init.normal_(model.depth_value_query, std=0.2)
        torch.nn.init.normal_(model.depth_block_queries, std=0.2)
    batch = _dense_batch(deck_counts=(40, 12, 0), legal=(len(REFERENCES), 2), phases=("main", "cleanup"))
    batch.entity_masks[:, [10, 11, 12, 21, 22, 23]] = False
    rows, width = batch.action_masks.shape
    pad_index = torch.nonzero(batch.action_masks.reshape(-1)).squeeze(-1)
    present = torch.nonzero(batch.entity_masks)
    packed_entities = batch.entity_tokens[present[:, 0], present[:, 1]]
    entity_pad_index = present[:, 0] * ENTITY_COUNT + present[:, 1]

    dense = model(*batch.model_args())
    packed = model.forward_packed(
        packed_entities, entity_pad_index, batch.unknown_cards, batch.pool_card_tokens,
        batch.candidate_action_tokens.reshape(rows * width, -1)[pad_index],
        batch.entity_reference_indices.reshape(rows * width, -1)[pad_index],
        pad_index, batch.action_masks, batch.decision_context,
        batch.eligible_nobles.reshape(rows * width, 3)[pad_index],
    )
    value_only = model.value_packed(
        packed_entities, entity_pad_index, batch.unknown_cards, batch.pool_card_tokens, batch.decision_context
    )
    torch.testing.assert_close(packed[0], dense[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(packed[1], dense[1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(value_only, packed[1], rtol=0.0, atol=1e-6)

    # Permuting market rows with remapped candidate references preserves outputs.
    perm = list(range(ENTITY_COUNT))
    perm[6], perm[7], perm[8] = 8, 6, 7
    inverse = {old: new for new, old in enumerate(perm)}
    remapped_refs = batch.entity_reference_indices.clone()
    for old, new in inverse.items():
        remapped_refs[batch.entity_reference_indices == old] = new
    permuted = model(
        batch.entity_tokens[:, perm], batch.entity_masks[:, perm], batch.candidate_action_tokens,
        remapped_refs, batch.action_masks, batch.decision_context, batch.eligible_nobles,
        batch.unknown_cards, batch.pool_card_tokens,
    )
    torch.testing.assert_close(permuted[0], dense[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(permuted[1], dense[1], rtol=1e-5, atol=1e-5)

    model.eval()
    ckpt = save_eat_checkpoint(tmp_path / "v3.pt", model)
    source_ref = {"kind": EAT_CHECKPOINT_CONTRACT, "payload_sha256": sha256_file(ckpt)}
    for layout in ("packed", "dense"):
        actor = publish_onnx_actor(model, source_ref, tmp_path / f"v3-{layout}", row_layout=layout)
        strict = onnx.load(actor.root / "model.onnx")
        if layout == "dense":
            assert {n.op_type for n in strict.graph.node}.isdisjoint({"NonZero", "Compress", "ScatterND"})
        half = _mixed_graph(model, strict, layout)
        half_path = tmp_path / f"v3-half-{layout}.onnx"
        onnx.save(half, half_path)
        session = _create_session(half_path, ["CPUExecutionProvider"])
        empty_tier = _probe(2, 4, (4, 2))
        empty_tier.unknown_cards[:, empty_tier.pool_card_tokens[:, TIER_COLUMN_BASE] > 0.5] = False
        for probe in (_probe(2, 1, (1, 1)), empty_tier, _probe(1, 557, (557,))):
            with torch.inference_mode():
                expected = model(*probe.model_args())
            policy, wdl = _run_session(session, probe)
            wdl_prob = wdl.double().softmax(-1)
            _check_mixed_outputs(expected, policy, wdl_prob[:, 2] - wdl_prob[:, 0], probe.action_masks)
