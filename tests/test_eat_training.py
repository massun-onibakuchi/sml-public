import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from splendor_ai.bindings import GUMBEL_CONTRACT, PUCT_CONTRACT
from splendor_ai.training.checkpoint import export_onnx_model
from splendor_ai.eat.actor import open_onnx_model
from splendor_ai.arena.play import run_arena
from splendor_ai.sources.self_play import generate_self_play_source

from splendor_ai.eat.config import EAT_MODEL_CONTRACT
from splendor_ai.eat.layout import (
    CANDIDATE_REFERENCE_RANGES,
    EAT_INPUT_CONTRACT,
    ENTITY_COUNT,
    ENTITY_WIDTH,
    KIND_COLUMNS,
    TIER_COLUMN_BASE,
)
from splendor_ai.preparation.cache import prepare_training_cache
from tests.helpers import read_decisions
from splendor_ai.sources.supervised import (
    generate_supervised_source,
    open_supervised_source,
)
from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
from splendor_ai.training.checkpoint import open_learner_checkpoint
from splendor_ai.training.contracts import resolve_training_run
from splendor_ai.training.objective import expand_policy_targets
from splendor_ai.training.evaluation import evaluate_checkpoint
from splendor_ai.training.fit import resume_training, train_fresh
from splendor_ai.training.learner import PolicyValueLearner
from tests.helpers import cache_column, three_way_split
from tests.test_training import _run, _source_request


@pytest.mark.parametrize("queries", [16, 27])
def test_short_attention_preserves_masked_state_and_packed_query_gradients(queries):
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
            or not hasattr(torch.library, "triton_op")):
        pytest.skip("requires the qualified Ada training backend")
    from splendor_ai.eat._short_attention import attention

    rng = torch.Generator(device="cuda").manual_seed(731)

    def tensor(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    q = tensor(7, queries, 4, 32).requires_grad_()
    k, v = tensor(7, 27, 2, 4, 32).unbind(2)
    k, v = k.requires_grad_(), v.requires_grad_()
    mask = torch.rand((7, 27), device="cuda", generator=rng) > .4
    mask[0] = False
    mask[:, 0] = True
    actual = attention(q, k, v, mask)
    expected = torch.nn.functional.scaled_dot_product_attention(
        *(x.transpose(1, 2) for x in (q, k, v)), attn_mask=mask[:, None, None, :]).transpose(1, 2)
    upstream = tensor(7, queries, 4, 64)[..., ::2]
    got = torch.autograd.grad(actual, (q, k, v), upstream)
    want = torch.autograd.grad(expected, (q, k, v), upstream)
    for x, y in zip((actual, *got), (expected, *want), strict=True):
        assert (x.float() - y.float()).norm() < .012 * y.float().norm()
    for gradient in got[1:]:
        assert not torch.count_nonzero(gradient[~mask])


@pytest.fixture
def eat_run(tmp_path: Path):
    source = generate_supervised_source(
        _source_request(group_count=3), tmp_path / "source"
    )
    source = open_supervised_source(source.root)
    run = _run(source.artifact_ref["payload_sha256"])
    config = {
        "contract": EAT_MODEL_CONTRACT,
        "width": 16,
        "state_layers": 1,
        "attention_heads": 2,
        "feed_forward_width": 32,
        "dropout": 0.1,
    }
    run["model"] = {
        "contract": EAT_MODEL_CONTRACT,
        "resolved_config": config,
        "config_sha256": sha256_bytes(canonical_json_bytes(config)),
    }
    run["preparation"]["feature_contract"] = EAT_INPUT_CONTRACT
    run["preparation"]["split"] = three_way_split(source)
    run["optimization"]["batch_size"] = 4
    run["optimization"]["gradient_accumulation"] = 2
    run = resolve_training_run(run)
    cache = prepare_training_cache(
        [source.root],
        run["preparation"]["split"],
        tmp_path / "cache",
    )
    return run, cache


def test_eat_dropout_resume_preserves_updates_and_terminal_validation(
    eat_run, tmp_path: Path
):
    run, cache = eat_run
    selected = train_fresh(
        run,
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
        data_workers=1,
    )
    resumed = resume_training(
        run,
        tmp_path / "checkpoints/checkpoint-000000000001",
        cache,
        tmp_path / "resumed",
        tmp_path / "logs",
        checkpoint_interval=1,
        data_workers=1,
    )
    for name, value in selected.model_state().items():
        torch.testing.assert_close(resumed.model_state()[name], value, rtol=0, atol=0)
    original = torch.load(
        tmp_path / "checkpoints/checkpoint-000000000002/checkpoint.ckpt",
        weights_only=False,
    )
    restored = torch.load(
        tmp_path / "resumed/checkpoint-000000000002/checkpoint.ckpt", weights_only=False
    )
    for index, state in original["optimizer_states"][0]["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                restored["optimizer_states"][0]["state"][index][name],
                value,
                rtol=0,
                atol=0,
            )
    assert restored["lr_schedulers"] == original["lr_schedulers"]
    assert restored["sml"]["progress"] == original["sml"]["progress"]
    assert restored["sml"]["progress"]["next_batch_index"] > 0
    events = EventAccumulator(
        str(tmp_path / "logs" / selected.manifest["training_identity"] / "fit")
    ).Reload()
    terminal = EventAccumulator(
        str(
            tmp_path
            / "logs"
            / f"{selected.manifest['training_identity']}-terminal-validation"
            / "version_0"
        )
    ).Reload()
    validation = evaluate_checkpoint(
        selected, cache, tmp_path / "logs", split="validation"
    )
    assert terminal.Scalars("validation/loss")[-1].value == pytest.approx(
        validation["validation/loss"]
    )
    assert np.isfinite(events.Scalars("train/loss_step")[0].value)
    metrics = evaluate_checkpoint(resumed, cache, tmp_path / "logs", split="test")
    assert all(np.isfinite(value) for value in metrics.values())
    assert open_learner_checkpoint(resumed.root).artifact_ref == resumed.artifact_ref


def test_eat_cache_batch_gathers_entity_references_per_candidate(eat_run):
    """Ragged gathers: wrong references would still typecheck."""
    _, cache = eat_run
    rows = cache.rows("train")[:4]
    batch = cache.batch(rows)
    references = batch["entity_reference_indices"]
    offsets = cache_column(cache, "candidate_offsets")
    assert np.array_equal(
        references,
        np.concatenate(
            [
                cache_column(cache, "entity_reference_indices")[
                    offsets[row] : offsets[row + 1]
                ]
                for row in rows
            ]
        ),
    )
    assert np.any(references == -1)
    candidate_row = np.repeat(np.arange(len(rows)), batch["action_masks"].sum(axis=1))
    # References name grid slots, so unpack rows first.
    grid = np.zeros((len(rows) * ENTITY_COUNT, ENTITY_WIDTH), dtype=np.float32)
    occupied = np.zeros(len(rows) * ENTITY_COUNT, dtype=bool)
    grid[batch["entity_pad_index"]] = batch["entity_tokens"]
    occupied[batch["entity_pad_index"]] = True
    grid = grid.reshape(len(rows), ENTITY_COUNT, ENTITY_WIDTH)
    occupied = occupied.reshape(len(rows), ENTITY_COUNT)
    tier_targets = np.zeros(len(references), dtype=bool)
    for column, ranges in enumerate(CANDIDATE_REFERENCE_RANGES):
        named = references[:, column]
        present = named >= 0
        owners = candidate_row[present]
        assert occupied[owners, named[present]].all()
        matched = np.zeros(int(present.sum()), dtype=bool)
        for (begin, end), kind in ranges:
            inside = (named[present] >= begin) & (named[present] < end)
            assert np.all(grid[owners[inside], named[present][inside], KIND_COLUMNS[kind]] > 0.5)
            matched |= inside
            if kind == "tier":
                tier_targets[np.flatnonzero(present)[inside]] = True
        assert matched.all()
    assert np.any(tier_targets)


def test_eat_fp16_empty_deck_tier_has_finite_loss_and_gradients(eat_run):
    run, cache = eat_run
    learner = PolicyValueLearner(run, "probe", 2)
    raw = cache.batch(cache.rows("train")[:3])
    batch = expand_policy_targets(
        {name: torch.from_numpy(value) for name, value in raw.items()}
    )
    tier_three = batch["pool_card_tokens"][:, TIER_COLUMN_BASE + 2] > 0.5
    assert batch["unknown_cards"][:, tier_three].any()
    batch["unknown_cards"] = batch["unknown_cards"] & ~tier_three
    # fp16 cannot represent the -1e9 mask; no CUDA needed.
    with torch.autocast("cpu", dtype=torch.float16):
        policy, wdl = learner.network.outputs(batch)
        loss = learner.network.losses(
            batch,
            learner.resolved_run["objective"],
            use_search_value=False,
            outputs=(policy, wdl),
        )["loss"]
    assert not batch["action_masks"].all()
    assert torch.isfinite(policy).all()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in learner.parameters()
        if parameter.grad is not None
    )


def test_eat_learner_artifact_supports_both_native_search_algorithms(
    eat_run, tmp_path: Path
):
    run, cache = eat_run
    checkpoint = train_fresh(
        run,
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
        checkpoint_selection="external",
    )
    model = open_onnx_model(export_onnx_model(checkpoint, tmp_path / "onnx").root)
    supervised = open_supervised_source(tmp_path / "source")
    searches = (
        {
            "contract": PUCT_CONTRACT,
            "simulation_budget": 2,
            "c_puct": 1.0,
            "prior_temperature": 1.0,
            "fpu_reduction": 0.0,
            "reuse_tree": False,
            "cleanup": None,
            "root_noise": None,
            "move_selection": {"temperature": 0.0, "opening": None},
            "model_simulations": 2,
            "proof": None,
        },
        {
            "contract": GUMBEL_CONTRACT,
            "simulation_budget": 2,
            "max_considered_candidates": 2,
            "improvement_scale": 1.0,
            "reuse_tree": False,
            "model_simulations": 2,
            "proof": None,
        },
    )
    for search in searches:
        source = generate_self_play_source(
            {
                "contract": "sml-self-play-generation-v3",
                "max_game_plies": supervised.manifest["max_game_plies"],
                "start_source": {"kind": "initial_setup"},
                "execution_root": 812,
                "group_count": 1,
                "generator": model.artifact_ref,
                "search": search,
                "playout_cap": None,
                "loop": None,
            },
            model.root,
            tmp_path / search["contract"],
            parallel_workers=1,
        )
        np.testing.assert_allclose(
            [sum(row) for row in read_decisions(source.decision_parts)["policy_target"].to_pylist()],
            1.0,
            atol=1e-5,
        )
        assert read_decisions(source.decision_parts)["completed_simulations"].to_pylist() == [2] * len(
            read_decisions(source.decision_parts)
        )
        arena = run_arena(
            model,
            model,
            {
                "max_game_plies": supervised.manifest["max_game_plies"],
                "start_source": {"kind": "initial_setup"},
                "search": search,
                "arena_root": 913,
                "pair_count": 1,
            },
            parallel_workers=1,
        )
        assert arena.result.shape == (1, 2, 2)
        assert arena.aggregate()["games"] == "2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
@pytest.mark.parametrize("precision", ["float16-mixed", "bfloat16-mixed"])
def test_eat_cuda_clipping_and_validation(eat_run, tmp_path: Path, precision: str):
    run, cache = eat_run
    run = copy.deepcopy(run)
    run["optimization"]["precision"] = precision
    selected = train_fresh(
        resolve_training_run(run),
        cache,
        tmp_path / "gpu",
        tmp_path / "logs",
        checkpoint_interval=1,
        device_type="cuda",
    )
    assert all(torch.isfinite(value).all() for value in selected.model_state().values())
    events = EventAccumulator(
        str(
            tmp_path
            / "logs"
            / f"{selected.manifest['training_identity']}-terminal-validation"
            / "version_0"
        )
    ).Reload()
    assert np.isfinite(events.Scalars("validation/loss")[-1].value)


def test_world_batch_equals_the_native_privileged_view() -> None:
    """Reserve rows compare as a set (routing only)."""
    import json
    import random

    from splendor_game import Catalog

    from splendor_ai.bindings import PLAYER_COUNT, STANDARD_CATALOG
    from splendor_ai.bindings._cppsml import AnalysisEpisode
    from splendor_ai.eat.layout import RESERVE_ROW_BASE, RESERVE_SLOTS_PER_PLAYER
    from splendor_ai.training.world import world_batch

    def packed(rows: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(r["candidate_action_tokens"]) for r in rows)
        masks = np.stack([r["entity_masks"] for r in rows])
        counts = [len(r["candidate_action_tokens"]) for r in rows]
        batch = {
            "entity_tokens": np.concatenate([r["entity_tokens"][r["entity_masks"]] for r in rows]),
            "entity_pad_index": np.flatnonzero(masks.reshape(-1)),
            "unknown_cards": np.stack([r["unknown_cards"] for r in rows]),
            "pool_card_tokens": rows[0]["pool_card_tokens"],
            "decision_context": np.stack([r["decision_context"] for r in rows]),
            "candidate_pad_index": np.concatenate([i * width + np.arange(n) for i, n in enumerate(counts)]),
            "action_masks": np.arange(width)[None, :] < np.asarray(counts)[:, None],
            **{name: np.concatenate([r[name] for r in rows])
               for name in ("candidate_action_tokens", "entity_reference_indices", "eligible_nobles")},
        }
        return {name: torch.from_numpy(value) for name, value in batch.items()}

    def grid(inputs: dict[str, torch.Tensor], decisions: int) -> np.ndarray:
        tokens = torch.zeros(decisions * ENTITY_COUNT, ENTITY_WIDTH)
        tokens[inputs["entity_pad_index"]] = inputs["entity_tokens"]
        return tokens.reshape(decisions, ENTITY_COUNT, ENTITY_WIDTH).numpy()

    episode = AnalysisEpisode(Catalog(STANDARD_CATALOG), PLAYER_COUNT, 120, 11, 12)
    chooser = random.Random(11)
    seen, privileged, concealed = [], [], []
    while not episode.is_terminal() and len(seen) < 24:
        keys = episode.choices()
        actor = episode.current_player()
        reserves = json.loads(episode.observe(1 - actor))["players"][1 - actor]["reserves"]
        ids = sorted(r["card_id"] for r in reserves if r is not None and r["concealed"])
        if len(keys) > 1:
            seen.append(episode.features())
            privileged.append(episode.privileged_features())
            concealed.append(ids + [-1] * (RESERVE_SLOTS_PER_PLAYER - len(ids)))
        blind = [key for key in keys if "|reserve_blind|" in key]
        episode.select(blind[0] if blind and chooser.random() < 0.5 else chooser.choice(keys))
    batch = packed(seen) | {"aux_concealed": torch.tensor(concealed)}
    inputs, index = world_batch(batch)
    kept = [i for i, ids in enumerate(concealed) if ids[0] >= 0]
    assert index.tolist() == kept and len(kept) >= 4
    assert max(sum(card >= 0 for card in ids) for ids in concealed) >= 2

    world = grid(inputs, len(kept))
    reserve = slice(RESERVE_ROW_BASE + RESERVE_SLOTS_PER_PLAYER, RESERVE_ROW_BASE + 2 * RESERVE_SLOTS_PER_PLAYER)
    for row, decision in enumerate(kept):
        expected = privileged[decision]
        assert np.array_equal(inputs["unknown_cards"][row].numpy(), expected["unknown_cards"])
        built, native = world[row].copy(), expected["entity_tokens"].copy()
        assert sorted(map(tuple, built[reserve])) == sorted(map(tuple, native[reserve]))
        built[reserve] = native[reserve] = 0.0
        assert np.array_equal(built, native)
    members = np.isin(batch["candidate_pad_index"].numpy() // batch["action_masks"].shape[1], kept)
    assert np.array_equal(inputs["candidate_action_tokens"].numpy(), batch["candidate_action_tokens"].numpy()[members])
    assert inputs["action_masks"].sum().item() == int(members.sum()) == len(inputs["candidate_pad_index"])
    assert world_batch(batch | {"aux_concealed": torch.full_like(batch["aux_concealed"], -1)}) is None
