import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from splendor_ai.artifacts.identity import sha256_file
from splendor_ai.eat.config import EAT_CHECKPOINT_CONTRACT, EAT_MODEL_CONTRACT
from splendor_ai.eat.features import extract_feature_columns
from splendor_ai.eat.model import build_eat_model, load_eat_checkpoint, save_eat_checkpoint
from splendor_ai.eat.onnx_export import publish_onnx_actor
from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.preparation.evidence.build import build_store
from splendor_ai.preparation.evidence.labels import regularised_targets
from tests.helpers import decode_evidence
from splendor_ai.training.window.fit import run
from splendor_ai.training.window.scoring import ensemble_batches
from splendor_ai.sources.generation import request, self_play_search
from splendor_ai.sources.self_play import generate_self_play_source

CONFIG = {"contract": EAT_MODEL_CONTRACT, "width": 32, "state_layers": 1, "attention_heads": 4,
          "feed_forward_width": 64, "dropout": 0.0,
          "value_readout": {"kind": "candidate_pool", "heads": 4}}


def anchored_policy(store, prior, value):
    """Stored searches re-anchored at `prior` and `value`, as a fit's targets are."""
    return regularised_targets(store.offsets, store.n, store.q, prior, value, store.visit_share, store.qpi)


def predict(model, store, device, batch=4096):
    """Float32 WDL `[D, 3]` and policy `[M]` of one model, in store order."""
    values = np.empty((len(store), 3), np.float32)
    policy = np.empty(int(store.offsets[-1]), np.float32)
    for lo, hi, wdl, member in ensemble_batches([model], store, device, batch):
        values[lo:hi] = wdl
        policy[store.offsets[lo]:store.offsets[hi]] = member
    return values, policy


@pytest.fixture(scope="module")
def generation(tmp_path_factory):
    root = tmp_path_factory.mktemp("generation")
    model = build_eat_model(CONFIG, 3).eval()
    checkpoint = save_eat_checkpoint(root / "G.pt", model)
    with torch.inference_mode():
        publish_onnx_actor(model, {"kind": EAT_CHECKPOINT_CONTRACT,
                                   "payload_sha256": sha256_file(checkpoint)}, root / "actors" / "G-s1")
    actor = root / "actors" / "G-s1"
    chunk = root / "chunk-0-000"
    generate_self_play_source(request(actor, self_play_search(8), 11, 2), actor, chunk, catalog_path=STANDARD_CATALOG,
                              concurrent_games=4, parallel_workers=1)
    store = build_store([chunk], root / "store", workers=1)
    return root, checkpoint, chunk, store


def test_store_inputs_decode_to_the_extractor_floats_and_ids_stay_unique(generation):
    _, _, chunk, store = generation
    table = pq.read_table(chunk / "decisions", columns=["observation", "decision_phase"])
    rows, _ = extract_feature_columns(table, STANDARD_CATALOG, 160)
    np.testing.assert_array_equal(
        decode_evidence("ent", store.ent[np.arange(len(store))].reshape(-1, 45)).reshape(rows["entity_tokens"].shape),
        rows["entity_tokens"])
    np.testing.assert_array_equal(decode_evidence("cand", np.asarray(store.cand)), rows["candidate_action_tokens"])
    np.testing.assert_array_equal(decode_evidence("ctx", np.asarray(store.ctx)), rows["decision_context"])
    np.testing.assert_array_equal(np.asarray(store.offsets), rows["candidate_offsets"].astype(np.int64))
    assert len(np.unique(store.game)) == 4 and len(np.unique(store.group)) == 2


def test_reference_visits_cannot_shift_between_decision_blocks(generation, tmp_path):
    from splendor_ai.eat.features import CANDIDATE_WIDTHS, DECISION_SHAPES
    from splendor_ai.preparation.evidence.store import EvidenceStore, write_store

    _, _, chunk, _ = generation
    table = pq.read_table(chunk / "decisions", columns=["observation", "decision_phase"]).slice(0, 2)
    rows, _ = extract_feature_columns(table, STANDARD_CATALOG, 160)
    offsets = rows["candidate_offsets"].astype(np.int64)
    visits = np.arange(offsets[-1], dtype=np.float32)

    def blocks(boundary):
        for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            decision = {name: rows[name][i:i + 1] for name in DECISION_SHAPES}
            candidate = {name: rows[name][lo:hi] for name in CANDIDATE_WIDTHS}
            candidate["reference_n"] = visits[:boundary] if i == 0 else visits[boundary:]
            yield offsets[i:i + 2] - lo, decision, candidate

    dest = tmp_path / "reference"
    axis = {"reference_n": "candidate"}
    # Publishing a shifted boundary would attach visits to the wrong decision.
    with pytest.raises(ValueError, match="reference_n"):
        write_store(dest, blocks(offsets[1] - 1), "fixture", axis)
    write_store(dest, blocks(offsets[1]), "fixture", axis)
    saved = EvidenceStore(dest)
    np.testing.assert_array_equal(saved.offsets, offsets)
    np.testing.assert_array_equal(saved.reference_n, visits)


def test_concatenated_store_prefix_has_identical_training_batches(generation, tmp_path):
    from splendor_ai.preparation.evidence.store import EvidenceStore, concat
    from splendor_ai.training.window.data import Source, Window

    _, _, _, store = generation
    concat([store.directory, store.directory], tmp_path / "joined")
    joined = EvidenceStore(tmp_path / "joined", limit=len(store) + 3)
    prefix = EvidenceStore(store.directory, limit=3)
    index = np.array([0, len(store) - 1, len(store), len(store) + 2])
    separate = Window([Source(store, policy=store.qpi), Source(prefix, policy=prefix.qpi)], "cpu")
    combined = Window([Source(joined, policy=joined.qpi)], "cpu")
    expected = separate.feed(separate.gather(index))
    actual = combined.feed(combined.gather(index))
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_window_gathers_mapped_auxiliary_targets_across_limited_sources(generation, tmp_path):
    from splendor_ai.training.window.data import Window
    from splendor_ai.training.window.fit import _source

    _, _, _, store = generation

    def source(name, market):
        directory = tmp_path / name
        directory.mkdir()
        np.save(directory / "opp_market.npy", np.asarray(market, dtype=np.uint16))
        np.save(directory / "played.npy", np.array([1, 2, 3, 4], dtype=np.int16))
        np.save(directory / "opp_family.npy", np.array([0, -1, 1, 2], dtype=np.int8))
        np.save(directory / "opp_tokens.npy", np.zeros((4, 6), dtype=np.float32))
        return _source(dict(store=store.directory, policy="qpi", policy_weight=None, value_weight=None, value=None,
                            auxiliary=directory, search_weight=0.75), limit=3, heads={"opp_next": 1.0})

    left = source("left", [0, 0b101010101010, 0, 1])
    right = source("right", [0b010101010101, 0, 0xFFFF, 2])
    for item in (left, right):
        assert len(item) == 3
        assert isinstance(item.auxiliary["aux_opp_market"], np.memmap)
        assert item.auxiliary["aux_opp_market"].dtype == np.uint16

    window = Window([left, right], "cpu")
    batch = window.feed(window.gather(np.array([1, 3, 5])))
    torch.testing.assert_close(batch["aux_opp_market"], torch.tensor([0xAAA, 0x555, 0xFFFF], dtype=torch.int32))
    torch.testing.assert_close(batch["aux_opp_family"], torch.tensor([-1, 0, 1], dtype=torch.int8))


def test_targets_anchored_at_the_generator_reproduce_the_stored_target(generation):
    _, checkpoint, _, store = generation
    assert np.asarray(store.visit_share).any()
    wdl, policy = predict(load_eat_checkpoint(checkpoint), store, "cpu")
    labels = anchored_policy(store, policy, (wdl[:, 2] - wdl[:, 0]).astype(np.float64))
    assert np.abs(labels - np.asarray(store.qpi)).max() <= 1e-4


def test_calibrated_world_leaf_operators():
    from splendor_ai.arena.cells import pairing_cells
    from splendor_ai.policies.deployed import _EatOperator as EatOperator
    from splendor_ai.policies.search import parse_world_leaf_calibration, resolve_search
    from splendor_ai.sources.generation import self_play_search

    calibration = parse_world_leaf_calibration("1.1052,-0.0844")
    operator = EatOperator(64, 0, world_leaves="own", world_leaf_calibration=calibration)
    assert resolve_search(operator.search())["world_leaf_calibration"] == calibration
    assert operator.search()["world_leaf_calibration"] is not calibration
    cell, = pairing_cells("T=A@eat-wcle/1.1052,-0.0844:B@eat-wcle",
                          seed=1, cells=1, cell_pairs=2, root=5, offset=0)
    a, b = cell["searches"]
    assert a == b | {"world_leaf_calibration": calibration}
    assert a["world_leaves"] == "own" and "world_leaf_calibration" not in b
    self_play = self_play_search(64, world_leaves="own", world_leaf_calibration=calibration)
    assert resolve_search(self_play)["world_leaf_calibration"] == {"scale": 1.1052, "bias": -0.0844}
    del self_play["world_leaves"]
    with pytest.raises(ValueError, match="requires world_leaves"):
        resolve_search(self_play)


def test_generation_refuses_to_resume_uniform_chunks_as_believing_self_play(generation):
    from argparse import Namespace
    from splendor_ai.sources.generation import run_lane

    root, _, _, _ = generation
    args = Namespace(actor=root / "actors" / "G-s1", output=root, root=11, groups=2,
                     simulations=8, model_simulations=None, world_leaves=None, world_leaf_calibration=None,
                     opening_turns=16,
                     opening_temperature=1.0, full_probability=None, belief_temperature=None,
                     uniform_belief=True, forks=None, lane=0, max_chunks=1, max_decisions=None,
                     budget_seconds=60)
    run_lane(args)
    args.uniform_belief = False
    with pytest.raises(ValueError, match="does not match requested generation"):
        run_lane(args)


def test_streamed_teacher_targets_equal_the_measured_whole_store_recipe(generation, tmp_path):
    """Late-fork teacher stage, inline."""
    from splendor_ai.preparation.evidence.labels import Mix, _prestige_band as prestige_band
    from splendor_ai.training.window.recipe import GENERATION_7
    from splendor_ai.training.window.scoring import ensure_member_predictions, write_teacher

    _, checkpoint, _, store = generation
    models = [load_eat_checkpoint(checkpoint), build_eat_model(CONFIG, 5).eval()]
    caches = [ensure_member_predictions(store, None, tmp_path / f"member-{k}", "cpu", batch=64, model=model)
              for k, model in enumerate(models)]
    predictions = [(np.load(cache / "wdl.npy"), np.load(cache / "policy.npy")) for cache in caches]
    wdl, policy = (sum(column.astype(np.float64) for column in outputs) / len(models)
                   for outputs in zip(*predictions, strict=True))
    qpi = anchored_policy(store, policy, wdl[:, 2] - wdl[:, 0]).astype(np.float16).astype(np.float32)
    policy = policy.astype(np.float32).astype(np.float16).astype(np.float32)
    wdl = wdl.astype(np.float32)
    score, root = np.asarray(store.score, np.float64), np.asarray(store.root, np.float64)
    outcome = np.stack((score == 0, score == 0.5, score == 1), axis=-1).astype(np.float32)
    searched = np.stack(((1 - root) / 2, np.zeros_like(root), (1 + root) / 2), axis=-1)
    searched = np.where(np.isfinite(root)[:, None], searched, outcome).astype(np.float32)
    assert len(store) > 2 * 64
    band = prestige_band(store.progress)
    counts = np.diff(np.asarray(store.offsets, np.int64))
    split = Mix(t=(0.0, 0.15, 0.35), outcome=0.1, root=0.9, teacher=0.0, policy_weight=0.16, value_weight=0.5)
    assert len(set(band)) > 1
    for name, mix in (("generator", GENERATION_7.mixes["generator"]), ("split", split)):
        write_teacher(store, caches, mix, None, tmp_path / name, batch=64)
        t = np.repeat(np.asarray(mix.t, np.float32)[band], counts)
        np.testing.assert_array_equal(np.load(tmp_path / name / "policy.npy"),
                                      ((1 - t) * qpi + t * policy).astype(np.float16))
        np.testing.assert_array_equal(np.load(tmp_path / name / "value.npy"),
                                      mix.outcome * outcome + mix.root * searched + mix.teacher * wdl)
        for weight in ("policy_weight", "value_weight"):
            np.testing.assert_array_equal(np.load(tmp_path / name / f"{weight}.npy"),
                                          np.full(len(store), getattr(mix, weight), np.float32))
    with pytest.raises(FileExistsError):
        write_teacher(store, caches, split, None, tmp_path / "split")


def test_prepare_generation_mixes_capped_and_older_lineages_by_recipe(generation, tmp_path):
    from splendor_ai.policies.search import resolve_playout_cap, resolve_search
    from splendor_ai.preparation.evidence.store import EvidenceStore
    from splendor_ai.sources.generation import playout_cap
    from splendor_ai.training.window.calibration import calibration_holds
    from splendor_ai.training.window.generation import prepare_generation

    root, checkpoint, chunk, _ = generation
    actor = root / "actors" / "G-s1"
    cap = resolve_playout_cap(playout_cap(0.5, 4), resolve_search(self_play_search(8)))
    capped, older = tmp_path / "capped", tmp_path / "older"
    for index, seed in enumerate((41, 42)):
        generate_self_play_source(request(actor, self_play_search(8), seed, 2, cap=cap), actor,
                                  capped / f"chunk-0-{index:03d}", catalog_path=STANDARD_CATALOG,
                                  concurrent_games=4, parallel_workers=1)
    older.mkdir()
    (older / "chunk-0-000").symlink_to(chunk, target_is_directory=True)
    generate_self_play_source(request(actor, self_play_search(8), 43, 2), actor, older / "chunk-0-001",
                              catalog_path=STANDARD_CATALOG, concurrent_games=4, parallel_workers=1)
    recipe = {"mixes": {"generator": {"t": [0.0, 0.15, 0.35], "outcome": 0.1, "root": 0.9, "teacher": 0.0},
                        "fast": {"t": 0.0, "outcome": 0.1, "root": 0.75, "teacher": 0.15, "policy_weight": 0.0},
                        "older": {"t": 0.5, "outcome": 0.1, "root": 0.5, "teacher": 0.4, "policy_weight": 0.16}},
              "model": {"width": 48, "feed_forward_width": 96}, "learning_rate": 8e-4,
              "auxiliary_decay": {"from": 0.5, "floor": 0.0}}
    plan = tmp_path / "window.json"
    plan.write_text(json.dumps({
        "anchors": [str(checkpoint)],
        "lineages": [{"directory": str(capped), "role": "generator", "lanes": 1, "chunks": 2, "hold_chunks": 1},
                     {"directory": str(older), "role": "older", "lanes": 1, "chunks": 2, "hold_chunks": 1}],
        "recipe": recipe}))
    spec = json.loads(prepare_generation(plan, tmp_path / "stores", tmp_path / "targets", tmp_path / "fit",
                                         parameter_seed=1, order_seed=2, workers=1, device="cpu").read_text())
    assert spec["init"]["config"]["width"] == 48 and spec["learning_rate"] == 8e-4
    assert spec["auxiliary_decay"] == {"from": 0.5, "floor": 0.0}
    assert len(spec["train"]) == 2 and len(spec["score"]) == 2
    # World-leaf calibration reads the hold-out stores the fit scores.
    holds = calibration_holds(plan, tmp_path / "stores", tmp_path / "targets")
    assert [(name, str(store.directory)) for name, store, _, _ in holds] == [
        (item["name"], item["store"]) for item in spec["score"]]
    generator, old = (EvidenceStore(item["store"]) for item in spec["train"])
    fast = ~np.asarray(generator.full)
    assert 0 < fast.sum() < len(generator)
    weights = {name: np.load(spec["train"][0][name]) for name in ("policy_weight", "value_weight")}
    np.testing.assert_array_equal(weights["policy_weight"], np.where(fast, 0.0, 1.0).astype(np.float32))
    np.testing.assert_array_equal(weights["value_weight"], 1.0)
    value = np.load(spec["train"][0]["value"])
    score = np.asarray(generator.score, np.float64)
    outcome = np.stack((score == 0, score == 0.5, score == 1), axis=-1)
    root_value = np.asarray(generator.root, np.float64)
    searched = np.stack(((1 - root_value) / 2, np.zeros_like(root_value), (1 + root_value) / 2), axis=-1)
    searched = np.where(np.isfinite(root_value)[:, None], searched, outcome)
    # Fast turns carry teacher mass; full turns none: the value target's root share tells them apart.
    expected_root = np.where(fast, 0.75, 0.9)
    residual = value - 0.1 * outcome - expected_root[:, None] * searched
    assert np.all(np.abs(residual[~fast]) < 1e-6) and np.all(np.abs(residual[fast].sum(1) - 0.15) < 1e-5)
    np.testing.assert_array_equal(np.load(spec["train"][1]["policy_weight"]), np.float32(0.16))
    assert not np.array_equal(np.load(spec["train"][1]["policy"]), np.asarray(old.qpi, np.float16))
    # The spec is a function of the recipe: a different mix refuses the output directory.
    recipe["mixes"]["older"]["policy_weight"] = 0.25
    plan.write_text(plan.read_text().replace('"policy_weight": 0.16', '"policy_weight": 0.25'))
    with pytest.raises(ValueError, match="different fit"):
        prepare_generation(plan, tmp_path / "stores", tmp_path / "targets", tmp_path / "fit",
                           parameter_seed=1, order_seed=2, workers=1, device="cpu")


def test_prepare_generation_distills_unseen_lineages_subsets_groups_and_fits_fast_policy(generation, tmp_path):
    from splendor_ai.policies.search import resolve_playout_cap, resolve_search
    from splendor_ai.preparation.evidence.store import EvidenceStore
    from splendor_ai.sources.generation import playout_cap
    from splendor_ai.training.window.generation import prepare_generation

    root, checkpoint, _, _ = generation
    actor = root / "actors" / "G-s1"
    teacher = save_eat_checkpoint(tmp_path / "T.pt", build_eat_model(CONFIG, 4).eval())
    cap = resolve_playout_cap(playout_cap(0.5, 4), resolve_search(self_play_search(8)))
    lineages = []
    for name, role, seeds, capped, hold in (("new", "generator", (51, 52), True, 1),
                                             ("old", "older", (53, 54), True, 1),
                                             ("archive", "distill", (55, 56), False, 1)):
        for index, seed in enumerate(seeds):
            generate_self_play_source(request(actor, self_play_search(8), seed, 2, cap=cap if capped else None),
                                      actor, tmp_path / name / f"chunk-0-{index:03d}", catalog_path=STANDARD_CATALOG,
                                      concurrent_games=4, parallel_workers=1)
        lineages.append({"directory": str(tmp_path / name), "role": role, "lanes": 1, "chunks": len(seeds),
                         "hold_chunks": hold})
    plan = tmp_path / "window.json"
    plan.write_text(json.dumps({
        "anchors": [str(checkpoint)], "teachers": [str(teacher)], "lineages": lineages,
        "subset": {"fold": 1, "folds": 2},
        "recipe": {"steps": 2, "auxiliary": {"fate": 0.5, "policy_fast": 1.0},
                   "model": {key: CONFIG[key] for key in ("width", "state_layers", "attention_heads",
                                                          "feed_forward_width")}}}))
    spec = json.loads(prepare_generation(plan, tmp_path / "stores", tmp_path / "targets", tmp_path / "fit",
                                         parameter_seed=1, order_seed=2, workers=1, device="cpu").read_text())
    assert spec["steps"] == 2 and len(spec["train"]) == 3 and len(spec["score"]) == 2
    new, old, archive = (EvidenceStore(item["store"]) for item in spec["train"])
    # A distill lineage's hold-out chunk is neither trained on nor scored.
    assert len(archive) == int(json.loads((tmp_path / "archive" / "chunk-0-001" / "manifest.json").read_text())[
        "decision_count"])
    # Older playout-capped turns take the older_fast mix: no policy loss on fast turns.
    np.testing.assert_array_equal(np.load(spec["train"][1]["policy_weight"]),
                                  np.where(np.asarray(old.full), 1.0, 0.0).astype(np.float32))
    # Distilled rows are the teachers' predictions, not the anchors' or the search's.
    wdl, policy = predict(load_eat_checkpoint(teacher).eval(), archive, "cpu")
    np.testing.assert_allclose(np.load(spec["train"][2]["value"]), wdl, atol=1e-6)
    np.testing.assert_allclose(np.load(spec["train"][2]["policy"]).astype(np.float32), policy, atol=1e-3)
    np.testing.assert_array_equal(np.load(spec["train"][2]["policy_weight"]), np.float32(1.0))
    # The subset keeps whole opening groups of one parity across the window.
    groups = np.concatenate([np.asarray(store.group) for store in (new, old, archive)])
    np.testing.assert_array_equal(np.load(spec["subset"]), np.flatnonzero(groups % 2 == 1))
    report = run(spec | {"compile": False, "eval_steps": 1, "amp": "none"}, "cpu")
    fast_policy = [row["aux_policy_fast"] for row in report["history"]]
    assert fast_policy and all(np.isfinite(fast_policy)) and fast_policy[-1] > 0


def test_window_resume_restores_dropout_order_optimizer_and_ema(generation, tmp_path, monkeypatch):
    """Restart mid-pass, then cross the short last batch."""
    import lightning as L

    _, _, _, store = generation
    spec = {"name": "F", "init": {"config": CONFIG | {"dropout": 0.15}},
            "parameter_seed": 11, "order_seed": 23, "train": [{"store": str(store.directory)}],
            "limit": 11, "steps": 6, "batch": 4, "ema": 0.8, "amp": "none", "eval_steps": 2,
            "output": str(tmp_path), "threads": 1}
    save = L.Trainer.save_checkpoint

    def interrupt(trainer, path, *args, **kwargs):
        save(trainer, path, *args, **kwargs)
        raise InterruptedError("lost host after publish")

    with monkeypatch.context() as m:
        m.setattr(L.Trainer, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            run(spec, "cpu")
    resumed = run(spec, "cpu")
    scratch = tmp_path / "continuous"
    continuous = run(spec | {"output": str(scratch)}, "cpu")
    assert [row['step'] for row in resumed['curve']] == [0, 2, 4, 6]
    assert resumed['history'][0]['policy'] == continuous['history'][0]['policy']
    for filename in ('F.pt', 'F@ema.pt'):
        reference = load_eat_checkpoint(scratch / filename).state_dict()
        for name, value in load_eat_checkpoint(tmp_path / filename).state_dict().items():
            torch.testing.assert_close(value, reference[name], rtol=0, atol=0)


def test_mixed_store_batch_trains_on_its_own_legal_teacher_rows(generation):
    from splendor_ai.preparation.evidence.labels import value_targets
    from splendor_ai.training.network import EatTrainingNetwork
    from splendor_ai.training.window.data import Source, Window

    _, checkpoint, _, store = generation
    policy = np.repeat(1.0 / store.counts, store.counts).astype(np.float16)
    soft = np.tile(np.float32([0.2, 0.5, 0.3]), (len(store), 1))
    weights = np.full(len(store), 2.0, np.float32)
    weights[0] = 0.0
    window = Window([Source(store, policy=store.qpi), Source(store, soft, policy, weights)], 'cpu')
    ids = np.array([1, 3, len(store), len(store) + 2])
    network = EatTrainingNetwork(load_eat_checkpoint(checkpoint).eval())
    batch = network.prepare(window.feed(window.gather(ids)))
    objective = {'search_value_mix': None, 'value_loss_weight': 0.7}
    loss = network.losses(batch, objective, use_search_value=True)['loss']

    wdl, prior = predict(network.module, store, 'cpu')
    expected_policy = expected_value = 0.0
    for index in ids:
        teacher, row = divmod(index, len(store))
        span = slice(*store.offsets[row:row + 2])
        w, p, v = ((weights[row], policy, soft[row]) if teacher else
                   (1.0, store.qpi, value_targets(store, rows=[row])[0]))
        expected_policy -= w * np.dot(p[span].astype(np.float32), np.log(prior[span]))
        expected_value -= np.dot(v, np.log(wdl[row]))
    assert loss.item() == pytest.approx(expected_policy / 4 + 0.7 * expected_value / len(ids), abs=1e-5)


def test_window_fit_publishes_checkpoints_scores_and_a_resumable_cell(generation, tmp_path):
    root, checkpoint, _, store = generation
    report = run({"name": "F", "init": {"config": CONFIG}, "parameter_seed": 1, "order_seed": 2,
                  "train": [{"store": str(store.directory)}], "steps": 4, "batch": 16,
                  "learning_rate": 1e-3, "ema": 0.9, "amp": "none", "eval_steps": 2,
                  "monitor": [{"name": "self", "store": str(store.directory)}],
                  "score": [{"name": "self", "store": str(store.directory)}],
                  "output": str(tmp_path / "fit"), "threads": 1}, "cpu")
    assert [row["step"] for row in report["curve"]] == [0, 2, 4]
    scores = np.load(tmp_path / "fit" / "F@ema-self.npz")
    assert scores["wdl"].shape == (len(store), 3) and scores["policy"].shape == (store.offsets[-1],)
    assert not (tmp_path / "fit" / "F.state").exists()

    from splendor_ai.arena.cells import pairing_cells, play_cells, pooled

    cells = pairing_cells("T=G@4:G@raw", seed=1, cells=1, cell_pairs=2, root=5, offset=0)
    play_cells(cells, root / "actors", tmp_path / "cells", workers=1, concurrent=4, combine=1)
    archive = (tmp_path / "cells" / f"{cells[0]['name']}.npz").stat().st_mtime_ns
    play_cells(cells, root / "actors", tmp_path / "cells", workers=1, concurrent=4, combine=1)
    assert (tmp_path / "cells" / f"{cells[0]['name']}.npz").stat().st_mtime_ns == archive
    assert pooled(tmp_path / "cells", "T")["pairs"] == 2


def test_fork_continuations_start_after_the_counterfactual_choice(generation, tmp_path):
    from splendor_ai.sources.forks import build_fork_sets

    root, _, chunk, _ = generation
    actor = root / "actors" / "G-s1"
    (forks,) = build_fork_sets([chunk], tmp_path / "forks", seed=5, min_leader=0, max_leader=15,
                               min_alternative_share=0.0, set_size=8)
    states = pq.read_table(forks.root / "states").to_pylist()
    assert all(row["first_choice"] for row in states)
    source = generate_self_play_source(
        request(actor, self_play_search(8, opening_turns=0), 31, 0, forks), actor, tmp_path / "play",
        start_states=forks, catalog_path=STANDARD_CATALOG, concurrent_games=4, parallel_workers=1)
    episodes = source.episodes.to_pylist()
    decisions = pq.read_table(source.decision_parts[0], columns=["group_id", "orientation", "decision_ordinal",
                                                                "observation", "decision_phase"]).to_pylist()
    assert len(episodes) == 2 * forks.state_count
    for episode in episodes:
        start = states[episode["group_id"]]["state"]
        assert episode["start_game_ply"] == start["game_ply"]
        first = next(d for d in decisions if (d["group_id"], d["orientation"], d["decision_ordinal"])
                     == (episode["group_id"], episode["orientation"], 0))
        # First row follows the unsearched fork choice.
        assert (first["decision_phase"] == 1 and first["observation"]["game_ply"] == start["game_ply"]) or \
            first["observation"]["game_ply"] > start["game_ply"]
    with pytest.raises(ValueError, match="once"):
        generate_self_play_source(
            {**request(actor, self_play_search(8), 31, 0, forks), "group_count": "1"}, actor,
            tmp_path / "short", start_states=forks, catalog_path=STANDARD_CATALOG,
            concurrent_games=4, parallel_workers=1)


def test_reference_store_keeps_its_rows_and_attaches_a_fresh_search(generation, tmp_path):
    from splendor_ai.actors.published import open_actor
    from splendor_ai.policies.deployed import board_search
    from splendor_ai.policies.search import resolve_search
    from splendor_ai.preparation.evidence.reference import open_rows, search_reference
    from splendor_ai.training.window.metrics import decision_rows

    root, checkpoint, chunk, store = generation
    rows = open_rows(store)[1::3]
    assert len(rows) > 2
    search = resolve_search({**board_search(16), "reuse_tree": False, "proof": None})
    actor = open_actor(root / "actors" / "G-s1")
    reference = search_reference(store, [chunk], rows, actor.native, actor.artifact_ref, search,
                                 tmp_path / "reference", execution_root=7, concurrent=4, sessions=2)
    np.testing.assert_array_equal(reference.ent[np.arange(len(rows))], store.ent[rows])
    offsets = np.asarray(store.offsets)
    np.testing.assert_array_equal(np.diff(reference.offsets), offsets[rows + 1] - offsets[rows])
    np.testing.assert_array_equal(reference.cand, np.concatenate([store.cand[offsets[r]:offsets[r + 1]] for r in rows]))
    np.testing.assert_array_equal(reference.evaluator, np.asarray(store.evaluator)[rows])
    visits = np.add.reduceat(np.asarray(reference.reference_n), np.asarray(reference.offsets[:-1]))
    np.testing.assert_array_equal(visits, 16)
    # The generator's own prior scores finitely against its deeper search, row by row.
    wdl, policy = predict(load_eat_checkpoint(checkpoint), reference, "cpu")
    scored = decision_rows(reference, wdl, policy)
    assert np.isfinite(scored["kl"]).all() and (scored["kl"] >= 0).all()
    # One session reproduces the two-session draws: they follow each root's position.
    single = search_reference(store, [chunk], rows, actor.native, actor.artifact_ref, search,
                              tmp_path / "single", execution_root=7, concurrent=4)
    np.testing.assert_array_equal(single.reference_n, reference.reference_n)


def test_muon_window_resume_is_exact_and_partitions_2d_hidden_weights(generation, tmp_path, monkeypatch):
    import lightning as L

    _, _, _, store = generation
    muon_cfg = {"kind": "muon", "muon_lr": 2e-3, "momentum": 0.95, "ns_steps": 5, "head_split": True}
    spec = {
        "name": "M", "init": {"config": CONFIG}, "parameter_seed": 11, "order_seed": 23,
        "train": [{"store": str(store.directory)}], "limit": 11, "steps": 6, "batch": 4,
        "ema": 0.8, "amp": "none", "eval_steps": 2, "output": str(tmp_path), "threads": 1,
        "optimizer": muon_cfg,
    }
    save = L.Trainer.save_checkpoint

    def interrupt(trainer, path, *args, **kwargs):
        save(trainer, path, *args, **kwargs)
        raise InterruptedError("lost host after publish")

    with monkeypatch.context() as m:
        m.setattr(L.Trainer, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            run(spec, "cpu")
    resumed = run(spec, "cpu")
    scratch = tmp_path / "continuous"
    continuous = run(spec | {"output": str(scratch)}, "cpu")
    assert resumed["history"][0]["policy"] == continuous["history"][0]["policy"]
    for filename in ("M.pt", "M@ema.pt"):
        reference = load_eat_checkpoint(scratch / filename).state_dict()
        for name, value in load_eat_checkpoint(tmp_path / filename).state_dict().items():
            torch.testing.assert_close(value, reference[name], rtol=0, atol=0)


def test_native_policy_surprise_weighting_and_reanalyse_integration(generation, tmp_path):
    from splendor_ai.actors.published import open_actor
    from splendor_ai.policies.deployed import board_search
    from splendor_ai.policies.search import resolve_search
    from splendor_ai.preparation.evidence.labels import Mix, apply_surprise_weights, policy_surprise
    from splendor_ai.preparation.evidence.reanalyse import reanalyse_store
    from splendor_ai.training.window.scoring import ensure_member_predictions, write_teacher

    root, checkpoint, chunk, store = generation
    offsets = np.array([0, 2, 4], dtype=np.int64)
    target = np.array([0.9, 0.1, 0.5, 0.5], dtype=np.float32)
    prior = np.array([0.1, 0.9, 0.5, 0.5], dtype=np.float32)
    kl = policy_surprise(offsets, target, prior)
    assert kl[0] == pytest.approx(0.9 * np.log(9.0) + 0.1 * np.log(1.0 / 9.0), abs=1e-6)
    assert kl[1] == pytest.approx(0.0, abs=1e-7)
    base_w = np.array([1.0, 1.0], dtype=np.float32)
    w = apply_surprise_weights(base_w, kl, alpha=0.5, cap=4.0)
    assert w.mean() == pytest.approx(1.0, abs=1e-6) and w[0] > w[1]

    # write_teacher applies surprise weighting mean-preservingly on full rows.
    model = load_eat_checkpoint(checkpoint).eval()
    mix = Mix(t=(0.0, 0.15, 0.35), outcome=0.25, root=0.65, teacher=0.10, surprise_weight=0.5, surprise_cap=4.0)
    predictions = ensure_member_predictions(store, checkpoint, tmp_path / "surp-pred", "cpu", model=model)
    write_teacher(store, [predictions], mix, None, tmp_path / "surp", batch=64)
    pw = np.load(tmp_path / "surp" / "policy_weight.npy")
    assert pw.mean() == pytest.approx(1.0, abs=1e-5) and pw.std() > 0.0

    # reanalyse_store produces a 1:1 aligned store with fresh searched rows.
    actor = open_actor(root / "actors" / "G-s1")
    search = resolve_search({**board_search(8, 0), "reuse_tree": False, "proof": None})
    reanalysed = reanalyse_store(
        store, [chunk], actor.native, actor.artifact_ref, search, tmp_path / "reanalysed",
        execution_root=17, max_rows=4, seed=3, concurrent=4, sessions=1,
    )
    assert len(reanalysed) == len(store)
    assert int(np.asarray(reanalysed.full).sum()) == 4
    np.testing.assert_array_equal(np.asarray(reanalysed.offsets), np.asarray(store.offsets))
    # Banded 4-param world-leaf calibration parses cleanly via operator CLI.
    from splendor_ai.policies.search import parse_world_leaf_calibration
    cal4 = parse_world_leaf_calibration("1.03,-0.09,-0.11,-0.05")
    assert resolve_search(self_play_search(8, world_leaves="own", world_leaf_calibration=cal4))[
        "world_leaf_calibration"
    ] == cal4


def test_td_seat_targets_prediction_cache_normuon_warm_shrink_and_eat_v3_configs(generation, tmp_path, monkeypatch):
    import json
    import lightning as L

    from splendor_ai.bindings._cppsml import _trajectory_value_targets
    from splendor_ai.policies.search import parse_world_leaf_calibration
    from splendor_ai.preparation.evidence.labels import Mix, trajectory_value_targets
    from splendor_ai.preparation.evidence.trajectory import write_trajectory_targets
    from splendor_ai.training.window.calibration import world_leaf_calibration
    from splendor_ai.training.window.scoring import ensure_member_predictions, write_teacher

    _, checkpoint, chunk, store = generation

    # 1. Native C++ trajectory_value_targets: 3-player symmetric, interleaved games, NaN fallback & masking.
    game = np.array([10, 20, 10, 10, 10, 10, 20], dtype=np.int64)
    seat = np.array([0, 2, 0, 0, 0, 1, 2], dtype=np.uint8)
    phase = np.array([0, 0, 1, 0, 0, 0, 0], dtype=np.uint8)
    resolved = np.array([0, 0, 0, 0, 1, 0, 0], dtype=np.uint8)
    score = np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    root = np.array([0.2, 0.4, 0.0, 0.6, 1.0, np.nan, -0.5], dtype=np.float32)
    td, fut = _trajectory_value_targets(
        game, seat, phase, resolved, score, root, 0.8, np.array([1, 2], dtype=np.uint32)
    )
    # Game 10 seat 0 unresolved MAIN rows are indices [0, 3]: r_3 = (1 + 0.6)/2 = 0.8, G_3 = 1.0, G_0 = 0.2*0.8 + 0.8*1.0 = 0.96.
    assert td[0] == pytest.approx(0.96, abs=1e-6)
    assert td[3] == pytest.approx(1.0, abs=1e-6)
    assert td[2] == pytest.approx(1.0, abs=1e-6)  # CLEANUP inherits next unresolved MAIN (idx 3)
    assert td[4] == pytest.approx(1.0, abs=1e-6)  # resolved inherits score
    assert fut[0, 0] == pytest.approx(0.8, abs=1e-6) and fut[0, 1] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(fut[2]).all() and np.isnan(fut[4]).all()
    # Game 20 seat 2 (3-player seat index 2): [1, 6], r_6 = 0.25, G_6 = 0.0, G_1 = 0.2*0.25 + 0.8*0.0 = 0.05.
    assert td[1] == pytest.approx(0.05, abs=1e-6) and fut[1, 0] == pytest.approx(0.25, abs=1e-6)
    assert td[5] == pytest.approx(0.0, abs=1e-6)

    # 2. A TD- and surprise-weighted ensemble teacher mixes complete WDL distributions from the cache.
    model = load_eat_checkpoint(checkpoint).eval()
    mix = Mix(t=(0.0, 0.15, 0.35), outcome=0.0, root=0.45, td=0.45, td_lambda=0.8, teacher=0.10,
              surprise_weight=0.5, surprise_cap=4.0)
    pred_dir = ensure_member_predictions(store, checkpoint, tmp_path / "pred", "cpu", batch=64, model=model)
    write_teacher(store, [pred_dir, pred_dir], mix, None, tmp_path / "teacher", batch=32)
    np.testing.assert_allclose(np.load(tmp_path / "teacher" / "value.npy").sum(axis=1), 1.0, atol=1e-6)

    # 3. NorMuon exact interrupt/resume + warm_shrink + future_value & world_td (via value_packed) training.
    td_col, fut_col = trajectory_value_targets(store, 0.8, (4, 8))
    aux_dir = tmp_path / "aux"
    write_trajectory_targets(
        store, [chunk], aux_dir, workers=1, columns={"concealed"},
        extra={"td_value": td_col, "future_value": fut_col},
    )
    v3_cfg = {
        **CONFIG,
        "architecture": {
            "relation_bias": False, "unknown_pool": "seat_multihead", "feed_forward": "swiglu",
            "attention_gate": True, "value_residual": True, "depth_attention": True,
            "depth_readout": True, "policy_gate": True,
        },
        "value_readout": {"kind": "state_seat", "queries": 4},
    }
    normuon_cfg = {"kind": "muon", "muon_lr": 2e-3, "momentum": 0.95, "ns_steps": 5, "head_split": True,
                   "normuon": True, "normuon_beta2": 0.95}
    spec = {
        "name": "NM", "init": {"config": v3_cfg}, "parameter_seed": 17, "order_seed": 29,
        "train": [{"store": str(store.directory), "auxiliary": str(aux_dir)}],
        "limit": 11, "steps": 4, "batch": 4, "ema": 0.8, "amp": "none", "eval_steps": 2,
        "output": str(tmp_path / "nm"), "threads": 1, "optimizer": normuon_cfg,
        "auxiliary": {"future_value": 0.5, "world_td": 1.0},
    }
    save = L.Trainer.save_checkpoint

    def interrupt(trainer, path, *args, **kwargs):
        save(trainer, path, *args, **kwargs)
        raise InterruptedError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(L.Trainer, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            run(spec, "cpu")
    run(spec, "cpu")
    run(spec | {"output": str(tmp_path / "nm_cont")}, "cpu")
    for filename in ("NM.pt", "NM@ema.pt"):
        ref = load_eat_checkpoint(tmp_path / "nm_cont" / filename).state_dict()
        for k, v in load_eat_checkpoint(tmp_path / "nm" / filename).state_dict().items():
            torch.testing.assert_close(v, ref[k], rtol=0, atol=0)

    # warm_shrink deterministically interpolates checkpoint weights toward fresh seeded init.
    from splendor_ai.training.window.fit import build_initial
    base_m = load_eat_checkpoint(tmp_path / "nm" / "NM.pt")
    shrunk_m = build_initial({"checkpoint": str(tmp_path / "nm" / "NM.pt")}, seed=5, warm_shrink=0.1)
    fresh_m = build_initial({"config": base_m.config}, seed=5)
    for (k, p_s), p_b, p_f in zip(shrunk_m.named_parameters(), base_m.parameters(), fresh_m.parameters(), strict=True):
        torch.testing.assert_close(p_s, 0.9 * p_b + 0.1 * p_f, rtol=1e-6, atol=1e-6)

    # 4. 4-param known_world calibration report round-trips through parse_world_leaf_calibration.
    cal_report = world_leaf_calibration(
        tmp_path / "nm" / "NM.pt", [("h1", store, [chunk], tmp_path / "cal_conc")], device="cpu", workers=1,
        known_world=True,
    )
    assert cal_report["known_world"] is True
    assert {"scale", "bias", "two_plus_bias", "progress_bias", "affine_2p"} <= set(cal_report)
    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps({**cal_report, "two_plus_bias": -0.25, "progress_bias": -0.18}))
    parsed = parse_world_leaf_calibration(str(cal_path))
    assert parsed["two_plus_bias"] == pytest.approx(-0.25) and parsed["progress_bias"] == pytest.approx(-0.18)


def test_calibrated_roots_recover_the_outcome_scale_per_band_on_rows_they_did_not_fit():
    from types import SimpleNamespace

    from splendor_ai.preparation.evidence.labels import calibrated_roots

    rng = np.random.default_rng(5)
    rows = 60000
    truth = rng.normal(0.0, 0.9, rows)  # win-share logit the outcomes are drawn from
    shrunk = 0.7 * truth - 0.2  # what the search reports
    root = np.tanh(shrunk / 2).astype(np.float32)
    root[::97] = np.nan
    progress = np.where(np.arange(rows) < rows - 500, 2 / 15, 8 / 15).astype(np.float32)
    phase = (np.arange(rows) % 5 == 4).astype(np.uint8)
    store = SimpleNamespace(root=root, progress=progress, phase=phase, resolved=np.zeros(rows, bool),
                            score=(rng.random(rows) < 1 / (1 + np.exp(-truth))).astype(np.float32))
    out = calibrated_roots(store).astype(np.float64)
    assert np.array_equal(np.isnan(out), np.isnan(root))
    # CLEANUP rows are not fitted; they take the map of their band's MAIN rows, which undoes the shrink.
    cleanup = (progress < 7 / 15) & (phase == 1) & np.isfinite(root)
    slope, intercept = np.polyfit(shrunk[cleanup], np.log1p(out[cleanup]) - np.log1p(-out[cleanup]), 1)
    assert slope == pytest.approx(1 / 0.7, rel=0.05) and intercept == pytest.approx(0.2 / 0.7, abs=0.03)
    # A band with too few fitted decisions keeps its roots as searched.
    late = (progress > 7 / 15) & np.isfinite(root)
    np.testing.assert_array_equal(out[late], root[late].astype(np.float64))


@pytest.mark.parametrize("normuon", [False, True])
def test_batched_muon_adamw_matches_per_parameter_reference(normuon):
    import copy
    import math
    from splendor_ai.training.optimization import _build_muon_adamw as build_muon_adamw

    def ref_ns(gradient: torch.Tensor, steps: int = 5) -> torch.Tensor:
        a, b, c = 3.4445, -4.7750, 2.0315
        x = gradient.float()
        rows, cols = x.shape[-2], x.shape[-1]
        transposed = rows > cols
        if transposed:
            x = x.mT
        x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1.0e-7)
        for _ in range(steps):
            gram = x @ x.mT
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        if transposed:
            x = x.mT
        return x.to(dtype=gradient.dtype).mul_(0.2 * math.sqrt(max(rows, cols)))

    @torch.no_grad()
    def ref_step(opt):
        for group in opt.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if group["use_muon"]:
                mom, nesterov, ns = group["momentum"], group["nesterov"], group["ns_steps"]
                axis, chunks = group["split_axis"], group["split_chunks"]
                beta2 = float(group.get("normuon_beta2", 0.95))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = opt.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    buf = st["momentum_buffer"]
                    buf.lerp_(p.grad, 1.0 - mom)
                    upd = p.grad.lerp(buf, mom) if nesterov else buf
                    if chunks > 1 and axis == 0:
                        r, c = upd.shape
                        orth = ref_ns(upd.reshape(chunks, r // chunks, c), ns).reshape(r, c)
                    elif chunks > 1 and axis == 1:
                        r, c = upd.shape
                        orth = ref_ns(upd.reshape(r, chunks, c // chunks).transpose(0, 1).contiguous(), ns).transpose(0, 1).reshape(r, c)
                    else:
                        orth = ref_ns(upd, ns)
                    if group.get("normuon", False):
                        if "row_v" not in st:
                            st["row_v"] = torch.zeros((orth.shape[0], 1), dtype=torch.float32, device=orth.device)
                            st["step"] = 0
                        st["step"] = int(st["step"]) + 1
                        of = orth.float()
                        pre = of.norm().clamp_min(1.0e-12)
                        st["row_v"].mul_(beta2).add_(of.pow(2).mean(dim=-1, keepdim=True), alpha=1.0 - beta2)
                        v_hat = st["row_v"] / (1.0 - beta2 ** st["step"])
                        scaled = of / v_hat.sqrt().add_(1.0e-8)
                        orth = scaled.mul_(pre / scaled.norm().clamp_min(1.0e-12)).to(dtype=orth.dtype)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr)
            else:
                b1, b2, eps = *group["betas"], group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = opt.state[p]
                    if "step" not in st:
                        st["step"], st["exp_avg"], st["exp_avg_sq"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                    st["step"] = int(st["step"]) + 1
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    st["exp_avg"].lerp_(p.grad, 1.0 - b1)
                    st["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                    denom = (st["exp_avg_sq"].sqrt() / math.sqrt(1.0 - b2 ** st["step"])).add_(eps)
                    p.addcdiv_(st["exp_avg"], denom, value=-lr / (1.0 - b1 ** st["step"]))

    v3_cfg = {
        **CONFIG, "width": 32, "state_layers": 2, "attention_heads": 4, "feed_forward_width": 64,
        "architecture": {
            "relation_bias": False, "unknown_pool": "seat_multihead", "feed_forward": "swiglu",
            "attention_gate": True, "value_residual": True, "depth_attention": True,
            "depth_readout": True, "policy_gate": True,
        },
        "value_readout": {"kind": "state_seat", "queries": 4},
    }
    m_bat = build_eat_model(v3_cfg, 19)
    m_ref = copy.deepcopy(m_bat)
    adamw_cfg = {"learning_rate": 1e-3, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8}
    muon_cfg = {"muon_lr": 2e-3, "weight_decay": 1e-4, "momentum": 0.95, "ns_steps": 5, "head_split": True,
                "normuon": normuon, "normuon_beta2": 0.95}
    o_bat = build_muon_adamw(m_bat.named_parameters(), adamw_cfg, muon_cfg, attention_heads=4, device_type="cpu")
    o_ref = build_muon_adamw(m_ref.named_parameters(), adamw_cfg, muon_cfg, attention_heads=4, device_type="cpu")

    rng = torch.Generator().manual_seed(77)
    for step_idx in range(6):
        for p_idx, (pb, pr) in enumerate(zip(m_bat.parameters(), m_ref.parameters(), strict=True)):
            # Exercise divergent per-parameter step counts within a shared-shape bucket on step 0.
            if step_idx == 0 and p_idx == 5:
                pb.grad = pr.grad = None
                continue
            g = torch.randn(pb.shape, generator=rng) * 0.02
            pb.grad = g.clone()
            pr.grad = g.clone()
        o_bat.step()
        ref_step(o_ref)

    for (name, pb), (_, pr) in zip(m_bat.named_parameters(), m_ref.named_parameters(), strict=True):
        torch.testing.assert_close(pb, pr, rtol=0, atol=1e-6, msg=name)
    # State dict preserves exact per-parameter keys and loads legacy int AdamW steps cleanly.
    sd = o_bat.state_dict()
    for state in sd["state"].values():
        if "exp_avg" in state:
            state["step"] = int(state["step"].item())
    o_reloaded = build_muon_adamw(copy.deepcopy(m_bat).named_parameters(), adamw_cfg, muon_cfg,
                                  attention_heads=4, device_type="cpu")
    o_reloaded.load_state_dict(sd)
    for p in (p for g in o_reloaded.param_groups for p in g["params"]):
        p.grad = torch.ones_like(p) * 1e-3
    o_reloaded.step()


def test_single_pass_monitor_and_cached_prequential_packaging_are_bit_exact(generation, tmp_path):
    from splendor_ai.training.window.scoring import (
        ensure_member_predictions, monitor_models, package_score_archive, score,
    )

    _, checkpoint, _, store = generation
    m1 = load_eat_checkpoint(checkpoint).eval()
    m2 = build_eat_model(CONFIG, 9).eval()

    # Single-pass multi-model monitoring equals separate single-model passes bit-for-bit.
    (ref1,) = monitor_models([(m1, tmp_path / "ref1.npz")], store, "cpu")
    (ref2,) = monitor_models([(m2, tmp_path / "ref2.npz")], store, "cpu")
    got1, got2 = monitor_models([(m1, tmp_path / "got1.npz"), (m2, tmp_path / "got2.npz")], store, "cpu")
    assert got1 == ref1 and got2 == ref2
    for tag in ("1", "2"):
        a, b = np.load(tmp_path / f"got{tag}.npz"), np.load(tmp_path / f"ref{tag}.npz")
        np.testing.assert_array_equal(a["wdl"], b["wdl"])
        np.testing.assert_array_equal(a["policy"], b["policy"])

    # Packaging float32 pred-v1 cache equals score-evidence bit-for-bit.
    pred_dir = ensure_member_predictions(store, checkpoint, tmp_path / "pred", "cpu", model=m1)
    packaged = package_score_archive(pred_dir, tmp_path / "packaged.npz")
    score(m1, [("s", store)], tmp_path, "direct", "cpu")
    p_arc, d_arc = np.load(packaged), np.load(tmp_path / "direct-s.npz")
    np.testing.assert_array_equal(p_arc["wdl"], d_arc["wdl"])
    np.testing.assert_array_equal(p_arc["policy"], d_arc["policy"])
