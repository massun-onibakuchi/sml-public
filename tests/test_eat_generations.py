"""A generation end to end: chunked self-play by a candidate-pool actor, its evidence store,
targets anchored at the generator, a window fit and a resumable strength cell."""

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
from splendor_ai.preparation.evidence.labels import anchored_policy
from tests.helpers import decode_evidence
from splendor_ai.training.window.fit import run
from splendor_ai.training.window.scoring import predict
from splendor_ai.sources.generation import request
from splendor_ai.sources.self_play import generate_self_play_source

CONFIG = {"contract": EAT_MODEL_CONTRACT, "width": 32, "state_layers": 1, "attention_heads": 4,
          "feed_forward_width": 64, "dropout": 0.0,
          "value_readout": {"kind": "candidate_pool", "heads": 4}}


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
    generate_self_play_source(request(actor, 8, 11, 2), actor, chunk, catalog_path=STANDARD_CATALOG,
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


def test_targets_anchored_at_the_generator_reproduce_the_stored_target(generation):
    _, checkpoint, _, store = generation
    assert np.asarray(store.visit_share).any()
    wdl, policy = predict(load_eat_checkpoint(checkpoint), store, "cpu")
    labels = anchored_policy(store, policy, (wdl[:, 2] - wdl[:, 0]).astype(np.float64))
    assert np.abs(labels - np.asarray(store.qpi)).max() <= 1e-4


def test_window_resume_restores_dropout_order_optimizer_and_ema(generation, tmp_path, monkeypatch):
    """Restart inside a pass, then cross its boundary (including its short last batch)."""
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
