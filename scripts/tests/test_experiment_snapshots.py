import tarfile

import pytest

from scripts.experiment_snapshots import merge_units, restore_archive, snapshot_delta


def test_failed_retry_restores_successful_outputs_on_a_fresh_host(tmp_path):
    base = tmp_path / "host"
    work, units = base / "work", base / "units"
    work.mkdir(parents=True)
    output = work / "generation/model.bin"
    output.parent.mkdir()
    output.write_bytes(b"incomplete")
    retained = work / "generation/source.bin"
    retained.write_bytes(b"complete-source")
    snapshot_delta(work, units / "fit/receipts/first/partial", {})
    fresh = tmp_path / "fresh"
    merge_units(units, fresh)
    assert not (fresh / "generation/model.bin").exists()

    published = merge_units(units, work)
    output.write_bytes(b"complete-model")
    snapshot_delta(work, units / "fit/work", published)
    (units / "fit/.merged").write_text("stale marker from an earlier host")
    archive = tmp_path / "success.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(units / "fit", arcname="units/fit")
    restored = tmp_path / "replacement"
    restore_archive(archive, restored)
    merge_units(restored / "units", restored / "work")
    merge_units(restored / "units", restored / "work")
    assert (restored / "work/generation/model.bin").read_bytes() == b"complete-model"
    assert (restored / "work/generation/source.bin").read_bytes() == b"complete-source"


def test_snapshot_replaces_preexisting_retry_bytes_and_excludes_resume_state(tmp_path):
    work, target = tmp_path / "work", tmp_path / "snapshot/work"
    work.mkdir()
    (work / "model.bin").write_bytes(b"first")
    snapshot_delta(work, target, {})
    (work / "model.bin").write_bytes(b"replacement")
    interval = work / "fit/checkpoints/checkpoint-000000000100/checkpoint.ckpt"
    interval.parent.mkdir(parents=True)
    interval.write_bytes(b"resume state")
    weights = work / "fit/checkpoints/ema.pt"
    weights.write_bytes(b"product")
    scratch = work / "run/commits/.00042.k3j/state.pt"
    scratch.parent.mkdir(parents=True)
    scratch.write_bytes(b"half-written")
    snapshot_delta(work, target, {})
    assert (target / "model.bin").read_bytes() == b"replacement"
    assert not (target / "fit/checkpoints/checkpoint-000000000100").exists()
    assert (target / "fit/checkpoints/ema.pt").read_bytes() == b"product"
    assert not (target / "run").exists()


def test_restore_rejects_conflicting_unit_bytes_before_overlay(tmp_path):
    existing = tmp_path / "base/units/fit/work/model.bin"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"published")
    incoming = tmp_path / "incoming/units/fit/work/model.bin"
    incoming.parent.mkdir(parents=True)
    incoming.write_bytes(b"different")
    archive = tmp_path / "incoming.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(incoming, arcname="units/fit/work/model.bin")
    with pytest.raises(ValueError, match="snapshots disagree"):
        restore_archive(archive, tmp_path / "base")
    assert existing.read_bytes() == b"published"


def test_merge_rejects_disagreement_between_different_units(tmp_path):
    units = tmp_path / "units"
    for uid, value in (("first", b"one"), ("second", b"two")):
        path = units / uid / "work/shared.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(value)
    with pytest.raises(ValueError, match="snapshots disagree"):
        merge_units(units, tmp_path / "work")


def test_nested_loop_projection_does_not_conflict_between_units(tmp_path):
    units = tmp_path / "units"
    for uid, value in (("first", b"one"), ("second", b"two")):
        work = tmp_path / uid
        projection = work / "lineages/L/loop/id/logs/loop/events"
        projection.parent.mkdir(parents=True)
        projection.write_bytes(value)
        model = work / f"lineages/L/loop/id/models/{uid}"
        model.parent.mkdir(parents=True)
        model.write_bytes(value)
        snapshot_delta(work, units / uid / "work", {})
    restored = tmp_path / "restored"
    merge_units(units, restored)
    assert (restored / "lineages/L/loop/id/models/first").read_bytes() == b"one"
    assert (restored / "lineages/L/loop/id/models/second").read_bytes() == b"two"
    assert not (restored / "lineages/L/loop/id/logs/loop").exists()


def test_restore_ignores_appledouble_work_files(tmp_path):
    source = tmp_path / "source"
    model = source / "units/fit/work/actor/model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"model")
    (model.parent / "._model.onnx").write_bytes(b"metadata")
    archive = tmp_path / "output.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(source / "units", arcname="units")
    base = tmp_path / "base"
    restore_archive(archive, base)
    merge_units(base / "units", base / "work")
    assert (base / "work/actor/model.onnx").read_bytes() == b"model"
    assert not (base / "work/actor/._model.onnx").exists()
