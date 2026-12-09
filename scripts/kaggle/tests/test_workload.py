from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import types

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _module():
    spec = importlib.util.spec_from_file_location(
        "kaggle_workload", ROOT / "scripts/kaggle/workload.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


workload = _module()


def _bundle(path: Path, *members: tarfile.TarInfo) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for member in members:
            data = b"x" * member.size if member.isfile() else None
            archive.addfile(member, io.BytesIO(data) if data is not None else None)
    return path


def _file(name: str) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = 1
    return info


def _link(name: str, target: str, kind: bytes) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = target
    return info


def test_bundle_extracts_regular_tree(tmp_path):
    directory = tarfile.TarInfo("trees")
    directory.type = tarfile.DIRTYPE
    bundle = _bundle(tmp_path / "source.bundle", directory, _file("trees/a/x.py"))
    workload.extract_bundle(bundle, tmp_path / "out")
    assert (tmp_path / "out/trees/a/x.py").read_bytes() == b"x"


@pytest.mark.parametrize(
    "member",
    [
        _link("inside", "run.json", tarfile.SYMTYPE),
        _link("escape", "../../etc/passwd", tarfile.SYMTYPE),
        _link("hard", "run.json", tarfile.LNKTYPE),
    ],
    ids=["symlink", "escaping-symlink", "hardlink"],
)
def test_bundle_rejects_links_before_writing(tmp_path, member):
    bundle = _bundle(tmp_path / "source.bundle", _file("run.json"), member)
    with pytest.raises(ValueError, match="not a regular file"):
        workload.extract_bundle(bundle, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_bundle_rejects_path_escaping_destination(tmp_path):
    bundle = _bundle(tmp_path / "source.bundle", _file("../escape.py"))
    with pytest.raises(tarfile.FilterError):
        workload.extract_bundle(bundle, tmp_path / "out")
    assert not (tmp_path / "escape.py").exists()


def test_environment_blocks_pythonpath_and_user_site_shadowing(tmp_path):
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "sml_shadow_probe.py").write_text("")
    contaminated = {
        **os.environ,
        "PYTHONPATH": str(shadow),
        "PYTHONUSERBASE": str(tmp_path / "userbase"),
        "VIRTUAL_ENV": str(tmp_path / "other-venv"),
        "UV_PROJECT_ENVIRONMENT": str(tmp_path / "other-venv"),
    }
    environment = workload.isolated_environment(contaminated, tmp_path / "work")
    script = (
        "import importlib.util, site, sys;"
        "sys.exit(importlib.util.find_spec('sml_shadow_probe') is not None"
        " or site.ENABLE_USER_SITE)"
    )
    subprocess.run([sys.executable, "-c", script], env=environment, check=True)


def _run_probe(monkeypatch, tmp_path, device, providers, source_root=ROOT):
    onnxruntime = types.ModuleType("onnxruntime")
    onnxruntime.__version__ = "test"
    onnxruntime.get_available_providers = lambda: list(providers)
    monkeypatch.setitem(sys.modules, "onnxruntime", onnxruntime)
    namespace = {"__name__": "kaggle_probe"}
    exec(workload.PROBE, namespace)
    output = tmp_path / "runtime-probe.json"
    namespace["probe"](device, str(source_root), str(output))
    return output


def test_probe_rejects_package_outside_its_tree(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="splendor_ai imported from"):
        _run_probe(monkeypatch, tmp_path, "cpu", ["CPUExecutionProvider"], source_root=tmp_path)


def test_probe_fails_before_the_entry_when_tensorrt_is_unavailable(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="TensorRT requested but unavailable"):
        _run_probe(monkeypatch, tmp_path, "tensorrt", ["CPUExecutionProvider"])
    assert not (tmp_path / "runtime-probe.json").exists()


def test_dataset_mount_falls_back_to_slug_layout_and_lists_mounts_when_missing(tmp_path, monkeypatch):
    fallback = tmp_path / "mounts/sml-run-source/source.bundle"
    fallback.parent.mkdir(parents=True)
    fallback.write_bytes(b"bundle")
    assert workload._resolve_dataset_path(
        tmp_path / "mounts", "owner/sml-run-source/source.bundle"
    ) == tmp_path / "mounts/owner/sml-run-source/source.bundle"
    assert workload._resolve_dataset_path(
        tmp_path / "mounts", "datasets/owner/sml-run-source/source.bundle"
    ) == fallback

    empty_mounts = tmp_path / "other"
    (empty_mounts / "unrelated/file.txt").parent.mkdir(parents=True)
    (empty_mounts / "unrelated/file.txt").write_text("hi")
    monkeypatch.setattr(
        sys,
        "argv",
        ["workload.py", "--input-root", str(empty_mounts),
         "--work-root", str(tmp_path / "work"), "--output-root", str(tmp_path / "out")],
    )
    with pytest.raises(FileNotFoundError, match=r"unrelated/file\.txt"):
        workload.main("owner/sml-run-source")
