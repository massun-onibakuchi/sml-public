from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("kaggle_prepare", ROOT / "scripts/kaggle/prepare.py")
assert spec is not None and spec.loader is not None
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    game = tmp_path / "game"
    (game / "src").mkdir(parents=True)
    _git(game, "init", "--quiet")
    _git(game, "config", "user.email", "test@example.com")
    _git(game, "config", "user.name", "test")
    (game / "src/engine.cpp").write_text("committed engine\n")
    _git(game, "add", "src/engine.cpp")
    _git(game, "commit", "--quiet", "-m", "engine")
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "--quiet")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "test")
    source = root / "splendor_ai/source.py"
    source.parent.mkdir()
    source.write_text("committed source\n")
    _git(root, "add", "splendor_ai/source.py")
    _git(root, "-c", "protocol.file.allow=always", "submodule", "add", "--quiet", str(game),
         "extern/splendor-game")
    _git(root, "commit", "--quiet", "-m", "base")
    source.write_text("edited source\n")
    (root / "extern/splendor-game/src/engine.cpp").write_text("edited engine\n")
    (root / ".gitignore").write_text("splendor_ai/local-secret.json\nsplendor_ai/build.so\n")
    (root / "splendor_ai/local-secret.json").write_text("private credential")
    (root / ".env").write_text("private credential")
    (root / "splendor_ai/build.so").write_bytes(b"local build")
    entry = root / "entry.py"
    entry.write_text("print('entry')\n")
    output = tmp_path / "stage"
    monkeypatch.setattr(prepare, "ROOT", root)
    return root, entry, output


def _run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--owner", "testowner",
                                      "--slug", "sml-test-run", *argv])
    prepare.main()


def test_staging_bundles_revision_and_worktree_trees_with_inputs_and_the_entry(
    checkout, monkeypatch, tmp_path
):
    root, entry, output = checkout
    model = tmp_path / "onnx"
    (model / "weights").mkdir(parents=True)
    (model / "manifest.json").write_text("{}\n")
    (model / "weights/model.onnx").write_bytes(b"graph")
    table = tmp_path / "bank.parquet"
    table.write_bytes(b"rows")
    _run(monkeypatch, "--tree", "base=HEAD", "--tree", "edit=WORKTREE",
         "--input", f"model={model}", "--input", f"bank={table}",
         "--entry", str(entry), "--entry-arg", "64", "--output", str(output))
    with tarfile.open(output / "dataset/source.bundle", "r:gz") as archive:
        assert set(archive.getnames()) == {
            "trees/base/splendor_ai/source.py",
            "trees/edit/splendor_ai/source.py",
            "trees/base/extern/splendor-game/src/engine.cpp",
            "trees/edit/extern/splendor-game/src/engine.cpp",
            "inputs/model/manifest.json",
            "inputs/model/weights/model.onnx",
            "inputs/bank/bank.parquet",
            "entry.py",
            "run.json",
        }

        def read(name):
            return archive.extractfile(name).read()

        assert read("trees/base/splendor_ai/source.py") == b"committed source\n"
        assert read("trees/edit/splendor_ai/source.py") == b"edited source\n"
        assert read("trees/base/extern/splendor-game/src/engine.cpp") == b"committed engine\n"
        assert read("trees/edit/extern/splendor-game/src/engine.cpp") == b"edited engine\n"
        assert read("inputs/model/weights/model.onnx") == b"graph"
        assert read("entry.py") == entry.read_bytes()
        run = json.loads(read("run.json"))
    assert run["trees"] == ["base", "edit"]
    assert run["inputs"] == {"model": "inputs/model", "bank": "inputs/bank/bank.parquet"}
    assert run["entry_args"] == ["64"]
    kernel = json.loads((output / "kernel/kernel-metadata.json").read_text())
    assert kernel["is_private"] is True
    assert kernel["enable_gpu"] is True
    assert kernel["dataset_sources"] == ["testowner/sml-test-run-source"]


def test_native_run_uses_named_kaggle_mounts_without_python_setup(checkout, monkeypatch, tmp_path):
    _, entry, stage = checkout
    entry.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "corpus, generation, output = map(Path, sys.argv[1:])\n"
        "assert Path('splendor_ai/source.py').read_text() == 'committed source\\n'\n"
        "assert not Path.cwd().parents[2].joinpath('venv').exists()\n"
        "output.joinpath('joined.txt').write_text(\n"
        "    corpus.read_text() + generation.joinpath('source.bundle').read_text())\n"
    )
    _run(monkeypatch, "--tree", "base=HEAD", "--device", "cpu",
         "--input", f"script={entry}", "--kaggle-dataset", "corpus=data/shared:rows.txt",
         "--kernel-output", "generation=data/shared:sml-run",
         "--native-entry", str(ROOT / "scripts/kaggle/python_entry.py"),
         "--entry-arg={input:script}", "--entry-arg={input:corpus}",
         "--entry-arg={input:generation}", "--entry-arg={output}", "--output", str(stage))
    kernel = json.loads((stage / "kernel/kernel-metadata.json").read_text())
    mounts = tmp_path / "mounts"
    source, corpus = [mounts / "datasets" / ref for ref in kernel["dataset_sources"]]
    generation, = [mounts / "notebooks" / ref / "sml-run" for ref in kernel["kernel_sources"]]
    for mount in (source, corpus, generation):
        mount.mkdir(parents=True)
    shutil.copyfile(stage / "dataset/source.bundle", source / "source.bundle")
    (corpus / "rows.txt").write_text("kaggle dataset\n")
    (generation / "source.bundle").write_text("saved output\n")
    output = tmp_path / "results"
    subprocess.run(
        [sys.executable, str(stage / "kernel" / kernel["code_file"]),
         "--input-root", str(mounts), "--work-root", str(tmp_path / "work"),
         "--output-root", str(output)],
        check=True, timeout=20,
    )
    assert (output / "joined.txt").read_text() == "kaggle dataset\nsaved output\n"


@pytest.mark.parametrize("path", ["splendor_ai/new_module.py", "extern/splendor-game/src/new.cpp"])
def test_staging_rejects_untracked_source_before_publishing(checkout, monkeypatch, capsys, path):
    root, entry, output = checkout
    (root / path).write_text("new source\n")
    with pytest.raises(SystemExit, match="2"):
        _run(monkeypatch, "--tree", "edit=WORKTREE", "--entry", str(entry),
             "--output", str(output))
    assert path in capsys.readouterr().err
    assert not output.exists()


def test_staging_rejects_tracked_symlink_before_publishing(checkout, monkeypatch):
    root, entry, output = checkout
    link = root / "splendor_ai/linked-secret.py"
    link.symlink_to(root / ".env")
    _git(root, "add", "splendor_ai/linked-secret.py")
    with pytest.raises(SystemExit, match="2"):
        _run(monkeypatch, "--tree", "edit=WORKTREE", "--entry", str(entry),
             "--output", str(output))
    assert not output.exists()


def test_staging_rejects_symlinked_input_before_publishing(checkout, monkeypatch, tmp_path):
    root, entry, output = checkout
    model = tmp_path / "onnx"
    model.mkdir()
    (model / "credentials.json").symlink_to(root / ".env")
    with pytest.raises(SystemExit, match="2"):
        _run(monkeypatch, "--tree", "edit=WORKTREE", "--input", f"model={model}",
             "--entry", str(entry), "--output", str(output))
    assert not output.exists()


def test_staging_rejects_entry_arg_under_excluded_tree_path(checkout, monkeypatch, capsys):
    root, entry, output = checkout
    with pytest.raises(SystemExit, match="2"):
        _run(
            monkeypatch,
            "--tree", "edit=WORKTREE",
            "--entry", str(entry),
            "--entry-arg={tree}/artifacts/experiments/study/run.py",
            "--output", str(output),
        )
    assert "--input NAME=PATH" in capsys.readouterr().err
    assert not output.exists()

    _run(
        monkeypatch,
        "--tree", "edit=WORKTREE",
        "--entry", str(entry),
        "--entry-arg={tree}/splendor_ai/source.py",
        "--output", str(output),
    )
    assert output.is_dir()
