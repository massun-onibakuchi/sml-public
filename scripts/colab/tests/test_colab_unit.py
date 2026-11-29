"""`scripts/colab/unit.py` publication rules, with real short subprocesses.

A unit publishes what its command added to `work/` only when it succeeded, or when it
timed out and declared its committed progress recoverable; failed progress stays attempt
evidence and is never restored as work by a later unit.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _module():
    spec = importlib.util.spec_from_file_location("colab_unit", ROOT / "scripts/colab/unit.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


unit = _module()

# Writes `work/<name>` then sleeps `seconds`, then exits with `code`.
_PROGRAM = (
    "import sys, time, pathlib; "
    "pathlib.Path(sys.argv[1], sys.argv[2]).write_text('done'); "
    "time.sleep(float(sys.argv[3])); sys.exit(int(sys.argv[4]))"
)


def _run(base: Path, unit_id: str, *, sleep: float, code: int, seconds: float, partial_ok: bool):
    command = ["{python}", "-c", _PROGRAM, "{work}", f"{unit_id}.txt", str(sleep), str(code)]
    return unit.run_unit(base, unit_id, seconds, command, provider="cpu",
                         partial_ok=partial_ok, python=sys.executable)


@pytest.fixture
def base(tmp_path: Path) -> Path:
    (tmp_path / "repo").mkdir()
    return tmp_path


@pytest.mark.parametrize(
    ("sleep", "code", "seconds", "partial_ok", "status", "published"),
    [
        (0.0, 0, 30.0, False, "succeeded", True),
        (0.0, 3, 30.0, True, "failed", False),
        (30.0, 0, 1.0, True, "partial", True),
        (30.0, 0, 1.0, False, "timed_out", False),
    ],
)
def test_only_successful_or_declared_recoverable_progress_is_published(
    base: Path, sleep, code, seconds, partial_ok, status, published
) -> None:
    (base / "work/inputs").mkdir(parents=True)
    (base / "work/inputs/weights").write_bytes(b"checkpoint")
    assert _run(base, "first", sleep=sleep, code=code, seconds=seconds, partial_ok=partial_ok) == status
    snapshot = base / "units/first/work/first.txt"
    assert snapshot.exists() == published
    assert not list((base / "units/first").rglob("weights"))
    if not published:
        assert list((base / "units/first/receipts").glob("*/partial/first.txt"))
    # A later unit restores exactly the published work before its own command runs.
    (base / "work/first.txt").unlink()
    assert _run(base, "second", sleep=0.0, code=0, seconds=30.0, partial_ok=False) == "succeeded"
    assert (base / "work/first.txt").exists() == published
    assert sorted(p.name for p in (base / "units/second/work").iterdir()) == ["second.txt"]
