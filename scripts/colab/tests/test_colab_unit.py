"""Publish work on success or a timeout declared recoverable. Failed outputs remain attempt
evidence, never restored work."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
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

_PROGRAM = (
    "import os, sys, time, pathlib; "
    "dst = pathlib.Path(sys.argv[1], sys.argv[2]); "
    "tmp = dst.with_suffix('.tmp'); tmp.write_text('done'); os.replace(tmp, dst); "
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
    base: Path, monkeypatch: pytest.MonkeyPatch, sleep, code, seconds, partial_ok, status, published
) -> None:
    (base / "work/inputs").mkdir(parents=True)
    (base / "work/inputs/weights").write_bytes(b"checkpoint")
    if sleep > 0:
        # Fire the real subprocess timeout only after the fixture has atomically written progress.
        real_popen = subprocess.Popen
        marker = base / "work/first.txt"

        def synchronized_popen(args, *pargs, **kwargs):
            proc = real_popen(args, *pargs, **kwargs)
            if isinstance(args, list) and args[:1] == [sys.executable]:
                real_wait = proc.wait
                synced = False

                def wait(timeout=None):
                    nonlocal synced
                    if not synced and timeout is not None:
                        synced = True
                        limit = time.monotonic() + 30.0
                        while not marker.exists():
                            if time.monotonic() >= limit:
                                raise AssertionError("fixture did not write progress before wait cap")
                            time.sleep(0.01)
                        return real_wait(timeout=0.05)
                    return real_wait(timeout=timeout)

                proc.wait = wait  # type: ignore[method-assign]
            return proc

        with monkeypatch.context() as scoped:
            scoped.setattr(unit.subprocess, "Popen", synchronized_popen)
            actual = _run(base, "first", sleep=sleep, code=code, seconds=seconds, partial_ok=partial_ok)
    else:
        actual = _run(base, "first", sleep=sleep, code=code, seconds=seconds, partial_ok=partial_ok)
    assert actual == status
    snapshot = base / "units/first/work/first.txt"
    assert snapshot.exists() == published
    assert not list((base / "units/first").rglob("weights"))
    if not published:
        assert list((base / "units/first/receipts").glob("*/partial/first.txt"))
    (base / "work/first.txt").unlink()
    assert _run(base, "second", sleep=0.0, code=0, seconds=30.0, partial_ok=False) == "succeeded"
    assert (base / "work/first.txt").exists() == published
    assert sorted(p.name for p in (base / "units/second/work").iterdir()) == ["second.txt"]
