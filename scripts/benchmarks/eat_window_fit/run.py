"""One bounded Colab unit. Run after the GPU-scale study's store stage.

The experiment-only patch is the packed-varlen candidate from 516c8e1730. Apply it to
an isolated Python package copy, never to the study checkout. All three arms use the
same locally built native extension; only the Python fitting code differs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WINDOW = ('train4-1', 'train4-2', 'train3-1', 'train3-2')


def candidate(scratch: Path) -> Path:
    tree = scratch / 'varlen'
    shutil.copytree(ROOT / 'splendor_ai', tree / 'splendor_ai',
                    ignore=shutil.ignore_patterns('__pycache__', '*.cpp'))
    (tree / 'cppsml').symlink_to(ROOT / 'cppsml', target_is_directory=True)
    subprocess.run(['git', 'apply', '--no-index', str(HERE / 'varlen.patch')], cwd=tree,
                   env={**os.environ, 'GIT_CEILING_DIRECTORIES': str(scratch)}, check=True)
    return tree


def run_cell(tree, scratch, stores, out, width, arm, timeout):
    name = f'{width}x6-{arm}'
    work = out / name
    work.mkdir()
    argv = [sys.executable, str(HERE / 'cell.py'), arm, str(width), str(scratch), str(work),
            *(str(stores / name) for name in WINDOW)]
    env = dict(os.environ, PYTHONPATH=str(tree), TORCHINDUCTOR_COMPILE_THREADS='4',
               TORCHINDUCTOR_CACHE_DIR=str(scratch / 'inductor'), TRITON_CACHE_DIR=str(scratch / 'triton'))
    with (work / 'cell.log').open('w') as log:
        child = subprocess.Popen(argv, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            code = child.wait(timeout=timeout)
        finally:
            # Includes Inductor's compile workers and the utilization sampler, even on timeout
            # or unit.py's SIGTERM. Do not leave a CUDA context active in the study's allocation.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    if code:
        raise RuntimeError(f'exit {code}: ' + (work / 'cell.log').read_text()[-2000:])
    return json.loads((work / 'metrics.json').read_text())


def main() -> None:
    deadline = time.monotonic() + 39 * 60  # leave margin for cleanup and reporting
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--stores', type=Path, default=Path('/content/stores-gpu'))
    args = parser.parse_args()
    stores = args.stores.resolve()
    missing = [s for s in WINDOW if not (stores / s / 'evidence.json').is_file()]
    if missing:
        raise FileNotFoundError(f'run the study store stage first: missing {missing} under {stores}')
    out = args.work.resolve() / 'eat-fit-perf'
    out.mkdir(parents=True, exist_ok=True)
    # Isolate retries from older cell outputs, including interrupted attempts.
    run = out / str(time.time_ns())
    run.mkdir()
    results, failures = {}, {}
    def terminate(sig, frame):
        raise SystemExit(128 + sig)
    signal.signal(signal.SIGTERM, terminate)
    with tempfile.TemporaryDirectory(prefix='eat-fit-perf-') as tmp:
        scratch = Path(tmp)
        alt = candidate(scratch)
        # Eager writes paired gradient references. Give the two compilations equal
        # opportunities with the time remaining after the four eager/varlen runs.
        for arm in ('eager', 'varlen', 'compile'):
            for width in (256, 384):
                name = f'{width}x6-{arm}'
                remaining = deadline - time.monotonic()
                budget = (remaining / (2 if width == 256 else 1) if arm == 'compile'
                          else min(remaining, 240))
                try:
                    if budget <= 0:
                        raise TimeoutError('unit deadline')
                    print(f'{name}: {budget:.0f}s available', flush=True)
                    results[name] = run_cell(alt if arm == 'varlen' else ROOT, scratch, stores,
                                             run, width, arm, budget)
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    failures[name] = str(exc)
                    print(f'{name}: {exc}', file=sys.stderr, flush=True)
                (run / 'summary.json').write_text(json.dumps(dict(results=results, failures=failures),
                                                             indent=2, allow_nan=False) + '\n')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
