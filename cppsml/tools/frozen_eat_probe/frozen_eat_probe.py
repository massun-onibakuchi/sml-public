"""Warm native frozen-EAT PUCT replay for two-seat MAIN decisions with choices.

Build once with build(directory), open each published actor once with actor(...), then
search observations at any budget. Coordinates, not batch-local indices, address the
random streams. Timing excludes input decoding, opening ONNX and reducing results.
All per-row summaries are in engine candidate order. Gap is infinite when the runner-up
has no visits. The study controls warmup, sampling, candidate support and inference.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parent
CATALOG = SOURCE.parents[1] / 'data/sml-standard-catalog-v1/catalog.json'
COLUMNS = ('move', 'prior_move', 'root', 'raw', 'gap', 'sims', 'belief_sims', 'leader_n', 'runner_n')


def build(directory: Path) -> None:
    headers = Path(importlib.util.find_spec('torch').origin).parent / 'include'
    subprocess.run(['cmake', '-S', str(SOURCE), '-B', str(directory), '-DCMAKE_BUILD_TYPE=Release',
                    f'-DPYBIND_HEADERS={headers}', f'-DPython3_EXECUTABLE={sys.executable}'], check=True)
    subprocess.run(['cmake', '--build', str(directory), '--target', '_frozen_eat_probe', '--parallel',
                    str(max(1, min(4, (os.cpu_count() or 2) - 1)))], check=True)


def actor(folder: Path, build_dir: Path):
    from splendor_ai.actors.published import open_actor
    from splendor_ai.bindings.onnx_runtime import runtime_library

    if str(build_dir) not in sys.path:
        sys.path.insert(0, str(build_dir))
    from _frozen_eat_probe import Probe

    source = open_actor(folder).native
    return Probe(str(CATALOG), source['graph'], source['law'], source['identity'],
                 str(runtime_library()), 2)


def search(model, rows, ids, budget: int, seed: int, concurrent: int = 128):
    return model.run(rows.to_reader().__arrow_c_stream__(), np.asarray(ids, np.uint64),
                     budget, seed, concurrent)
