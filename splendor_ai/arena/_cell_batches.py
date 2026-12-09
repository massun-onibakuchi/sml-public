"""Run resolved arena batches inline or on device-isolated interpreters."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from splendor_ai.artifacts.output import replace_json


def play_gpu_lanes(cells: list[dict], actors: Path, results: Path, gpus: int, options: dict) -> None:
    combine = options['combine']
    if len({c['name'] for c in cells}) != len(cells):
        raise ValueError('parallel arena cells must have distinct output names')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    batches = (len(cells) + combine - 1) // combine
    count = min(gpus, batches)
    devices = ([str(i) for i in range(count)] if mask is None else
               [d.strip() for d in mask.split(',')][:count])
    if len(set(devices)) != count or any(not d or d == '-1' for d in devices):
        raise ValueError(f'{count} arena lanes requested with CUDA_VISIBLE_DEVICES={mask!r}')
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else []
    options = {**options, 'catalog': str(options['catalog'])}
    with ExitStack() as stack:
        children = []
        for lane, device in enumerate(devices):
            assigned = [c for start in range(lane * combine, len(cells), count * combine)
                        for c in cells[start:start + combine]]
            child = stack.enter_context(subprocess.Popen(
                [sys.executable, '-m', 'splendor_ai.arena._cell_batches'], stdin=subprocess.PIPE, text=True,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': device}))
            stack.callback(child.terminate)
            # Divide the caller's affinity rather than giving each native task pool the entire host.
            share = (cpus[lane::count] or [cpus[lane % len(cpus)]]) if cpus else []
            with child.stdin as stream:
                json.dump([assigned, str(actors), str(results), options, share], stream)
            children.append(child)
        for child in children:
            if code := child.wait():
                raise subprocess.CalledProcessError(code, child.args)


def play_batches(pending: list[dict], models: dict, results: Path, *, workers: int | None,
                 concurrent: int | None, combine: int, leaf_batch: int, catalog: Path | str,
                 provider: str) -> None:
    from splendor_ai.arena.play import InitialSetupMatchup, play_initial_setup_matchups
    from splendor_ai.arena.statistics import pair_statistics
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.bindings import ARENA_WORK_FIELDS, RAW_POLICY_CONTRACT, SEARCH_POLICY_CONTRACT
    from splendor_ai.policies.deployed import MAX_GAME_PLIES

    def policy(model: dict, settings: dict | None, belief: dict | None) -> dict:
        if settings is None:
            return {"contract": RAW_POLICY_CONTRACT, "model": model, "selection": "greedy",
                    "exploration": None, "proof": None}
        searched = {"contract": SEARCH_POLICY_CONTRACT, "model": model, "search": settings}
        return searched if belief is None else {**searched, "belief": belief}

    by_digest = {m.artifact_ref["payload_sha256"]: m for m in models.values()}
    for begin in range(0, len(pending), combine):
        chunk = pending[begin: begin + combine]
        started = time.monotonic()
        played = play_initial_setup_matchups(
            [InitialSetupMatchup(*(policy(m, s, b) for m, s, b in zip(
                c["models"], c["searches"], c.get("beliefs", [None, None]), strict=True)),
                                 root=c["root"], pairs=c["pairs"]) for c in chunk],
            by_digest, max_game_plies=MAX_GAME_PLIES, catalog_path=catalog, workers=workers,
            concurrent=concurrent, leaf_batch=leaf_batch)
        wall = time.monotonic() - started
        for cell, games in zip(chunk, played, strict=True):
            archive = results / f"{cell['name']}.npz"
            scores = games.write_archive(archive)
            replace_json(
                results / f"{cell['name']}.json",
                {
                    **cell, "archive_sha256": sha256_file(archive), **pair_statistics(scores),
                    "aggregate": games.aggregate(), "work": games.work_summary(),
                    "work_by_player": games.work.sum(axis=(0, 1)).tolist(),
                    "work_fields": list(ARENA_WORK_FIELDS),
                    "run": {"cells": [c["name"] for c in chunk], "wall_seconds": wall,
                            "pairs": sum(c["pairs"] for c in chunk), "workers": workers,
                            "concurrent": concurrent, "provider": provider},
                },
                indent=1,
                sort_keys=True,
            )
            print(cell["name"], round(float(scores.mean()), 4), flush=True)
        print("run", len(chunk), "cells", sum(c["pairs"] for c in chunk), "pairs", round(wall, 1), "s",
              flush=True)


def _main() -> None:
    cells, actors, results, options, cpus = json.load(sys.stdin)
    if cpus:
        os.sched_setaffinity(0, cpus)
    from splendor_ai.actors.published import open_actor

    labels = {p[0] for c in cells for p in c['players']}
    models = {label: open_actor(Path(actors) / label) for label in labels}
    play_batches(cells, models, Path(results), **options)


if __name__ == '__main__':
    _main()
