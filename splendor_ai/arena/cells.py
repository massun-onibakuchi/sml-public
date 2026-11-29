"""Head-to-head strength cells: a pairing of two actors cut into resumable cells of fresh,
seat-swapped initial setups, scored for player A.

A pairing `ID=A@BUDGET:B@BUDGET` (a budget omitted takes `--budget`) plays actor `A-s<seed>`
against `B-s<seed>` with the deployed board search (PUCT, c_puct .75, FPU 0,
tree reuse, endgame proof, CLEANUP minimum) at each player's simulation budget, or the raw
policy's first maximum for budget `raw`. Cell `k` plays `pairs` pairs from root
`root + offset + 7 k + seed`, so cells pool, never share openings, and a rerun resumes the cells
whose game archive is intact. Each cell writes `<name>.npz` (pair scores and per-game columns)
and `<name>.json` (inputs, statistics, work and wall time).

    python -m splendor_ai.arena.cells --actors DIR --results DIR --seed 1 \\
        --pairing A1=NEW@512:INC@512 --cells 10 --cell-pairs 250 --root 2026112700 --offset 1000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.policies.deployed import MAX_GAME_PLIES, board_search


def search(budget: int | None) -> dict | None:
    if budget is None:
        return None
    return board_search(budget)


def _player(text: str, budget: int) -> tuple[str, int | None]:
    label, _, value = text.partition("@")
    if not value:
        return label, budget
    return label, None if value == "raw" else int(value)


def pairing_cells(pairing: str, *, seed: int, cells: int, cell_pairs: int, root: int, offset: int,
                  budget: int = 512) -> list[dict]:
    ident, _, players = pairing.partition("=")
    a, _, b = players.partition(":")
    (a, budget_a), (b, budget_b) = _player(a, budget), _player(b, budget)
    return [{"name": f"{ident}-{a}-vs-{b}-c{k:02d}-s{seed}", "pairing": ident, "seed": seed,
             "players": [[f"{a}-s{seed}", budget_a], [f"{b}-s{seed}", budget_b]],
             "root": root + offset + 7 * k + seed, "pairs": cell_pairs, "cell": k}
            for k in range(cells)]


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    temporary.replace(path)


def _completed(path: Path, cell: dict) -> bool:
    from splendor_ai.artifacts.identity import sha256_file

    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    differences = [k for k, v in cell.items() if k not in saved or saved[k] != v]
    archive = path.with_suffix(".npz")
    if not archive.is_file() or saved.get("archive_sha256") != sha256_file(archive):
        differences.append("game archive")
    if differences:
        raise ValueError(f"cannot resume {path}: mismatch or missing {', '.join(differences)}")
    return True


def play_cells(selected: list[dict], actors: Path, results: Path, *, workers: int | None,
               concurrent: int | None, combine: int, leaf_batch: int = 1,
               catalog: Path = STANDARD_CATALOG) -> None:
    from splendor_ai.actors.published import open_actor
    from splendor_ai.arena.play import InitialSetupMatchup, play_initial_setup_matchups
    from splendor_ai.arena.statistics import pair_statistics
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.bindings import ARENA_WORK_FIELDS, RAW_POLICY_CONTRACT, SEARCH_POLICY_CONTRACT
    from splendor_ai.bindings.onnx_runtime import execution_info

    results.mkdir(parents=True, exist_ok=True)
    labels = sorted({p[0] for c in selected for p in c["players"]})
    models = {label: open_actor(actors / label) for label in labels}
    info = execution_info()
    catalog_sha256 = sha256_file(catalog)
    pending = []
    for cell in selected:
        cell = {**cell, "models": [models[p[0]].artifact_ref for p in cell["players"]],
                "searches": [search(p[1]) for p in cell["players"]], "catalog_sha256": catalog_sha256,
                "max_game_plies": MAX_GAME_PLIES, "leaf_batch": leaf_batch,
                "inference": info["configuration"]}
        if not _completed(results / f"{cell['name']}.json", cell):
            pending.append(cell)

    def policy(model: dict, settings: dict | None) -> dict:
        if settings is None:
            return {"contract": RAW_POLICY_CONTRACT, "model": model, "selection": "greedy",
                    "exploration": None, "proof": None}
        return {"contract": SEARCH_POLICY_CONTRACT, "model": model, "search": settings}

    by_digest = {m.artifact_ref["payload_sha256"]: m for m in models.values()}
    for begin in range(0, len(pending), combine):
        chunk = pending[begin: begin + combine]
        started = time.monotonic()
        played = play_initial_setup_matchups(
            [InitialSetupMatchup(*(policy(m, s) for m, s in zip(c["models"], c["searches"], strict=True)),
                                 root=c["root"], pairs=c["pairs"]) for c in chunk],
            by_digest, max_game_plies=MAX_GAME_PLIES, catalog_path=catalog, workers=workers,
            concurrent=concurrent, leaf_batch=leaf_batch)
        wall = time.monotonic() - started
        for cell, games in zip(chunk, played, strict=True):
            scores = games.pair_scores()
            archive = results / f"{cell['name']}.npz"
            np.savez_compressed(
                archive, pair_scores=scores, start_coordinate=games.start_coordinate,
                episode_seed=games.episode_seed, result=games.result,
                terminal_reason=games.terminal_reason, final_prestige=games.final_prestige,
                purchased_cards=games.purchased_cards, work=games.work)
            _save(results / f"{cell['name']}.json", {
                **cell, "archive_sha256": sha256_file(archive), **pair_statistics(scores),
                "aggregate": games.aggregate(), "work": games.work_summary(),
                "work_by_player": games.work.sum(axis=(0, 1)).tolist(),
                "work_fields": list(ARENA_WORK_FIELDS),
                "run": {"cells": [c["name"] for c in chunk], "wall_seconds": wall,
                        "pairs": sum(c["pairs"] for c in chunk), "workers": workers,
                        "concurrent": concurrent, "provider": info["resolved_provider"]}})
            print(cell["name"], round(float(scores.mean()), 4), flush=True)
        print("run", len(chunk), "cells", sum(c["pairs"] for c in chunk), "pairs", round(wall, 1), "s",
              flush=True)


def pooled(results: Path, pairing: str) -> dict:
    """Pooled pair-score statistics of every finished cell of `pairing`, by seed and overall,
    with the 95% normal interval and its Elo."""
    scores, by_seed = [], {}
    for path in sorted(results.glob(f"{pairing}-*.json")):
        cell = json.loads(path.read_text())
        if cell.get("pairing") != pairing:
            continue
        values = np.load(path.with_suffix(".npz"))["pair_scores"]
        scores.append(values)
        by_seed.setdefault(str(cell["seed"]), []).append(values)
    if not scores:
        return {"pairs": 0}
    values = np.concatenate(scores)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(1.96 * sd / np.sqrt(len(values)))

    def elo(p):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return float(400 * np.log10(p / (1 - p)))
    return {"pairs": int(len(values)), "score": mean, "low": mean - half, "high": mean + half,
            "elo": elo(mean), "elo_low": elo(mean - half), "elo_high": elo(mean + half), "sd": sd,
            "by_seed": {s: float(np.concatenate(v).mean()) for s, v in by_seed.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m splendor_ai.arena.cells", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--actors", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairing", action="append", required=True, metavar="ID=A[@B]:B[@B]")
    parser.add_argument("--cells", type=int, default=10)
    parser.add_argument("--cell-pairs", type=int, default=250)
    parser.add_argument("--root", type=int, required=True)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int)
    parser.add_argument("--combine", type=int, default=5)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--concurrent", type=int)
    parser.add_argument("--leaf-batch", type=int, default=1)
    args = parser.parse_args()
    last = args.cells - 1 if args.last is None else args.last
    selected = [c for p in args.pairing
                for c in pairing_cells(p, seed=args.seed, cells=args.cells, cell_pairs=args.cell_pairs,
                                       root=args.root, offset=args.offset, budget=args.budget)
                if args.first <= c["cell"] <= last]
    play_cells(selected, args.actors, args.results, workers=args.workers, concurrent=args.concurrent,
               combine=args.combine, leaf_batch=args.leaf_batch)


if __name__ == "__main__":
    main()
