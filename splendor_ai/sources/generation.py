"""One generation of searched self-play by a published actor, as independently published chunks.

Every chunk is its own `sml-self-play-pv-data-v9` source (`chunk-<lane>-<index>`), published
atomically when its games finish, so a host that stops keeps every finished chunk and a rerun
resumes at the first missing one. Chunk `(lane, index)` plays `groups` opening groups (two
orientations each) from execution root `root + 1000 lane + index`, so lanes and reruns never
repeat games. A lane starts another chunk only while the time it has spent plus its slowest chunk
fits `budget_seconds`. Lanes run as processes sharing the host's GPUs round-robin.

The operator is the deployed board search (`splendor_ai.policies.deployed.board_search`) at
`simulations`, with self-play exploration: root Dirichlet noise (alpha .3, epsilon .25) and
visit-proportional move selection for the first 16 turns. Each root records its visits,
noise-attributed visits, priors and per-candidate mean action values (the evidence a fit
re-anchors).

    python -m splendor_ai.sources.generation --actor ACTOR --output OUT --budget-seconds 9000 \\
        --root 2026112700 [--simulations 128 --groups 512 --lanes 2 --workers 2 --concurrent 256]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.policies.deployed import MAX_GAME_PLIES, board_search


def self_play_search(simulations: int) -> dict:
    return {**board_search(simulations),
            "root_noise": {"alpha": 0.3, "epsilon": 0.25},
            "move_selection": {"temperature": 0.0, "opening": {"turns": 16, "temperature": 1.0}},
            "cleanup": {"minimum_visits": simulations, "additional_simulations": 0}}


def request(actor: Path, simulations: int, root: int, groups: int) -> dict:
    from splendor_ai.actors.published import open_actor

    return {"contract": "sml-self-play-generation-v3", "max_game_plies": MAX_GAME_PLIES,
            "start_source": {"kind": "initial_setup"}, "execution_root": str(root),
            "group_count": str(groups), "generator": open_actor(actor).artifact_ref,
            "search": self_play_search(simulations), "playout_cap": None, "loop": None}


def run_lane(args: argparse.Namespace) -> None:
    from splendor_ai.sources.self_play import generate_self_play_source

    started = time.monotonic()
    slowest, index = 0.0, 0
    # One log per invocation: a rerun that resumes the generation never rewrites an earlier
    # invocation's record (published snapshots of a generation must not disagree).
    log = args.output / f"lane-{args.lane}-{time.time_ns()}.jsonl"
    while index < args.max_chunks and time.monotonic() - started + slowest < args.budget_seconds:
        destination = args.output / f"chunk-{args.lane}-{index:03d}"
        if not destination.exists():
            began = time.monotonic()
            source = generate_self_play_source(
                request(args.actor, args.simulations, args.root + 1000 * args.lane + index, args.groups),
                args.actor, destination, catalog_path=STANDARD_CATALOG, concurrent_games=args.concurrent,
                parallel_workers=args.workers)
            wall = time.monotonic() - began
            slowest = max(slowest, wall)
            record = {"chunk": destination.name, "wall_seconds": wall,
                      "games": source.episodes.num_rows,
                      "decisions": int(source.manifest["decision_count"]),
                      "terminations": source.termination_counts}
            with log.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        index += 1


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m splendor_ai.sources.generation",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=float, required=True)
    parser.add_argument("--root", type=int, required=True)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--groups", type=int, default=512, help="opening groups per chunk")
    parser.add_argument("--max-chunks", type=int, default=1000, help="chunks per lane")
    parser.add_argument("--lanes", type=int, default=2)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--concurrent", type=int, default=256)
    parser.add_argument("--lane", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.lane is not None:
        run_lane(args)
        return
    processes = [
        subprocess.Popen([sys.executable, "-m", "splendor_ai.sources.generation", *sys.argv[1:],
                          "--lane", str(index)],
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": str(index % max(args.gpus, 1))})
        for index in range(args.lanes)
    ]
    status = [process.wait() for process in processes]
    if any(status):
        raise SystemExit(f"lane exit statuses {status}")


if __name__ == "__main__":
    main()
