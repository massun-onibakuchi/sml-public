"""One generation of searched self-play by a published actor, as independently published chunks.

Every chunk is its own `sml-self-play-pv-data-v9` source (`chunk-<lane>-<index>`), published
atomically when its games finish, so a host that stops keeps every finished chunk and a rerun
resumes at the first missing one. Chunk `(lane, index)` plays `groups` opening groups (two
orientations each) from execution root `root + 1000 lane + index`, so lanes and reruns never
repeat games. A lane starts another chunk only while the time it has spent plus its slowest chunk
fits `budget_seconds` (default: unbounded), and (with `max_decisions`) while the lane's published
chunks hold fewer than its share of that many decisions. Lanes run as processes sharing the
host's GPUs round-robin (`--gpus` counts the devices the parent process sees).

With `--forks DIR` the generation plays fork sets (`splendor_ai.sources.forks`) instead of initial
setups: lane `l` plays the sets `forks-<i>` with `i ≡ l (mod lanes)` in order, chunk
`chunk-<l>-<i>` playing every fork of set `i` once per orientation.

The operator defaults to generation 7's executed one (`splendor_ai.policies.deployed.EAT_SELF_PLAY`):
the deployed board search at 128 simulations with as many opponent-model simulations
(`--simulations`, `--model-simulations`), every search drawing the other seat's single
concealed reserve from the public posterior of the generator's own policy at temperature 1,
floor .01 (docs/specs/search.md#belief-tracking; `--belief-temperature T --belief-floor F`
replaces it, `--uniform-belief` draws uniformly instead), with self-play exploration: root
Dirichlet noise (alpha .3, epsilon .25) and visit-proportional move selection at
`opening_temperature` for the first `opening_turns` turns of each episode (default 1.0 for 16).
Each root records its visits, noise-attributed visits, priors and per-candidate mean action
values (the evidence a fit re-anchors). With `--full-probability P --fast-simulations N` the
generation is playout-capped (docs/specs/search.md#playout-capped-self-play): each turn is a
full search with probability `P` and otherwise a noise-free `N`-simulation one.
`--world-leaves own` values the other seat's leaves under the searching seat's own concealed cards
(docs/specs/search.md#world-valued-leaves); this was not used to collect generation 7.

On a GPU a lane defaults to two sessions advancing up to 512 games each. Native inference
sorts each worker's larger wave by legal width before submitting bounded batches.

    python -m splendor_ai.sources.generation --actor ACTOR --output OUT --root 2026112700 \\
        [--groups 512 --max-chunks 22 --budget-seconds 39000]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from splendor_ai.actors.published import PublishedActor, actors_use_gpu, open_actor
from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings.execution import default_parallel_workers
from splendor_ai.policies.deployed import EAT_SELF_PLAY, MAX_GAME_PLIES, board_search
from splendor_ai.policies.search import parse_world_leaf_calibration, resolve_playout_cap, resolve_search


def self_play_search(simulations: int, *, model_simulations: int | None = None, opening_turns: int = 16,
                     opening_temperature: float = 1.0, world_leaves: str | None = None,
                     world_leaf_calibration: dict[str, float] | None = None) -> dict:
    opening = {"turns": opening_turns, "temperature": opening_temperature} if opening_turns else None
    return {**board_search(simulations, model_simulations, world_leaves=world_leaves,
                           world_leaf_calibration=world_leaf_calibration),
            "root_noise": {"alpha": 0.3, "epsilon": 0.25},
            "move_selection": {"temperature": 0.0, "opening": opening},
            "cleanup": {"minimum_visits": simulations, "additional_simulations": 0}}


def playout_cap(full_probability: float, fast_simulations: int, model_simulations: int | None = None) -> dict:
    """Fast turns search `fast_simulations` (CLEANUP alike) and no more opponent-model simulations
    than that or than the full search's `model_simulations`."""
    fast_model = fast_simulations if model_simulations is None else min(fast_simulations, model_simulations)
    return {"full_search_probability": full_probability,
            "fast_search": {"simulation_budget": fast_simulations, "model_simulations": fast_model,
                            "cleanup": {"minimum_visits": fast_simulations, "additional_simulations": 0}}}


def request(actor: Path | PublishedActor, search: dict, root: int, groups: int, forks=None, cap: dict | None = None,
            belief: dict | None = None) -> dict:
    from splendor_ai.sources.self_play import SELF_PLAY_REQUEST_CONTRACT

    start = {"kind": "forks", "artifact": forks.artifact_ref} if forks else {"kind": "initial_setup"}
    return {"contract": SELF_PLAY_REQUEST_CONTRACT, "max_game_plies": MAX_GAME_PLIES,
            "start_source": start, "execution_root": str(root),
            "group_count": str(forks.state_count if forks else groups),
            "generator": (open_actor(actor) if isinstance(actor, (str, Path)) else actor).artifact_ref,
            "search": search, "playout_cap": cap, "loop": None,
            **({} if belief is None else {"belief": belief})}


def _published_decisions(output: Path, lane: int) -> int:
    return sum(int(json.loads(m.read_text())["decision_count"])
               for m in output.glob(f"chunk-{lane}-*/manifest.json"))


def run_lane(args: argparse.Namespace) -> None:
    from splendor_ai.sources.self_play import generate_self_play_source
    from splendor_ai.starts.states import open_start_state_set

    actor = open_actor(args.actor)
    search = self_play_search(args.simulations, model_simulations=args.model_simulations,
                              opening_turns=args.opening_turns, opening_temperature=args.opening_temperature,
                              world_leaves=args.world_leaves, world_leaf_calibration=args.world_leaf_calibration)
    cap = (None if args.full_probability is None
           else playout_cap(args.full_probability, args.fast_simulations, search["model_simulations"]))
    belief = None
    max_concealed = getattr(args, "belief_max_concealed", 1)
    if args.belief_temperature is not None:
        belief = {"temperature": args.belief_temperature, "floor": args.belief_floor,
                  **({} if max_concealed == 1 else {"max_concealed": max_concealed})}
    elif not args.uniform_belief and actor.family == "eat":
        belief = {**EAT_SELF_PLAY.belief(),
                  **({} if max_concealed == 1 else {"max_concealed": max_concealed})}
    search = resolve_search(search)
    cap = resolve_playout_cap(cap, search)
    indices = (range(args.max_chunks) if args.forks is None else
               sorted(int(p.name.split("-")[1]) for p in args.forks.glob("forks-*")
                      if (p / "manifest.json").exists() and int(p.name.split("-")[1]) % args.lanes == args.lane))
    share = None if args.max_decisions is None else args.max_decisions / args.lanes
    started = time.monotonic()
    slowest = 0.0
    # One log per invocation: a resuming rerun never rewrites an earlier record.
    log = args.output / f"lane-{args.lane}-{time.time_ns()}.jsonl"
    for index in indices:
        if time.monotonic() - started + slowest >= args.budget_seconds:
            break
        if share is not None and _published_decisions(args.output, args.lane) >= share:
            break
        destination = args.output / f"chunk-{args.lane}-{index:03d}"
        forks = None if args.forks is None else open_start_state_set(args.forks / f"forks-{index:03d}")
        inputs = request(actor, search, args.root + 1000 * args.lane + index, args.groups, forks, cap, belief)
        if destination.exists():
            saved = json.loads((destination / "manifest.json").read_bytes())
            coordinates = ("start_source", "group_count", "execution_root", "max_game_plies")
            operator = ("generator", "search", "playout_cap", "belief")
            if (any(saved[k] != inputs[k] for k in coordinates)
                    or any(saved["source"].get(k) != inputs.get(k) for k in operator)):
                raise ValueError(f"{destination}: chunk does not match requested generation")
            continue
        began = time.monotonic()
        workers, concurrent = args.workers, args.concurrent
        if workers is None or concurrent is None:
            gpu = actors_use_gpu((actor,))
            if workers is None:
                workers = min(2, default_parallel_workers(True)) if gpu else default_parallel_workers(False)
            if concurrent is None:
                concurrent = 512 if gpu else 256
        source = generate_self_play_source(
            inputs, actor, destination, start_states=forks, catalog_path=STANDARD_CATALOG,
            concurrent_games=concurrent, parallel_workers=workers, defer_world_policy=args.defer_world_policy)
        wall = time.monotonic() - began
        slowest = max(slowest, wall)
        record = {"chunk": destination.name, "wall_seconds": wall,
                  "games": source.episodes.num_rows,
                  "decisions": int(source.manifest["decision_count"]),
                  "terminations": source.termination_counts}
        with log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m splendor_ai.sources.generation",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument("--root", type=int, required=True)
    parser.add_argument("--simulations", type=int, default=EAT_SELF_PLAY.simulations)
    parser.add_argument("--model-simulations", type=int, help="opponent-model simulations (default: simulations)")
    parser.add_argument("--opening-turns", type=int, default=16)
    parser.add_argument("--opening-temperature", type=float, default=1.0)
    parser.add_argument("--groups", type=int, default=512, help="opening groups per chunk")
    parser.add_argument("--max-chunks", type=int, default=22, help="chunks per lane")
    parser.add_argument("--max-decisions", type=int, help="stop once the lanes publish this many decisions")
    parser.add_argument("--forks", type=Path, help="play the fork sets forks-<index> under this directory")
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--workers", type=int, help="workers per lane (default: up to 2 on GPU, else physical cores)")
    parser.add_argument("--concurrent", type=int, help="live games per worker (default: 512 on GPU, 256 on CPU)")
    parser.add_argument("--full-probability", type=float, help="playout cap: share of full-search turns")
    parser.add_argument("--fast-simulations", type=int, help="playout cap: simulations of a fast turn")
    parser.add_argument("--world-leaves", choices=("own", "own_known", "all"), default=EAT_SELF_PLAY.world_leaves,
                        help="value leaves from the simulation's world (docs/specs/search.md#world-valued-leaves)")
    parser.add_argument("--world-leaf-calibration", type=parse_world_leaf_calibration,
                        metavar="SCALE,BIAS[,TWO_PLUS_BIAS,PROGRESS_BIAS]",
                        default=EAT_SELF_PLAY.world_leaf_calibration, help="calibrate world-valued win-share logits")
    parser.add_argument("--belief-temperature", type=float, help="believing searches: likelihood temperature")
    parser.add_argument("--belief-floor", type=float, help="believing searches: uniform share of the posterior")
    parser.add_argument("--belief-max-concealed", type=int, default=1,
                        help="believing searches: max concealed reserves per actor tracked by factored updates (1..3)")
    parser.add_argument("--defer-world-policy", action="store_true",
                        help="batch actor-view priors on demand rather than prefetching them with world values "
                             "(execution only; batch shapes can change floats)")
    parser.add_argument("--uniform-belief", action="store_true",
                        help="draw concealed reserves uniformly (no belief tracking)")
    parser.add_argument("--lane", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.world_leaf_calibration is not None and args.world_leaves is None:
        parser.error("--world-leaf-calibration requires --world-leaves")
    if (args.full_probability is None) != (args.fast_simulations is None):
        parser.error("a playout cap needs both --full-probability and --fast-simulations")
    if (args.belief_temperature is None) != (args.belief_floor is None):
        parser.error("a belief needs both --belief-temperature and --belief-floor")
    if args.uniform_belief and args.belief_temperature is not None:
        parser.error("--uniform-belief excludes --belief-temperature and --belief-floor")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.lane is not None:
        run_lane(args)
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (visible.split(",") if visible else [str(d) for d in range(max(args.gpus, 1))])[:max(args.gpus, 1)]
    processes = [
        subprocess.Popen([sys.executable, "-m", "splendor_ai.sources.generation", *sys.argv[1:],
                          "--lane", str(index)],
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[index % len(devices)]})
        for index in range(args.lanes)
    ]
    status = [process.wait() for process in processes]
    if any(status):
        raise SystemExit(f"lane exit statuses {status}")


if __name__ == "__main__":
    main()
