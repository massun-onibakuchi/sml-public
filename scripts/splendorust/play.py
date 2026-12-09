"""Play paired, fixed-turn-clock games against the pinned SplendoRust strength model."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from splendor_ai.actors.published import open_actor
from splendor_ai.artifacts.identity import sha256_file
from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings.onnx_runtime import runtime_library
from splendor_ai.policies.deployed import board_search

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/splendorust"


def positive(value: str) -> int:
    n = int(value)
    if not 0 < n < 2**32:
        raise argparse.ArgumentTypeError("expected a positive uint32")
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", type=Path, required=True, help="verified published actor directory, e.g. SW-s1")
    p.add_argument("--turn-ms", type=positive, required=True)
    p.add_argument("--mode", choices=("search", "greedy"), default="search")
    p.add_argument("--pairs", type=positive, default=1)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--max-plies", type=positive, default=124)
    p.add_argument("--leaf-batch", type=positive, default=1, help="sml PUCT leaf batch")
    p.add_argument("--sml-budget", type=positive,
                   help="fixed-budget sml PUCT: simulations per decision, no tree reuse, no clock (default: "
                        "open-ended search with tree reuse to the clock)")
    p.add_argument("--sml-threads", type=positive, default=1,
                   help="threads of one sml evaluation: ONNX Runtime on CPU, feature extraction on CUDA")
    p.add_argument("--sr-batch", type=int, choices=(1, 2, 8), default=1, help="SplendoRust graph and PUCT leaf wave")
    p.add_argument("--sr-iterations", type=positive, default=6400,
                   help="SplendoRust simulation ceiling per decision (the champion publishes 6,400)")
    p.add_argument("--sr-threads", type=positive, default=1, help="SplendoRust ONNX Runtime intra-op threads")
    for side in ("sml", "sr"):
        p.add_argument(f"--{side}-reserve-ms", type=int,
                       help="turn time this side leaves for in-flight work after its search (default: min(20%%, 100 ms))")
    p.add_argument("--sml-tactics", action="store_true", help="use the deployed board search's endgame proof and CLEANUP allocation")
    p.add_argument("--output", type=Path, required=True, help="new JSONL file (one row per game)")
    args = p.parse_args()
    if args.first_seed < 0 or args.first_seed + args.pairs > 2**64:
        p.error("setup seeds must fit uint64")
    if args.max_plies > 124:
        p.error("the SplendoRust encoder supports at most 124 plies")
    actor = open_actor(args.actor)
    ort = os.environ.get("CPPSML_ORT_LIB") or str(runtime_library())
    if args.sml_tactics and args.mode != "search":
        p.error("--sml-tactics requires search")
    tactics = None
    if args.sml_tactics:
        search = board_search(args.sml_budget or 1)
        tactics = {k: search[k] for k in ("proof", "cleanup")}
    public = BUILD / "upstream/web/public"
    graphs = []
    for batch, name in ((1, "webgpu.json"), (2, "webgpu-batch2.json"), (8, "webgpu-batch8.json")):
        if batch <= args.sr_batch:
            metadata = json.loads((public / name).read_text())
            graph = public / "models" / (metadata["sha256"] + ".onnx")
            if sha256_file(graph) != metadata["sha256"]:
                raise ValueError("SplendoRust graph does not match its published digest")
            graphs.append(str(graph))
    default_reserve = round(min(args.turn_ms * 0.2, 100))
    reserves = {side: getattr(args, f"{side}_reserve_ms") for side in ("sml", "sr")}
    if any(r is not None and not 0 <= r < args.turn_ms for r in reserves.values()):
        p.error("a reserve must be shorter than the turn")
    settings = {"mode": args.mode, "turn_ms": args.turn_ms, "cap": args.max_plies, "leaf_batch": args.leaf_batch,
                "sml_tactics": tactics, "sml_threads": args.sml_threads, "sml_budget": args.sml_budget or 0,
                "sr_iterations": args.sr_iterations, "sr_threads": args.sr_threads,
                **{f"{side}_reserve_ms": default_reserve if r is None else r for side, r in reserves.items()}}
    cmd = [str(BUILD / "native/match"), str(STANDARD_CATALOG),
           json.dumps(graphs), json.dumps(actor.native), ort, json.dumps(settings)]
    with args.output.open("x") as out:
        for seed in range(args.first_seed, args.first_seed + args.pairs):
            for seat in range(2):
                subprocess.run([*cmd, str(seed), str(seat)], stdout=out, check=True)
            print(f"Completed setup {seed} (both seats)", flush=True)


if __name__ == "__main__":
    main()
