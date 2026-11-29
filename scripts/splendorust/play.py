"""Play paired, fixed-turn-clock games against the pinned SplendoRust strength model."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from splendor_ai.actors.published import open_actor
from splendor_ai.bindings.onnx_runtime import runtime_library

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
    p.add_argument("--sr-batch", type=int, choices=(1, 8), default=1, help="SplendoRust graph and PUCT leaf wave")
    p.add_argument("--sml-tactics", action="store_true", help="use the versus endgame proof and CLEANUP allocation")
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
        search = json.loads((ROOT / "ui/versus.json").read_text())["search"]
        tactics = {k: search[k] for k in ("proof", "cleanup")}
    public = BUILD / "upstream/web/public"
    metadata = json.loads((public / {1: "webgpu.json", 8: "webgpu-batch8.json"}[args.sr_batch]).read_text())
    graph = public / "models" / (metadata["sha256"] + ".onnx")
    with graph.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError("SplendoRust graph does not match its published digest")
    cmd = [str(BUILD / "native/match"), str(ROOT / "cppsml/data/sml-standard-catalog-v1/catalog.json"),
           str(graph), json.dumps(actor.native), ort,
           str(args.leaf_batch), str(args.max_plies)]
    with args.output.open("x") as out:
        for seed in range(args.first_seed, args.first_seed + args.pairs):
            for seat in range(2):
                subprocess.run([*cmd, str(seed), str(seat), str(args.turn_ms), args.mode, json.dumps(tactics)],
                               stdout=out, check=True)
            print(f"Completed setup {seed} (both seats)", flush=True)


if __name__ == "__main__":
    main()
