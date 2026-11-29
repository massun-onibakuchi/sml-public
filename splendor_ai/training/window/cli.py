"""The experiment CLI's operations on compact evidence stores."""
from __future__ import annotations

import json
import os
from pathlib import Path


def register(commands) -> None:
    build = commands.add_parser("build-evidence", help="extract a compact store from searched self-play")
    build.add_argument("--sources", type=Path, nargs="+", required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--workers", type=int, default=8)
    label = commands.add_parser("label-evidence", help="re-anchor policy targets with one or more EAT checkpoints")
    label.add_argument("--anchor", type=Path, action="append", required=True)
    label.add_argument("--store", type=Path, required=True)
    label.add_argument("--output", type=Path, required=True)
    label.add_argument("--predictions", type=Path,
                       help="also save the anchor's mean WDL [D, 3] and policy [M] here (.npz)")
    label.add_argument("--device", default="cuda")
    fit = commands.add_parser("train-window", help="fit on searched evidence and optional teacher targets")
    fit.add_argument("spec", type=Path)
    fit.add_argument("--device", default="cuda")
    score = commands.add_parser("score-evidence", help="score evidence sets with an EAT checkpoint")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--name", required=True)
    score.add_argument("--set", action="append", required=True, metavar="NAME=STORE[:LIMIT]")
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--device", default="cuda")
    build.set_defaults(handler=_build)
    label.set_defaults(handler=_label)
    fit.set_defaults(handler=_fit)
    score.set_defaults(handler=_score)


def _build(args):
    from splendor_ai.preparation.evidence.build import build_store

    store = build_store(sorted(args.sources), args.output, args.workers)
    return {"store": str(args.output), "decisions": len(store)}


def _label(args):
    import numpy as np

    from splendor_ai.preparation.evidence.labels import anchored_policy
    from splendor_ai.preparation.evidence.store import EvidenceStore
    from splendor_ai.training.checkpoint import load_eat_model
    from splendor_ai.training.window.scoring import predict

    store = EvidenceStore(args.store)
    wdl = np.zeros((len(store), 3), np.float64)
    policy = np.zeros(int(store.offsets[-1]), np.float64)
    for anchor in args.anchor:
        member_wdl, member_policy = predict(
            load_eat_model(anchor).to(args.device), store, args.device)
        wdl += member_wdl
        policy += member_policy
    wdl /= len(args.anchor)
    policy /= len(args.anchor)
    if args.predictions is not None:
        np.savez(args.predictions, wdl=wdl.astype(np.float32), policy=policy.astype(np.float32))
    labels = anchored_policy(store, policy, (wdl[:, 2] - wdl[:, 0]).astype(np.float64), args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npy")
    np.save(temporary, labels.astype(np.float16))
    os.replace(temporary, args.output)
    stored = np.asarray(store.qpi, np.float32)
    report = {"store": str(args.store), "anchor": [str(a) for a in args.anchor], "decisions": len(store),
              "rewritten_share": float(np.mean(np.asarray(store.visit_share))),
              "max_abs_vs_stored": float(np.abs(labels - stored).max()),
              "mean_abs_vs_stored": float(np.abs(labels - stored).mean())}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _fit(args):
    from splendor_ai.training.window.fit import run

    report = run(json.loads(args.spec.read_text()), args.device)
    return {"report": str(Path(report["spec"]["output"]) / f"fit-{report['name']}.json"),
            "optimizer_steps": report["optimizer_steps"]}


def _score(args):
    from splendor_ai.preparation.evidence.store import EvidenceStore
    from splendor_ai.training.checkpoint import load_eat_model
    from splendor_ai.training.window.scoring import score

    sets = []
    for item in args.set:
        name, _, location = item.partition("=")
        directory, _, limit = location.partition(":")
        sets.append((name, EvidenceStore(directory, int(limit) if limit else None)))
    args.output.mkdir(parents=True, exist_ok=True)
    score(load_eat_model(args.checkpoint).to(args.device), sets, args.output, args.name, args.device)
    return {"scores": [str(args.output / f"{args.name}-{name}.npz") for name, _ in sets]}
