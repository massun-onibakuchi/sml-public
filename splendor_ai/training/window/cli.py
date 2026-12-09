"""The experiment CLI's operations on compact evidence stores."""
from __future__ import annotations

import json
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
    compare = commands.add_parser(
        "compare-evidence", help="offline metrics of scored networks, paired against a baseline, pooled over sets")
    compare.add_argument("--set", action="append", required=True, metavar="NAME=STORE[:LIMIT]")
    compare.add_argument("--scores", type=Path, required=True, help="directory of <net>-<set>.npz score archives")
    compare.add_argument("--net", required=True, help="`{s}` names each set's lineage (its trailing digit)")
    compare.add_argument("--baseline", help="another scored network, or ROOT: the recorded search root")
    compare.add_argument("--output", type=Path)
    currency = commands.add_parser(
        "offline-currency", help="RawElo of a scored network against a baseline on hold-out and reference sets")
    currency.add_argument("config", type=Path, help="JSON {currencies: {name: {value: {set: store}, "
                                                    "reference: {set: store}}}[, weights]}")
    currency.add_argument("--scores", type=Path, required=True, help="directory of <net>-<set>.npz score archives")
    currency.add_argument("--net", required=True, help="`{s}` names each set's lineage (its trailing digit)")
    currency.add_argument("--baseline", required=True)
    currency.add_argument("--work", type=Path, help="replaces `{work}` in the config's store paths")
    currency.add_argument("--output", type=Path)
    plan = commands.add_parser("window-plan", help="write the generation window plan of one arm of a study")
    plan.add_argument("--arms", type=Path, required=True, help="generations, windows and recipes (JSON)")
    plan.add_argument("--window", required=True)
    plan.add_argument("--recipe", required=True)
    plan.add_argument("--work", type=Path, required=True, help="root of the restored generations")
    plan.add_argument("--checkpoints", type=Path, action="append", required=True, metavar="DIRECTORY",
                      help="a directory of <name>.pt anchors, teachers and init; repeatable, searched in order")
    plan.add_argument("--init", help="checkpoint name the fit continues from (default: a fresh model)")
    plan.add_argument("--output", type=Path, required=True)
    arm = commands.add_parser(
        "fit-arm", help="one arm of a study on this host: window plan, prepared window, fit, scores, actor")
    arm.add_argument("--arms", type=Path, required=True, help="generations, windows and recipes (JSON)")
    arm.add_argument("--window", required=True)
    arm.add_argument("--recipe", required=True)
    arm.add_argument("--name", required=True)
    arm.add_argument("--parameter-seed", type=int, required=True)
    arm.add_argument("--order-seed", type=int, required=True)
    arm.add_argument("--work", type=Path, required=True, help="root of the restored generations")
    arm.add_argument("--checkpoints", type=Path, action="append", default=[], metavar="DIRECTORY",
                     help="a directory of <name>.pt checkpoints, searched after OUTPUT/networks; repeatable")
    arm.add_argument("--scratch", type=Path, required=True, help="host-local plans, stores and targets")
    arm.add_argument("--output", type=Path, required=True,
                     help="fits/, networks/, scores/, calibration/ and actors/ are published here")
    arm.add_argument("--init", help="checkpoint name the fit continues from (default: a fresh model)")
    arm.add_argument("--prequential", action="append", default=[], metavar="CHECKPOINT",
                     help="score this checkpoint on the generator training chunks before the fit; repeatable")
    arm.add_argument("--set", action="append", default=[], metavar="NAME=STORE",
                     help="score this evidence set beside the window's hold-outs")
    arm.add_argument("--sets", type=Path, action="append", default=[], metavar="DIRECTORY",
                     help="score every evidence store directly under this directory, named by its folder")
    arm.add_argument("--export", action="store_true", help="publish the fitted network as an actor")
    arm.add_argument("--calibrate", action="store_true",
                     help="fit the network's world-leaf calibration on the window's hold-outs")
    arm.add_argument("--known-world", action="store_true",
                     help="calibrate world leaves under WorldLeaves::OwnKnown (concealed=0 on revealed reserves)")
    arm.add_argument("--workers", type=int, default=8)
    arm.add_argument("--device", default="cuda")
    arm.add_argument("--precision", choices=("float32", "bf16"), default="float32",
                     help="of anchor and teacher scoring (prepare-generation)")
    arm.add_argument("--predictions", type=Path,
                     help="cache of anchor and teacher scores per store (default: host-local under SCRATCH); "
                          "under OUTPUT it is published and spares other hosts the scoring")
    arm.add_argument("--prepare-only", action="store_true",
                     help="stop once the window is prepared: stores, anchor predictions and targets")
    calibrate = commands.add_parser(
        "calibrate-world-leaves", help="affine world-leaf calibration of a checkpoint on a window's hold-outs")
    calibrate.add_argument("plan", type=Path, help="window plan whose hold-out stores are prepared")
    calibrate.add_argument("--stores", type=Path, required=True)
    calibrate.add_argument("--targets", type=Path, required=True, help="cache of concealed-card targets")
    calibrate.add_argument("--checkpoint", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True, help="report (JSON) with calibration coefficients")
    calibrate.add_argument("--known-world", action="store_true",
                           help="evaluate world leaves with concealed=0 on revealed non-actor reserves (own_known)")
    calibrate.add_argument("--workers", type=int, default=4)
    calibrate.add_argument("--device", default="cuda")
    calibrate.set_defaults(handler=_calibrate)
    cadence = commands.add_parser(
        "cadence-plan", help="add one cadence cycle's window to an arms file and print its host units")
    cadence.add_argument("--loop", type=Path, required=True, help="the loop (JSON)")
    cadence.add_argument("--arms", type=Path, required=True, help="repo-relative arms file, updated in place")
    cadence.add_argument("--lineage", type=int, required=True)
    cadence.add_argument("--cycle", type=int, required=True)
    cadence.add_argument("--partner", metavar="LINEAGE:CYCLES[:NETWORK]",
                         help="another lineage whose first CYCLES cycles are restored beside this one; its "
                              "network of cycle NETWORK anchors this cycle (default CYCLES)")
    cadence.add_argument("--history", type=int, default=1,
                         help="own previous networks anchoring the cycle (2 adds S_{c-2} against an echo chamber)")
    cadence.set_defaults(handler=_cadence)
    build.set_defaults(handler=_build)
    label.set_defaults(handler=_label)
    fit.set_defaults(handler=_fit)
    score.set_defaults(handler=_score)
    compare.set_defaults(handler=_compare)
    currency.set_defaults(handler=_currency)
    plan.set_defaults(handler=_plan)
    arm.set_defaults(handler=_arm)


def _build(args):
    from splendor_ai.preparation.evidence.build import build_store

    store = build_store(sorted(args.sources), args.output, args.workers)
    return {"store": str(args.output), "decisions": len(store)}


def _label(args):
    from splendor_ai.preparation.evidence.store import EvidenceStore
    from splendor_ai.training.window.scoring import load_ensemble, write_labels

    store = EvidenceStore(args.store)
    diagnostics = write_labels(store, load_ensemble(args.anchor, args.device),
                               args.output, args.predictions, args.device)
    report = {"store": str(args.store), "anchor": [str(a) for a in args.anchor],
              "decisions": len(store), **diagnostics}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _fit(args):
    from splendor_ai.training.window.fit import run

    report = run(json.loads(args.spec.read_text()), args.device)
    return {"report": str(Path(report["spec"]["output"]) / f"fit-{report['name']}.json"),
            "optimizer_steps": report["optimizer_steps"]}


def _score(args):
    from splendor_ai.preparation.evidence.store import named_stores
    from splendor_ai.training.checkpoint import load_eat_model
    from splendor_ai.training.window.scoring import score

    sets = named_stores(args.set)
    args.output.mkdir(parents=True, exist_ok=True)
    score(load_eat_model(args.checkpoint).to(args.device), sets, args.output, args.name, args.device)
    return {"scores": [str(args.output / f"{args.name}-{name}.npz") for name, _ in sets]}


def _compare(args):
    import numpy as np

    from splendor_ai.preparation.evidence.store import named_stores
    from splendor_ai.training.window.metrics import contrast, root_rows, scored_rows, value_health

    def rows(net, name, store):
        if net == "ROOT":
            return root_rows(store) | {"utility": np.asarray(store.root, np.float64)}
        return scored_rows(store, args.scores, net, name)

    parts = [(store, rows(args.net, name, store),
              None if args.baseline is None else rows(args.baseline, name, store))
             for name, store in named_stores(args.set)]
    shares = [[(store, (1 + part[side]["utility"]) / 2) for store, *part in parts]
              for side in range(1 if args.baseline is None else 2)]
    health = {"net": value_health(shares[0])}
    if args.baseline is not None:
        health["baseline"] = value_health(shares[1])
        health["recalibrated_delta"] = value_health(shares[0], shares[1], draws=0)["recalibrated"]
    report = {"net": args.net, "baseline": args.baseline, "sets": [item.partition("=")[0] for item in args.set],
              "metrics": contrast(parts), "health": health}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n")
    return report


def _currency(args):
    from splendor_ai.training.window.currency import currencies

    text = args.config.read_text()
    if args.work is not None:
        text = text.replace("{work}", args.work.as_posix())
    elif "{work}" in text:
        raise ValueError(f"{args.config} names stores under `{{work}}`; pass --work ROOT")
    config = json.loads(text)
    report = currencies(config, args.scores, args.net, args.baseline)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n")
    return report


def _plan(args):
    from splendor_ai.training.window.plan import window_plan

    plan = window_plan(json.loads(args.arms.read_text()), args.window, args.recipe, args.work, args.checkpoints,
                       args.init)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=1) + "\n")
    return {"plan": str(args.output), "lineages": len(plan["lineages"])}


def _arm(args):
    from splendor_ai.preparation.evidence.store import MANIFEST
    from splendor_ai.training.window.arm import fit_arm

    sets = list(args.set)
    for directory in args.sets:
        sets += [f"{store.parent.name}={store.parent}" for store in sorted(directory.glob(f"*/{MANIFEST}"))]
    return fit_arm(arms=args.arms, window=args.window, recipe=args.recipe, name=args.name, work=args.work,
                   checkpoints=args.checkpoints, scratch=args.scratch, output=args.output,
                   parameter_seed=args.parameter_seed, order_seed=args.order_seed, init=args.init, sets=sets,
                   prequential=args.prequential, export=args.export, calibrate=args.calibrate,
                   known_world=args.known_world, workers=args.workers, device=args.device, precision=args.precision,
                   predictions=args.predictions, prepare_only=args.prepare_only)


def _calibrate(args):
    from splendor_ai.training.window.calibration import calibration_holds, world_leaf_calibration

    holds = calibration_holds(args.plan, args.stores, args.targets)
    report = world_leaf_calibration(args.checkpoint, holds, args.device, args.workers, known_world=args.known_world)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    return report


def _cadence(args):
    import shlex

    from splendor_ai.training.window.cadence import cycle_generation, cycle_units, cycle_window

    loop, arms = json.loads(args.loop.read_text()), json.loads(args.arms.read_text())
    partner = None if args.partner is None else tuple(int(part) for part in args.partner.split(":"))
    for cycle in range(1, max(args.cycle, partner[1] if partner else 0) + 1):
        name, generation = cycle_generation(loop, cycle)
        arms["generations"][name] = generation
    window = f"C{args.cycle}-s{args.lineage}"
    arms["windows"][window] = cycle_window(loop, args.lineage, args.cycle, partner, args.history)
    args.arms.write_text(json.dumps(arms, indent=1) + "\n")
    units = cycle_units(loop, args.lineage, args.cycle, args.arms.as_posix())
    return {"window": window, **{name: shlex.join(argv) for name, argv in units.items()}}
