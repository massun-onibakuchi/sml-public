"""A cadence loop over one lineage (docs/specs/eat-generations.md#cadence-loop): short self-play cycles
by a persistent learner instead of one from-scratch generation.

Cycle `c` of lineage `l` plays `chunks` chunks with the actor of `S_{c-1}` (chunk 0 is the cycle's
hold-out), then continues the learner from `S_{c-1}` on the window

    cycle c (generator) + cycles c-1..1 (older) + the loop's base lineages not yet retired (older)

re-anchored on `S_{c-1}` (cycle 1: the loop's `anchors`) and, from cycle 2 on, once another lineage's
cycles are restored beside this one (`partner`), on that lineage's latest network too; every restored
partner cycle joins the window as older rows, whichever cycle the partner has reached. A loop is data:

    {"name": "<work-relative output root>", "generation": 10, "root": <execution root>, "chunks": N,
     "lanes": L (default 1: self-play lanes, one per GPU of the generating host; `chunks` per lane),
     "recipe": "<arms recipe>", "anchors": [checkpoint names of cycle 1],
     "base": [window lineages of the arms file], "retire": {"<generation>": first cycle without it},
     "operator": [generation CLI flags of the self-play operator],
     "lineages": {"<l>": {"start": "<checkpoint name of S_0>", "actor": "<actor of S_0, work-relative>",
                          "calibration": "SCALE,BIAS of S_0", "parameter_seed": p, "order_seed": o,
                          "operator": [flags replacing the loop's for this lineage]?}}}

`cycle_window` is the arms-file window of a cycle; `cycle_units` are its host units as command
lines over `{python}`, `{repo}` and `{work}`.
"""
from __future__ import annotations

from collections.abc import Mapping


def _name(loop: Mapping, lineage: int, cycle: int) -> str:
    """Name of `S_cycle`: the generation is part of it, so a loop started from an earlier loop's
    networks never reuses their names."""
    return f"S{loop['generation']}c{cycle}-s{lineage}"


def _network(loop: Mapping, lineage: int, cycle: int) -> str:
    """Checkpoint name of `S_cycle`."""
    return loop["lineages"][str(lineage)]["start"] if cycle == 0 else f"{_name(loop, lineage, cycle)}@ema"


def cycle_generation(loop: Mapping, cycle: int) -> tuple[str, dict]:
    """The arms-file generation entry of a cycle."""
    return (f"{loop['generation']}.{cycle}",
            {"directory": f"{loop['name']}/generation{loop['generation']}/cycle-{cycle}/lineage-{{s}}",
             "lanes": loop.get("lanes", 1)})


def cycle_window(loop: Mapping, lineage: int, cycle: int, partner: tuple[int, ...] | None = None,
                 history: int = 1) -> dict:
    """`partner`: `(lineage, cycles[, network])` of another lineage whose first `cycles` cycles are on the
    host and whose `S_network` anchors cycles from 2 on (default `cycles`; lineages that run a cycle
    together have each other's rows of that cycle but only the network before it);
    `history`: own networks `S_{c-1}`, …, `S_{c-history}` (down to `S_0`) anchoring cycles from 2 on — the
    remedy when the learner drifts from the searches it labels (an echo chamber)."""
    theirs = set(range(1, partner[1] + 1)) if partner is not None else set()
    lineages = [{"generation": cycle_generation(loop, cycle)[0], "role": "generator", "chunks": loop["chunks"],
                 "hold_chunks": 1, "seeds": [lineage]}]
    for past in sorted(set(range(1, cycle)) | theirs, reverse=True):
        seeds = ([lineage] if past < cycle else []) + ([partner[0]] if past in theirs else [])
        lineages.append({"generation": cycle_generation(loop, past)[0], "role": "older", "chunks": loop["chunks"],
                         "hold_chunks": 1, "seeds": seeds})
    lineages += [dict(item) for item in loop["base"]
                 if cycle < loop.get("retire", {}).get(str(item["generation"]), cycle + 1)]
    if cycle == 1:
        anchors = list(loop["anchors"])
    else:
        anchors = [_network(loop, lineage, past) for past in range(cycle - 1, max(cycle - 1 - history, -1), -1)]
        if theirs:
            anchors.append(_network(loop, partner[0], partner[2] if len(partner) > 2 else partner[1]))
    return {"anchors": anchors, "lineages": lineages}


def cycle_units(loop: Mapping, lineage: int, cycle: int, arms: str) -> dict[str, list[str]]:
    """`{"generate": argv, "score": argv, "fit": argv}`; `arms` is the repo-relative arms file holding
    the cycle's window `C<cycle>-s<lineage>` and the loop's recipe. `score` prepares the window and
    stops: run once per cycle on one host, it publishes the anchors' predictions, and the lineages'
    `fit` units that restore it re-mix targets without scoring (they must not score the same store
    themselves: two hosts' predictions of one store differ in the last bits and cannot be restored
    together)."""
    entry, out = loop["lineages"][str(lineage)], f"{{work}}/{loop['name']}"
    previous = _name(loop, lineage, cycle - 1)
    actor = f"{{work}}/{entry['actor']}" if cycle == 1 else f"{out}/actors/{previous}"
    calibration = entry["calibration"] if cycle == 1 else f"{out}/calibration/{previous}.json"
    directory = f"{{work}}/{cycle_generation(loop, cycle)[1]['directory'].format(s=lineage)}"
    lanes = loop.get("lanes", 1)
    operator = list(entry.get("operator", loop["operator"]))
    # Lane `k` of a cycle plays roots `root + 1000 k + index`: cycles step past every lane.
    generate = ["{python}", "-m", "splendor_ai.sources.generation", "--actor", actor, "--output", directory,
                "--root", str(loop["root"] + 100000 * lineage + 1000 * lanes * cycle), *operator,
                "--world-leaf-calibration", calibration, "--lanes", str(lanes), "--gpus", str(lanes),
                "--max-chunks", str(loop["chunks"])]
    start, init = _network(loop, lineage, 0), _network(loop, lineage, cycle - 1)
    known_world = bool(loop.get("known_world")) or (
        "--world-leaves" in operator and "own_known" in operator
    )
    precision = loop.get("precision", "float32")
    arm = ["{python}", "-m", "splendor_ai", "fit-arm", "--arms", f"{{repo}}/{arms}",
           "--window", f"C{cycle}-s{lineage}", "--recipe", loop["recipe"], "--name", _name(loop, lineage, cycle),
           "--parameter-seed", str(entry["parameter_seed"]), "--order-seed", str(entry["order_seed"] + cycle),
           "--init", init, "--work", "{work}", "--checkpoints", "{work}/inputs/ckpt",
           "--scratch", "/content/scratch", "--output", out, "--predictions", f"{out}/predictions",
           *(() if precision == "float32" else ("--precision", precision))]
    fit = [*arm, *(part for name in dict.fromkeys((start, init)) for part in ("--prequential", name)),
           "--sets", "{work}/inputs/refs", "--sets", f"{out}/refs",
           *(() if not known_world else ("--known-world",)),
           "--export", "--calibrate"]
    return {"generate": generate, "score": [*arm, "--prepare-only"], "fit": fit}


__all__ = ["cycle_generation", "cycle_units", "cycle_window"]
