"""Head-to-head strength cells: a pairing of two actors cut into resumable cells of fresh,
seat-swapped initial setups, scored for player A.

A pairing `ID=A[@SETTING]:B[@SETTING]` plays actor `A-s<seed>` against `B-s<seed>`. A player
without a setting plays the measured EAT deployment `eat` unless `--budget` gives one, in
which case it plays that budget as below. Settings:

- `eat`: PUCT-512 with no opponent-model simulations and the 1-card belief (temperature 1,
  floor .01) at leaf batch 16, the operator of the generation-7 promotion arena;
  `eat-wcle` adds world-valued leaves (`own`), whose gain was measured on a generation-6
  network only (`splendor_ai.policies.deployed.EAT_PLAY`).
- `BUDGET`: the deployed board search (PUCT, c_puct .75, FPU 0, tree reuse, endgame proof,
  CLEANUP minimum) at that simulation budget, with as many opponent-model simulations;
  `raw` plays the raw policy's first maximum. `BUDGETmM` caps that player's opponent-model
  simulations at `M`, and trailing flags follow: `b` (`512b`, `512m64b`) makes that player
  track its opponent's concealed reserves under its own policy and draw them from that
  posterior (`--belief-temperature`, `--belief-floor`, `--belief-max-concealed`;
  docs/specs/search.md#belief-tracking). Named EAT settings play their own belief, so the belief
  flags are refused unless some player has `b`.
  `w` or `a` (`512m0bw`) values its leaves from the simulation's world, the root seat's own
  cards or every card (docs/specs/search.md#world-valued-leaves). Append `/SCALE,BIAS` to a
  world-valued setting to calibrate that player, e.g. `A@eat-wcle/1.1052,-0.0844:B@eat`.

`--leaf-batch` defaults to the EAT deployment's 16 when some player plays an EAT setting
and to 1 otherwise. Cell `k` plays `pairs` pairs from root
`root + offset + 7 k + seed`, so cells pool, never share openings, and a rerun resumes the cells
whose game archive is intact. Each cell writes `<name>.npz` (pair scores and per-game columns)
and `<name>.json` (inputs, statistics, work and wall time).

`--gpus N` distributes whole pending `--combine` batches over N visible CUDA devices.
Workers and concurrent games remain per batch; one device is the default.

    python -m splendor_ai.arena.cells --actors DIR --results DIR --seed 1 \\
        --pairing A1=NEW:INC --cells 10 --cell-pairs 250 --root 2026112700 --offset 1000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from splendor_ai.arena.statistics import score_to_elo
from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.policies.deployed import EAT_PLAY, EAT_PLAY_LEAF_BATCH, MAX_GAME_PLIES, board_search
from splendor_ai.policies.search import parse_world_leaf_calibration


def search(budget: int | None, model_simulations: int | None = None,
           world_leaves: str | None = None, world_leaf_calibration: dict | None = None) -> dict | None:
    if world_leaf_calibration is not None and world_leaves is None:
        raise ValueError("world_leaf_calibration requires world_leaves")
    if budget is None:
        return None
    return board_search(budget, model_simulations, world_leaves=world_leaves,
                        world_leaf_calibration=world_leaf_calibration)


def _player(text: str, budget: int | None, belief: dict | None) -> tuple[list, dict | None, dict | None, bool]:
    """`LABEL[@SETTING]` → actor (and budgets), belief, search, EAT flag."""
    label, _, value = text.partition("@")
    value, slash, coefficients = value.partition("/")
    calibration = parse_world_leaf_calibration(coefficients) if slash else None
    if not value:
        if budget is not None:
            return [label, budget], None, search(budget, world_leaf_calibration=calibration), False
        value = "eat"
    if value == "raw":
        return [label, None], None, search(None, world_leaf_calibration=calibration), False
    if value in EAT_PLAY:
        operator = EAT_PLAY[value]
        return ([label, operator.simulations, operator.model_simulations], operator.belief(),
                search(operator.simulations, operator.model_simulations, operator.world_leaves,
                       calibration if slash else operator.world_leaf_calibration), True)
    flags = value[len(value.rstrip("abkw")):]
    root, _, model = value[:len(value) - len(flags)].partition("m")
    world = "all" if "a" in flags else "own_known" if "k" in flags else "own" if "w" in flags else None
    if "b" in flags and belief is None:
        raise ValueError(f"{text}: a believing player needs --belief-temperature and --belief-floor")
    budgets = [int(root)] + ([int(model)] if model else [])
    return ([label, *budgets], belief if "b" in flags else None,
            search(*budgets, world_leaves=world, world_leaf_calibration=calibration), False)


def _players(pairing: str, budget: int | None, belief: dict | None) -> list[tuple]:
    return [_player(text, budget, belief) for text in pairing.partition("=")[2].split(":")]


def pairing_cells(pairing: str, *, seed: int, cells: int, cell_pairs: int, root: int, offset: int,
                  budget: int | None = None, belief: dict | None = None) -> list[dict]:
    """`budget`: a setting-less player's (default EAT); `belief`: the `b` players'."""
    ident = pairing.partition("=")[0]
    (a, a_belief, a_search, a_eat), (b, b_belief, b_search, b_eat) = _players(pairing, budget, belief)
    beliefs = {"beliefs": [a_belief, b_belief]} if a_belief or b_belief else {}
    leaves = [(settings or {}).get("world_leaves") for settings in (a_search, b_search)]
    worlds = {"world_leaves": leaves} if any(leaves) else {}
    return [{"name": f"{ident}-{a[0]}-vs-{b[0]}-c{k:02d}-s{seed}", "pairing": ident, "seed": seed,
             "players": [[f"{a[0]}-s{seed}", *a[1:]], [f"{b[0]}-s{seed}", *b[1:]]],
             "root": root + offset + 7 * k + seed, "pairs": cell_pairs, "cell": k, **beliefs, **worlds,
             "searches": [a_search, b_search], "leaf_batch": EAT_PLAY_LEAF_BATCH if a_eat or b_eat else 1}
            for k in range(cells)]


def _completed(path: Path, cell: dict) -> bool:
    from splendor_ai.artifacts.identity import sha256_file

    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    # Uniform cells omit `beliefs`; never resume across that difference.
    keys = set(cell) | ({"beliefs"} & set(saved))
    differences = sorted(k for k in keys if k not in saved or saved[k] != cell.get(k))
    archive = path.with_suffix(".npz")
    if not archive.is_file() or saved.get("archive_sha256") != sha256_file(archive):
        differences.append("game archive")
    if differences:
        raise ValueError(f"cannot resume {path}: mismatch or missing {', '.join(differences)}")
    return True


def play_cells(selected: list[dict], actors: Path, results: Path, *, workers: int | None,
               concurrent: int | None, combine: int, leaf_batch: int | None = None,
               catalog: Path = STANDARD_CATALOG, gpus: int = 1) -> None:
    from splendor_ai.actors.published import open_actor
    from splendor_ai.arena._cell_batches import play_batches, play_gpu_lanes
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.bindings.onnx_runtime import execution_info

    if gpus < 1 or combine < 1:
        raise ValueError("gpus and combine must be positive")
    if leaf_batch is None:
        leaf_batch = max((c.get("leaf_batch", 1) for c in selected), default=1)
    results.mkdir(parents=True, exist_ok=True)
    labels = sorted({p[0] for c in selected for p in c["players"]})
    models = {label: open_actor(actors / label) for label in labels}
    info = execution_info()
    catalog_sha256 = sha256_file(catalog)
    pending = []
    for cell in selected:
        cell = {**cell, "models": [models[p[0]].artifact_ref for p in cell["players"]],
                "catalog_sha256": catalog_sha256,
                "max_game_plies": MAX_GAME_PLIES, "leaf_batch": leaf_batch,
                "inference": info["configuration"]}
        if not _completed(results / f"{cell['name']}.json", cell):
            pending.append(cell)
    options = dict(workers=workers, concurrent=concurrent, combine=combine, leaf_batch=leaf_batch,
                   catalog=catalog, provider=info["resolved_provider"])
    if gpus > 1 and len(pending) > combine:
        if info["resolved_provider"] == "CPUExecutionProvider" or not any(
            model.uses_onnx_runtime for model in models.values()
        ):
            raise ValueError("multiple GPU lanes need a GPU actor and execution provider")
        play_gpu_lanes(pending, actors, results, gpus, options)
    else:
        play_batches(pending, models, results, **options)


def pooled(results: Path, pairing: str) -> dict:
    """Pooled pair-score statistics of finished cells, per seed and overall, with 95%
    normal interval and Elo."""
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
    return {
        "pairs": int(len(values)), "score": mean, "low": mean - half, "high": mean + half,
        "elo": score_to_elo(mean, clip=1e-6),
        "elo_low": score_to_elo(mean - half, clip=1e-6),
        "elo_high": score_to_elo(mean + half, clip=1e-6),
        "sd": sd,
        "by_seed": {s: float(np.concatenate(v).mean()) for s, v in by_seed.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m splendor_ai.arena.cells", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--actors", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairing", action="append", required=True, metavar="ID=A[@SETTING]:B[@SETTING]")
    parser.add_argument("--cells", type=int, default=10)
    parser.add_argument("--cell-pairs", type=int, default=250)
    parser.add_argument("--root", type=int, required=True)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--budget", type=int, help="budget of a player without a setting (default: eat)")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int)
    parser.add_argument("--combine", type=int, default=5)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--gpus", type=int, default=1, help="visible GPUs for independent cell batches")
    parser.add_argument("--concurrent", type=int)
    parser.add_argument("--leaf-batch", type=int, help="default: 16 with an EAT setting, otherwise 1")
    parser.add_argument("--belief-temperature", type=float)
    parser.add_argument("--belief-floor", type=float)
    parser.add_argument("--belief-max-concealed", type=int)
    args = parser.parse_args()
    if args.belief_temperature is None and (args.belief_floor, args.belief_max_concealed) != (None, None):
        parser.error("--belief-floor and --belief-max-concealed need --belief-temperature")
    belief = (None if args.belief_temperature is None
              else {"temperature": args.belief_temperature, "floor": args.belief_floor or 0.0,
                    **({} if args.belief_max_concealed in (None, 1)
                       else {"max_concealed": args.belief_max_concealed})})
    if belief is not None and not any(player[1] is belief for pairing in args.pairing
                                      for player in _players(pairing, args.budget, belief)):
        parser.error("belief flags reach only players with a `b` setting (e.g. 512m0b); "
                     "named EAT settings play their own belief")
    last = args.cells - 1 if args.last is None else args.last
    selected = [c for p in args.pairing
                for c in pairing_cells(p, seed=args.seed, cells=args.cells, cell_pairs=args.cell_pairs,
                                       root=args.root, offset=args.offset, budget=args.budget,
                                       belief=belief)
                if args.first <= c["cell"] <= last]
    play_cells(selected, args.actors, args.results, workers=args.workers, concurrent=args.concurrent,
               combine=args.combine, leaf_batch=args.leaf_batch, gpus=args.gpus)


if __name__ == "__main__":
    main()
