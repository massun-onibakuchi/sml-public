"""Self-play PPO: rollouts, recoverable iteration commits and probes.

Iteration `k` plays the actor of commit `k` against itself (both seats train) and, once a
snapshot pool exists, against uniformly drawn snapshots (only the learner's seat trains),
the arenas recording the training seats' rows as they play
([rollout](rollout.py)); updates ([objective](objective.py));
and publishes commit `k + 1`. A commit is
one directory written atomically: the learner state (model, optimizer, snapshot pool,
sampling RNG, the parameter average of a run that averages), the iteration's immutable
record and the next actor as weights and ONNX, with the averaged actor beside it. Resume
continues from the newest commit, so an interruption loses at most
the iteration in flight. Every published actor is both the raw policy and the PUCT
evaluator. With a reference KL, iteration `k`'s reference is the actor of commit
`R ⌊k / R⌋`, whose weights stay until the next reset. The rollouts, the snapshot pool and
the reference read the actor, never its average.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from splendor_ai.bindings import SEARCH_POLICY_CONTRACT, derive64
from splendor_ai.training.checkpoint import export_onnx_model
from splendor_ai.eat.actor import OnnxModelArtifact, open_onnx_model
from splendor_ai.eat.model import EatPolicyValueModel, load_eat_checkpoint, save_eat_checkpoint
from splendor_ai.arena.play import RecordedMatchup, play_initial_setups, record_initial_setups
from splendor_ai.arena.results import ArenaGames
from splendor_ai.arena.statistics import pair_statistics
from splendor_ai.policies.evaluation import raw_policy
from splendor_ai.artifacts.output import atomic_output, replace_file
from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
from splendor_ai.ppo.contracts import (
    ResolvedPpoRun,
    resolve_ppo_run,
    stage_reference_null_share,
)
from splendor_ai.ppo.rollout import rollout_bank
from splendor_ai.training.optimization import build_adamw
from splendor_ai.ppo.objective import BehaviorParityError, ppo_update
from splendor_ai.training.runtime import validate_execution

PPO_ITERATION_CONTRACT = "sml-ppo-iteration-v7"


@dataclass
class _Learner:
    model: EatPolicyValueModel
    optimizer: torch.optim.Optimizer
    iteration: int
    pool: list[int]
    rng: np.random.Generator
    # The exponential moving average of the model's parameters, when the run averages.
    average: EatPolicyValueModel | None


@dataclass(frozen=True)
class _Execution:
    base: Path
    catalog_path: Path
    device: torch.device
    workers: int | None
    concurrent: int | None


class _Halt(Exception):
    def __init__(self, reason: str, evidence: Mapping[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.evidence = dict(evidence)


def _save_json(path: Path, value: Any) -> None:
    replace_file(path, (json.dumps(value, indent=2) + "\n").encode())


def _commit_path(base: Path, index: int) -> Path:
    return base / "commits" / f"{index:05d}"


def _commits(base: Path) -> list[int]:
    root = base / "commits"
    if not root.is_dir():
        return []
    return sorted(int(item.name) for item in root.iterdir() if item.name.isdigit())


def _new_learner(resolved: ResolvedPpoRun, device: torch.device) -> _Learner:
    model = copy.deepcopy(resolved.initial_model).to(device)
    # Fresh moments: a supervised parent's moments belong to a different objective.
    optimizer = build_adamw(
        model.parameters(), resolved.definition["update"]["adamw"], device_type=device.type
    )
    rng = np.random.default_rng(int(resolved.definition["run_seed"]))
    average = None
    if resolved.definition["update"]["average"] is not None:
        average = copy.deepcopy(model).eval().requires_grad_(False)
    return _Learner(model, optimizer, 0, [], rng, average)


def _commit(base: Path, learner: _Learner, record: Mapping[str, Any] | None) -> None:
    """Publish commit `learner.iteration`: state, the finished iteration's record, the
    next actor and, when the run averages, the averaged actor, as one directory that
    appears whole or not at all."""
    with atomic_output(_commit_path(base, learner.iteration), "PPO commit") as directory:
        state = {
            "model": learner.model.state_dict(), "optimizer": learner.optimizer.state_dict()
        }
        if learner.average is not None:
            state["average"] = learner.average.state_dict()
        torch.save(state, directory / "state.pt")
        (directory / "learner.json").write_text(
            json.dumps(
                {
                    "iteration": learner.iteration,
                    "pool": learner.pool,
                    "rng": learner.rng.bit_generator.state,
                }
            )
        )
        weights = save_eat_checkpoint(directory / "actor.pt", learner.model)
        actor = export_onnx_model(weights, directory / "actor-onnx")
        average = None
        if learner.average is not None:
            average = export_onnx_model(
                save_eat_checkpoint(directory / "average.pt", learner.average),
                directory / "average-onnx",
            ).artifact_ref
        if record is not None:
            _save_json(
                directory / "record.json",
                {**record, "next_actor": actor.artifact_ref, "next_average": average},
            )


def _restore(base: Path, learner: _Learner, index: int, device: torch.device) -> None:
    path = _commit_path(base, index)
    state = torch.load(path / "state.pt", map_location=device, weights_only=True)
    learner.model.load_state_dict(state["model"])
    if learner.average is not None:
        learner.average.load_state_dict(state["average"])
    # Saved groups carry the writing device's kernel choice; this device's rule applies, and
    # applying it before the load also places the step counters where that kernel wants them.
    optimizer = state["optimizer"]
    for group in optimizer["param_groups"]:
        group["fused"] = learner.optimizer.defaults["fused"]
    learner.optimizer.load_state_dict(optimizer)
    saved = json.loads((path / "learner.json").read_text())
    if saved["iteration"] != index:
        raise ValueError(f"PPO commit {index} names iteration {saved['iteration']}")
    learner.iteration = index
    learner.pool = list(saved["pool"])
    learner.rng.bit_generator.state = saved["rng"]


def _actor(base: Path, index: int) -> OnnxModelArtifact:
    return open_onnx_model(_commit_path(base, index) / "actor-onnx")


def _reference_index(run: Mapping[str, Any], iteration: int) -> int | None:
    """The commit whose actor is iteration `iteration`'s reference, if the run has one."""
    anchor = run["policy"]["reference_kl"]
    if anchor is None:
        return None
    return iteration - iteration % anchor["refresh_every"]


def _prune(
    base: Path, learner: _Learner, probe: Mapping[str, Any] | None, reference: int | None
) -> None:
    """Keep the two newest learner states, and the actors of the pool, of probe
    iterations, of the next iteration's reference and of the newest commit; averaged
    actors of probe iterations and of the newest commit; records stay."""
    for index in _commits(base):
        path = _commit_path(base, index)
        if index < learner.iteration - 1:
            (path / "state.pt").unlink(missing_ok=True)
        probed = probe is not None and index % probe["every"] == 0
        kept = index in (learner.iteration, reference) or index in learner.pool
        stale = [] if kept or probed else ["actor"]
        if index != learner.iteration and not probed:
            stale.append("average")
        for name in stale:
            (path / f"{name}.pt").unlink(missing_ok=True)
            if (path / f"{name}-onnx").exists():
                shutil.rmtree(path / f"{name}-onnx")


def _scores(games: ArenaGames) -> dict[str, Any]:
    scores = games.pair_scores()
    statistics = pair_statistics(scores)
    work = games.work_summary()
    return {
        "pairs": len(scores),
        "mean_pair_score": statistics["sample_mean"],
        "standard_error": statistics["standard_error"],
        "per_pair": scores.tolist(),
        "aggregate": games.aggregate(),
        "blind_reservations_chosen": work["blind_reservations_chosen"],
        "games_with_blind_reservation": work["games_with_blind_reservation"],
        "null_takes_chosen": work["null_takes_chosen"],
    }


class _Run:
    def __init__(self, resolved: ResolvedPpoRun, execution: _Execution) -> None:
        self.resolved = resolved
        self.run = resolved.definition
        self.execution = execution
        self.seed = int(self.run["run_seed"])
        # The reference network and the commit it was loaded from; a resume reloads it.
        self.reference: EatPolicyValueModel | None = None
        self.reference_index: int | None = None

    def _reference(self, iteration: int) -> EatPolicyValueModel | None:
        """Iteration `iteration`'s frozen reference: the actor of commit `R ⌊k / R⌋`."""
        index = _reference_index(self.run, iteration)
        if index is not None and index != self.reference_index:
            path = _commit_path(self.execution.base, index) / "actor.pt"
            self.reference = load_eat_checkpoint(path, map_location=self.execution.device)
            self.reference.eval().requires_grad_(False)
            self.reference_index = index
        return self.reference

    def _play(self, player_a, player_b, models, *, root: int, pairs: int):
        return play_initial_setups(
            player_a,
            player_b,
            {model.artifact_ref["payload_sha256"]: model for model in models},
            root=root,
            pairs=pairs,
            max_game_plies=self.run["max_game_plies"],
            catalog_path=self.execution.catalog_path,
            workers=self.execution.workers,
            concurrent=self.execution.concurrent,
        )

    def probe(self, actor: OnnxModelArtifact, iteration: int) -> dict[str, Any]:
        """The greedy actor against the probe opponent's greedy policy, and both under
        the probe search when configured."""
        probe = self.resolved.probe
        opponent = self.resolved.probe_opponent
        greedy = self._play(
            raw_policy(actor, "greedy"),
            raw_policy(opponent, "greedy"),
            (actor, opponent),
            root=derive64(self.seed, "ppo-probe-greedy", (iteration,)),
            pairs=probe["greedy_pairs"],
        )
        out = {"settings": probe, "greedy": _scores(greedy)}
        if probe["searched"] is not None:
            def searched(model: OnnxModelArtifact) -> dict[str, Any]:
                return {
                    "contract": SEARCH_POLICY_CONTRACT,
                    "model": model.artifact_ref,
                    "search": probe["searched"]["search"],
                }

            arena = self._play(
                searched(actor),
                searched(opponent),
                (actor, opponent),
                root=derive64(self.seed, "ppo-probe-searched", (iteration,)),
                pairs=probe["searched"]["pairs"],
            )
            out["searched"] = _scores(arena)
        return out

    def rollout(self, learner: _Learner, actor: OnnxModelArtifact):
        """Self-play pairs plus, when a pool exists, pairs against uniformly drawn
        snapshots, all played in one native run; the training seats' bank and the arena
        summaries."""
        settings = self.run["rollout"]
        history = settings["history"]
        pairs = settings["pairs"]
        history_pairs = (
            int(round(pairs * history["share"])) if history and learner.pool else 0
        )
        behavior = raw_policy(actor)
        root = (self.seed, "ppo-rollout")
        models = {actor.artifact_ref["payload_sha256"]: actor}
        matchups, opponents = [], []
        if pairs > history_pairs:
            matchups.append(RecordedMatchup(
                behavior, behavior, "both", derive64(*root, (learner.iteration, 0)),
                pairs - history_pairs,
            ))
            opponents.append("self")
        if history_pairs:
            size = min(len(learner.pool), history["size"])
            drawn = learner.rng.choice(len(learner.pool), size=size, replace=False)
            chosen = [learner.pool[i] for i in drawn]
            shares = [history_pairs // size + (i < history_pairs % size) for i in range(size)]
            for index, (snapshot, count) in enumerate(zip(chosen, shares, strict=True)):
                if count == 0:
                    continue
                opponent = _actor(self.execution.base, snapshot)
                models[opponent.artifact_ref["payload_sha256"]] = opponent
                matchups.append(RecordedMatchup(
                    behavior, raw_policy(opponent), "player_a",
                    derive64(*root, (learner.iteration, 1 + index)), count,
                ))
                opponents.append(snapshot)
        played, rows = record_initial_setups(
            matchups,
            models,
            max_game_plies=self.run["max_game_plies"],
            catalog_path=self.execution.catalog_path,
            workers=self.execution.workers,
            concurrent=self.execution.concurrent,
        )
        arenas = []
        for opponent, games in zip(opponents, played, strict=True):
            summary = {"opponent": opponent, **games.work_summary(), "aggregate": games.aggregate()}
            if opponent != "self":
                summary["learner_pair_score"] = pair_statistics(games.pair_scores())["sample_mean"]
            arenas.append(summary)
        bank = rollout_bank(
            rows, catalog_path=self.execution.catalog_path,
            null_share=stage_reference_null_share(self.run),
        )
        return bank, arenas

    def iteration(self, learner: _Learner) -> dict[str, Any]:
        started = time.perf_counter()
        base = self.execution.base
        actor = _actor(base, learner.iteration)
        record: dict[str, Any] = {
            "contract": PPO_ITERATION_CONTRACT,
            "run_identity": self.resolved.identity,
            "iteration": learner.iteration,
            "actor": actor.artifact_ref,
        }
        probe = self.resolved.probe
        if probe is not None and learner.iteration % probe["every"] == 0:
            record["probe"] = self.probe(actor, learner.iteration)
        t0 = time.perf_counter()
        bank, arenas = self.rollout(learner, actor)
        games = sum(a["games"] for a in arenas)
        decisions = sum(a["decisions"] for a in arenas)
        record |= {
            "arenas": arenas,
            "rows": decisions,
            "learner_rows": len(bank),
            "games": games,
            "capped_games": sum(a["capped_games"] for a in arenas),
            "blind_reservations_chosen": sum(a["blind_reservations_chosen"] for a in arenas),
            "null_takes_chosen": sum(a["null_takes_chosen"] for a in arenas),
            "mean_game_decisions": decisions / max(1, games),
            "seconds_rollout": time.perf_counter() - t0,
        }
        if record["capped_games"] > self.run["rollout"]["cap_halt_share"] * games:
            raise _Halt("cap rate", record)
        reference = self._reference(learner.iteration)
        record["reference_iteration"] = self.reference_index if reference is not None else None
        t0 = time.perf_counter()
        try:
            record["update"] = ppo_update(
                learner.model, learner.optimizer, bank,
                run=self.run, reference=reference, average=learner.average, rng=learner.rng,
                device=self.execution.device,
                value_only=learner.iteration < self.run["update"]["value_warmup_iterations"],
            )
        except BehaviorParityError as error:
            raise _Halt("behavior parity", {"parity_max_abs_gap": error.gap}) from error
        except FloatingPointError as error:
            raise _Halt("non-finite loss", {}) from error
        record["seconds_update"] = time.perf_counter() - t0
        history = self.run["rollout"]["history"]
        if history and learner.iteration % history["snapshot_every"] == 0:
            learner.pool = (learner.pool + [learner.iteration])[-history["size"] :]
        learner.iteration += 1
        record["seconds_iteration"] = time.perf_counter() - started
        return record


def run_ppo(
    definition: Mapping[str, Any],
    artifact_locations: Mapping[str, str | Path],
    *,
    run_root: str | Path,
    catalog_path: str | Path,
    device_type: str = "cpu",
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """Run or resume a PPO run up to its iteration bound (or the absolute `stop_after`).

    The run directory is `run_root/<identity>`; the bound is excluded from identity, so
    raising it extends the same run. A halted run never resumes.
    """
    validate_execution(device_type, 0)
    resolved = resolve_ppo_run(definition, artifact_locations)
    base = Path(run_root).absolute() / resolved.identity
    (base / "commits").mkdir(parents=True, exist_ok=True)
    halt_path = base / "halt.json"
    if halt_path.exists():
        halt = json.loads(halt_path.read_text())
        raise ValueError(f"PPO run halted at iteration {halt['iteration']}: {halt['reason']}")
    definition_path = base / "run.json"
    if not definition_path.exists():
        _save_json(definition_path, {"identity": resolved.identity, "definition": resolved.definition})
    for stale in (base / "commits").glob(".*"):
        shutil.rmtree(stale)  # an interrupted commit's scratch directory
    device = torch.device(device_type)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False  # parity with the float32 ONNX actor
    execution = _Execution(base, Path(catalog_path), device, parallel_workers, concurrent_games)
    run = _Run(resolved, execution)
    learner = _new_learner(resolved, device)
    committed = _commits(base)
    if committed:
        _restore(base, learner, committed[-1], device)
    else:
        _commit(base, learner, None)
    target = resolved.iteration_bound if stop_after is None else min(stop_after, resolved.iteration_bound)
    while learner.iteration < target:
        try:
            record = run.iteration(learner)
        except _Halt as halt:
            _save_json(halt_path, {"iteration": learner.iteration, "reason": halt.reason,
                                   "evidence": halt.evidence})
            raise ValueError(f"PPO run halted at iteration {learner.iteration}: {halt.reason}") from halt
        _commit(base, learner, record)
        _prune(base, learner, resolved.probe, _reference_index(resolved.definition, learner.iteration))
        update = record["update"]
        print(json.dumps({
            "iteration": record["iteration"], "learner_rows": record["learner_rows"],
            "blind_reservations_chosen": record["blind_reservations_chosen"],
            "null_takes_chosen": record["null_takes_chosen"],
            "steps": update["steps"],
            "realized_kl_categorical": update["realized_kl_categorical"],
            "entropy_main_after": update["entropy_main_after"],
            "entropy_family_main_after": update["tree_main"]["entropy_family_after"],
            "entropy_intent_main_after": update["tree_main"]["entropy_intent_after"],
            "entropy_parameter_main_after": update["tree_main"]["entropy_parameter_after"],
            "top1_main_after": update["top1_main_after"],
            "reference_kl_main_after": update["reference_kl_main_after"],
            "explained_variance_pre_update": update["explained_variance_pre_update"],
            "stopped_by_kl": update["stopped_by_kl"], "value_only": update["value_only"],
            "seconds_iteration": record["seconds_iteration"],
        }), file=sys.stderr, flush=True)
    # Keyed by iteration and settings: raising the bound later probes the new final actor,
    # and changed probe settings probe it again rather than reuse another evaluation.
    if learner.iteration >= resolved.iteration_bound and resolved.probe is not None:
        settings = sha256_bytes(canonical_json_bytes(resolved.probe))[:16]
        final_probe = base / f"final-probe-{learner.iteration:05d}-{settings}.json"
        if not final_probe.exists():
            probe = run.probe(_actor(base, learner.iteration), learner.iteration)
            _save_json(final_probe, {"iteration": learner.iteration, **probe})
    return {
        "identity": resolved.identity,
        "run": str(base),
        "iterations": learner.iteration,
        "iteration_bound": resolved.iteration_bound,
        "actor": _actor(base, learner.iteration).artifact_ref,
    }


def iteration_records(run: str | Path) -> list[dict[str, Any]]:
    """A run directory's iteration records in iteration order: one per published commit
    after the first (never an interrupted commit's scratch), each under its own contract."""
    return [
        json.loads((_commit_path(Path(run), index) / "record.json").read_text())
        for index in _commits(Path(run))
        if index > 0
    ]


__all__ = ["PPO_ITERATION_CONTRACT", "iteration_records", "run_ppo"]
