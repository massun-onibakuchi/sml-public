"""Self-play PPO: own-turn λ-return labels and recoverable runs."""

from pathlib import Path

import numpy as np
import pytest
import torch

from splendor_ai.ppo.value_targets import Trajectories, lambda_returns

CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def test_lambda_returns_decay_per_own_turn_with_the_bootstrap_states_lambda() -> None:
    """MAIN and its CLEANUP share a turn (no decay), a forced turn still advances the
    clock, and each backup uses the λ of the state it bootstraps from."""
    turn = np.array([0, 0, 2, 3])  # MAIN, its CLEANUP, then a forced turn is skipped
    estimates = np.array([0.1, 0.2, 0.3, 0.4])
    terminal = np.full(4, -1.0)
    lam = np.array([0.0, 0.5, 0.9, 0.8])
    trajectories = Trajectories.from_rows(np.zeros(4), np.zeros(4), turn)
    returns = lambda_returns(estimates, terminal, lam, trajectories)
    g3 = -1.0
    g2 = (1 - 0.8) * 0.4 + 0.8 * g3
    g1 = (1 - 0.9**2) * 0.3 + 0.9**2 * g2
    np.testing.assert_allclose(returns, [g1, g1, g2, g3], rtol=0.0, atol=1e-12)
    # λ = 1 is the terminal outcome; λ = 0 the estimate of the next own turn (a MAIN
    # shares its CLEANUP's return: λ^0 = 1).
    np.testing.assert_array_equal(
        lambda_returns(estimates, terminal, np.ones(4), trajectories), terminal
    )
    np.testing.assert_allclose(
        lambda_returns(estimates, terminal, np.zeros(4), trajectories),
        [0.3, 0.3, 0.4, -1.0],
    )


def test_wdl_labels_keep_draw_mass_and_seats_never_mix() -> None:
    """Two seats of one game are separate trajectories with their own outcomes."""
    game = np.array([0, 0, 0, 0])
    seat = np.array([0, 0, 1, 1])
    trajectories = Trajectories.from_rows(game, seat, np.array([0, 1, 0, 1]))
    probabilities = np.array(
        [[0.2, 0.6, 0.2], [0.1, 0.8, 0.1], [0.3, 0.4, 0.3], [0.5, 0.0, 0.5]]
    )
    labels = lambda_returns(
        probabilities, np.eye(3)[[1, 1, 2, 2]], np.full(4, 0.5), trajectories
    )
    np.testing.assert_allclose(labels.sum(axis=1), 1.0)
    np.testing.assert_allclose(labels[0], 0.5 * probabilities[1] + 0.5 * np.eye(3)[1])
    np.testing.assert_allclose(labels[2], 0.5 * probabilities[3] + 0.5 * np.eye(3)[2])
    with pytest.raises(ValueError, match="grouped"):
        Trajectories.from_rows(np.zeros(3), np.array([0, 1, 0]), np.arange(3))


def test_return_plan_handles_unequal_trajectories_and_clock_resets() -> None:
    """Length sorting must neither reorder output rows nor bridge games or seats."""
    trajectories = Trajectories.from_rows(
        np.array([0, 0, 0, 0, 1, 1]),
        np.array([0, 1, 1, 1, 0, 0]),
        np.array([10, 0, 0, 2, 0, 1]),
    )
    estimates = np.array([0.9, 0.1, 0.2, 0.4, 0.6, 0.8])
    terminal = np.array([-1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        lambda_returns(estimates, terminal, np.full(6, 0.5), trajectories),
        [-1.0, 0.55, 0.55, 1.0, 0.4, 0.0],
    )
    empty = np.array([], dtype=np.int64)
    empty_plan = Trajectories.from_rows(empty, empty, empty)
    np.testing.assert_array_equal(
        lambda_returns(np.empty((0, 3)), np.empty((0, 3)), empty, empty_plan),
        np.empty((0, 3)),
    )


@pytest.mark.parametrize("clock_dtype", [np.int64, np.uint32])
def test_return_plan_rejects_a_backwards_own_turn_clock(clock_dtype) -> None:
    with pytest.raises(ValueError, match="clock runs backwards"):
        Trajectories.from_rows(
            np.zeros(2), np.zeros(2), np.array([2, 1], dtype=clock_dtype)
        )


def _definition(checkpoint) -> dict:
    return {
        "contract": "sml-ppo-run-v8",
        "initialization": {"kind": "checkpoint", "checkpoint": checkpoint.artifact_ref},
        "game": {
            "game_contract": "sml-game-2p-blind-v1",
            "catalog": {
                "contract": "sml-standard-catalog-v1",
                "payload_sha256": "9f3682c637b2d765494140620ca0bfb1ba44440460b054f7b96b9922efc5b078",
            },
            "candidate_contract": "sml-staged-action-v3",
        },
        "max_game_plies": 160,
        "run_seed": 7,
        "iteration_bound": 4,
        "rollout": {
            "pairs": 3,
            "history": {"share": 0.34, "size": 1, "snapshot_every": 1},
            "cap_halt_share": 1.0,
        },
        "advantage": {"lambda": {"opening": 0.9, "end": 0.95}, "normalize": True},
        "critic": {"lambda": {"opening": 0.5, "end": 1.0}, "loss_weight": 0.25},
        "policy": {
            "law": "staged",
            "clip": 0.2,
            "regularizer": {
                "kind": "stage",
                "coefficients": {"family": 0.01, "intent": 0.01, "parameter": 0.01},
                "reference": {"null_share": 0.03125, "family": "marginal"},
            },
            "reference_kl": {"alpha": 0.1, "refresh_every": 3},
        },
        "update": {
            "value_warmup_iterations": 1,
            "value_warmup_epochs": 1,
            "epochs": 2,
            "minibatch": 64,
            "target_kl": 10.0,
            "gradient_clip": 0.5,
            "adamw": {"learning_rate": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
            "average": {"decay": 0.9},
        },
        "parity_max_abs_gap": 5e-4,
        "probe": None,
    }


def _records(run: Path) -> list[dict]:
    from splendor_ai.ppo.run import iteration_records

    records = []
    for record in iteration_records(run):
        records.append({k: v for k, v in record.items() if not k.startswith(("seconds", "arenas"))})
        records[-1]["games"] = [(a["opponent"], a["games"]) for a in record["arenas"]]
    return records


def test_an_interrupted_run_resumes_to_the_uninterrupted_run(checkpoint, tmp_path: Path) -> None:
    """A commit carries everything the next iteration reads: network, optimizer moments,
    snapshot pool, sampling RNG, the parameter average and, through a retained actor, the
    reference policy."""
    from splendor_ai.eat.model import load_eat_checkpoint
    from splendor_ai.ppo.run import run_ppo

    definition = _definition(checkpoint)
    locations = {checkpoint.artifact_ref["payload_sha256"]: checkpoint.root}

    def run(root: Path, stop_after: int | None = None) -> dict:
        return run_ppo(definition, locations, run_root=root, catalog_path=CATALOG,
                       concurrent_games=4, parallel_workers=1, stop_after=stop_after)

    straight = run(tmp_path / "straight")
    # Interrupted after the first policy update (iteration 1 follows one value-only
    # iteration): moments, pool and RNG cross the boundary, and iteration 2 rebuilds its
    # reference from commit 0, which is outside the one-actor pool; iteration 3 resets it.
    assert run(tmp_path / "resumed", stop_after=2)["iterations"] == 2
    resumed = run(tmp_path / "resumed")
    assert straight["iterations"] == resumed["iterations"] == 4
    expected, actual = (_records(Path(r["run"])) for r in (straight, resumed))
    assert [r["iteration"] for r in actual] == [0, 1, 2, 3]
    assert [r["reference_iteration"] for r in actual] == [0, 0, 0, 3]
    assert any(opponent != "self" for opponent, _ in actual[2]["games"])
    # Only the learner's seat of a snapshot game trains; self-play trains every seat.
    assert actual[0]["learner_rows"] == actual[0]["rows"]
    assert actual[2]["learner_rows"] < actual[2]["rows"]
    assert actual == expected
    weights, averages = (
        [
            load_eat_checkpoint(Path(r["run"]) / f"commits/00004/{name}.pt").state_dict()
            for r in (straight, resumed)
        ]
        for name in ("actor", "average")
    )
    for states in (weights, averages):
        assert all(torch.equal(states[0][name], states[1][name]) for name in states[0])
    # The average trails the actor: it is neither the actor nor the initial weights.
    initial = checkpoint.model().state_dict()
    moved = [name for name in initial if not torch.equal(initial[name], weights[0][name])]
    assert moved
    for name in moved:
        assert not torch.equal(averages[0][name], weights[0][name])
        assert not torch.equal(averages[0][name], initial[name])


def test_a_behavior_parity_miss_halts_the_run_for_good(checkpoint, tmp_path: Path) -> None:
    """No step is taken on rows whose recorded behavior law the policy does not reproduce:
    the run records the halt with its evidence and never resumes."""
    import json

    from splendor_ai.ppo.run import run_ppo

    definition = {**_definition(checkpoint), "parity_max_abs_gap": 1e-12}
    locations = {checkpoint.artifact_ref["payload_sha256"]: checkpoint.root}

    def run() -> dict:
        return run_ppo(definition, locations, run_root=tmp_path, catalog_path=CATALOG,
                       concurrent_games=4, parallel_workers=1)

    with pytest.raises(ValueError, match="halted at iteration 0: behavior parity"):
        run()
    (halt_path,) = tmp_path.glob("*/halt.json")
    halt = json.loads(halt_path.read_text())
    assert halt["reason"] == "behavior parity"
    assert halt["evidence"]["parity_max_abs_gap"] > 1e-12
    assert not (halt_path.parent / "commits/00001").exists()
    with pytest.raises(ValueError, match="halted at iteration 0"):
        run()


def test_the_kl_guard_rejects_the_minibatch_that_crosses_it(checkpoint, tmp_path: Path) -> None:
    """The categorical KL of a minibatch's forward is read before its step: the first
    minibatch (still the starting policy) steps, the next one that crosses the threshold
    takes no step and ends the iteration."""
    from splendor_ai.ppo.run import run_ppo

    definition = _definition(checkpoint)
    definition = {
        **definition,
        "iteration_bound": 2,
        "update": {**definition["update"], "target_kl": 1e-7},
    }
    locations = {checkpoint.artifact_ref["payload_sha256"]: checkpoint.root}
    result = run_ppo(definition, locations, run_root=tmp_path, catalog_path=CATALOG,
                     concurrent_games=4, parallel_workers=1)
    update = _records(Path(result["run"]))[1]["update"]
    assert not update["value_only"]
    assert update["stopped_by_kl"] and update["stopping_kl"] > 1e-7
    assert update["steps"] == len(update["categorical_kl"]) == 1
    assert update["categorical_kl"][0] <= 1e-7
    assert update["epochs_completed"] == 0


def test_the_entropy_bonus_broadens_and_the_reference_kl_restrains_the_same_update(
    checkpoint, tmp_path: Path
) -> None:
    """From the same rows and minibatch order, the bonus leaves a broader policy than no
    term, and a strong reference KL (whose first reference is the starting policy) leaves
    the policy closer to where the update began."""
    from splendor_ai.ppo.run import run_ppo

    base = _definition(checkpoint)
    locations = {checkpoint.artifact_ref["payload_sha256"]: checkpoint.root}

    def update(name: str, regularizer, anchor) -> dict:
        definition = {
            **base,
            "iteration_bound": 1,
            "policy": {
                "law": "leaf", "clip": 0.2, "regularizer": regularizer, "reference_kl": anchor,
            },
            "update": {**base["update"], "value_warmup_iterations": 0},
        }
        result = run_ppo(definition, locations, run_root=tmp_path / name, catalog_path=CATALOG,
                         concurrent_games=4, parallel_workers=1)
        return _records(Path(result["run"]))[0]["update"]

    plain = update("plain", None, None)
    broadened = update("bonus", {"kind": "entropy", "coefficient": 10.0}, None)
    anchored = update("anchored", None, {"alpha": 50.0, "refresh_every": 3})
    assert broadened["entropy_main_before"] == plain["entropy_main_before"]
    assert broadened["entropy_main_after"] > plain["entropy_main_after"]
    assert anchored["realized_kl_categorical"] < plain["realized_kl_categorical"]


def _tree_rows():
    """Two packed rows with their action trees: a MAIN decision (the null, a gain of
    three returns, a gain of one, a purchase of two payments, a reservation) and a CLEANUP
    decision of three choices, with one padded slot; the uniform stage reference."""
    from splendor_ai.bindings._cppsml import _stage_reference
    from splendor_ai.ppo.action_tree import tree_grid

    rows = [
        [(0, 0, True), (0, 1, False), (0, 1, False), (0, 1, False), (0, 2, False),
         (2, 3, False), (2, 3, False), (1, 4, False)],
        [(4, 0, False), (4, 1, False), (4, 2, False)],
    ]
    width = 8
    flat = [leaf for row in rows for leaf in row]
    columns = {
        "tree_family": np.array([leaf[0] for leaf in flat], dtype=np.uint8),
        "tree_intent": np.array([leaf[1] for leaf in flat], dtype=np.uint16),
        "null_take": np.array([leaf[2] for leaf in flat], dtype=bool),
    }
    offsets = np.cumsum([0, *(len(row) for row in rows)])
    columns["stage_reference"] = _stage_reference(offsets, *columns.values(), None)
    pad = np.concatenate([index * width + np.arange(len(row)) for index, row in enumerate(rows)])
    masks = torch.zeros(len(rows) * width, dtype=torch.bool)
    masks[torch.from_numpy(pad)] = True
    tree = tree_grid(columns, pad, np.arange(len(flat)), (len(rows), width), torch.device("cpu"))
    return rows, masks.reshape(len(rows), width), tree


def test_the_stage_regularizer_drops_only_the_credit_for_children_entropy() -> None:
    """With equal coefficients and the uniform stage reference, Ω is worth c KL(π ‖ m)
    and its gradient is the flat bonus's, -c ∇H(π), less the terms through which the flat
    bonus pays a family for its intents' entropy and an intent for its parameters':
    `+ c Σ_f H(G | f) ∇P_F(f) + c Σ_g H(P | g) ∇π(g)`, the conditional entropies held fixed.
    Padding gets no gradient."""
    from splendor_ai.ppo.action_tree import stage_regularizer
    from splendor_ai.training.objective import masked_entropy, masked_log_softmax

    rows, masks, tree = _tree_rows()
    c = 0.05
    logits = (torch.randn(masks.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
              * 2).requires_grad_(True)
    logp = masked_log_softmax(logits, masks)
    omega = stage_regularizer(logp, masks, tree, {"family": c, "intent": c, "parameter": c})
    (gradient,) = torch.autograd.grad(omega.sum(), logits, retain_graph=True)

    probability = logp.exp()
    flat = -c * masked_entropy(logp, masks)
    credits, kl = [], []
    for index, row in enumerate(rows):
        p = probability[index, : len(row)]
        intents = sorted({leaf[1] for leaf in row})
        family_of = {leaf[1]: leaf[0] for leaf in row}
        families = sorted(set(family_of.values()))
        member = {g: torch.tensor([leaf[1] == g for leaf in row]) for g in intents}
        intent_mass = {g: p[member[g]].sum() for g in intents}
        family_mass = {
            f: sum(intent_mass[g] for g in intents if family_of[g] == f) for f in families
        }

        def entropy(weights) -> torch.Tensor:
            weights = torch.stack(list(weights)).detach()
            return -(weights * weights.log()).sum()

        credit = sum(
            entropy(intent_mass[g] / family_mass[f] for g in intents if family_of[g] == f)
            * family_mass[f]
            for f in families
        ) + sum(entropy(p[member[g]] / intent_mass[g]) * intent_mass[g] for g in intents)
        credits.append(c * credit)
        # The uniform reference over the tree: families, intents per family, leaves per intent.
        m = torch.tensor([
            1 / len(families)
            / sum(1 for g in intents if family_of[g] == leaf[0])
            / int(member[leaf[1]].sum())
            for leaf in row
        ], dtype=torch.float64)
        kl.append((p * (p.log() - m.log())).sum().detach())
    (target,) = torch.autograd.grad((flat + torch.stack(credits)).sum(), logits)
    torch.testing.assert_close(omega.detach(), c * torch.stack(kl))
    torch.testing.assert_close(gradient, target)
    assert torch.isfinite(gradient).all() and (gradient[~masks] == 0).all()


def test_the_family_prior_minimizes_the_family_kl_on_legal_sets() -> None:
    """ρ minimizes the mean KL from each row's family law to ρ restricted to that row's
    legal families: every small move of ρ raises it, with every family legal ρ is the mean
    family law, and a family legal nowhere gets no share."""
    from splendor_ai.ppo.action_tree import fit_family_prior

    rng = np.random.default_rng(3)
    legal = rng.random((400, 3)) < 0.6
    legal[:, 0] = True
    mass = rng.dirichlet(np.ones(3), 400) * legal
    mass /= mass.sum(1, keepdims=True)

    def objective(prior: np.ndarray) -> float:
        restricted = legal * prior
        restricted /= restricted.sum(1, keepdims=True)
        safe = np.where(mass > 0, mass / np.where(restricted > 0, restricted, 1.0), 1.0)
        return float((mass * np.log(safe)).sum(1).mean())

    prior = fit_family_prior(mass, legal)
    assert abs(prior.sum() - 1.0) < 1e-12
    best = objective(prior)
    for direction in ([1, -1, 0], [0, 1, -1], [1, 0, -1]):
        for step in (1e-3, -1e-3):
            assert objective(prior + step * np.array(direction)) > best
    dense = rng.dirichlet(np.ones(3), 400)
    np.testing.assert_allclose(
        fit_family_prior(dense, np.ones((400, 3), dtype=bool)), dense.mean(0), atol=1e-10
    )
    two = rng.dirichlet(np.ones(2), 400)
    absent = fit_family_prior(np.c_[two, np.zeros(400)], np.c_[np.ones((400, 2), bool), np.zeros(400, bool)])
    np.testing.assert_allclose(absent, [*two.mean(0), 0.0], atol=1e-10)


def test_the_reference_kl_is_the_mode_seeking_direction_and_ignores_padding() -> None:
    """KL(π_θ ‖ π_ref) stays below ln 2 for a policy concentrated inside a uniform
    reference's support, where the mass-covering direction would be large; padded
    candidates get no gradient."""
    from splendor_ai.training.objective import masked_log_softmax
    from splendor_ai.ppo.objective import _reference_kl

    masks = torch.tensor([[True, True, False]])
    logits = torch.tensor([[0.0, -14.0, 3.0]], requires_grad=True)
    reference = masked_log_softmax(torch.zeros(1, 3), masks)
    kl = _reference_kl(masked_log_softmax(logits, masks), reference, masks)
    assert float(kl) < np.log(2.0)
    kl.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 2] == 0.0


@pytest.mark.parametrize(
    ("average", "message"),
    [({"decay": 1.0}, "average.decay"), ({"decay": 0.9, "every": 2}, "PPO average")],
)
def test_the_average_is_closed_and_bounded(checkpoint, average: dict, message: str) -> None:
    from splendor_ai.ppo.contracts import resolve_ppo_run

    definition = _definition(checkpoint)
    definition["update"] = {**definition["update"], "average": average}
    locations = {checkpoint.artifact_ref["payload_sha256"]: checkpoint.root}
    with pytest.raises(ValueError, match=message):
        resolve_ppo_run(definition, locations)


def test_the_parameter_average_decays_toward_the_module_and_copies_its_buffers() -> None:
    from splendor_ai.training.optimization import update_average

    class Module(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([value]))
            self.register_buffer("count", torch.tensor([value]))

    average, module = Module(0.0), Module(1.0)
    update_average(average, module, 0.75)
    torch.testing.assert_close(average.weight.detach(), torch.tensor([0.25]))
    update_average(average, module, 0.75)
    torch.testing.assert_close(average.weight.detach(), torch.tensor([0.4375]))
    assert average.count == 1.0
