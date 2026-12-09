import numpy as np
import pytest

from splendor_ai.arena.tuning import _resolve, _statistics
from splendor_ai.artifacts.kinds import EAT_ONNX_KIND
from splendor_ai.bindings import PUCT_CONTRACT


@pytest.fixture
def request_data():
    return {
        "contract": "sml-search-tuning-v1",
        "models": [{"kind": EAT_ONNX_KIND, "payload_sha256": "a" * 64}],
        "baseline": {
            "contract": PUCT_CONTRACT,
            "simulation_budget": 8,
            "model_simulations": 8,
            "c_puct": 1.0,
            "prior_temperature": 1.0,
            "fpu_reduction": 0.0,
            "root_noise": None,
            "move_selection": {"temperature": 0.0, "opening": None},
            "reuse_tree": False,
            "cleanup": None,
            "proof": None,
        },
        "space": {"prior_temperature": {"low": 0.5, "high": 2.0}},
        "initial_points": [],
        "trials": 3,
        "startup_trials": 2,
        "sampler_seed": 2,
        "tuning_root": "3",
        "confirmation_root": "4",
        "tuning_pairs": 2,
        "confirmation_pairs": 2,
        "max_game_plies": 160,
    }


def test_actor_correlation_does_not_create_independent_replicates():
    scores = np.array([[0.0, 0.5, 1.0, 0.5]])
    single = _statistics(scores)
    duplicated = _statistics(np.repeat(scores, 4, axis=0))
    assert duplicated["standard_error"] == pytest.approx(single["standard_error"])
    assert duplicated["lower_bound"] == pytest.approx(single["lower_bound"])
    # Opposite outcomes on one setup cancel rather than add variance.
    balanced = _statistics(np.concatenate((scores, 1 - scores)))
    assert balanced["sample_mean"] == 0.5
    assert balanced["standard_error"] == 0


def test_tuning_rejects_holdout_leakage_and_budget_tuning(request_data):
    request = request_data
    request["confirmation_root"] = request["tuning_root"]
    with pytest.raises(ValueError, match="roots must differ"):
        _resolve(request)
    request["confirmation_root"] = "1"
    request["space"]["simulation_budget"] = {"low": 32, "high": 256}
    with pytest.raises(ValueError, match="tuning space fields"):
        _resolve(request)


@pytest.mark.parametrize("name", ["c_puct", "prior_temperature"])
@pytest.mark.parametrize("low", [0.0, -0.1, float("nan")])
def test_log_search_rejects_nonpositive_or_nonfinite_endpoints(name, low, request_data):
    request = request_data
    request["space"] = {name: {"low": low, "high": 2.0}}
    request["initial_points"] = []
    with pytest.raises(ValueError, match=rf"{name}\.low"):
        _resolve(request)


@pytest.mark.parametrize("space", [{}, {"prior_opening": {"low": 8, "high": 16}}])
def test_tuning_rejects_empty_or_unsupported_dimensions(space, request_data):
    request = request_data
    request["space"] = space
    request["initial_points"] = []
    with pytest.raises(ValueError, match="tuning space fields"):
        _resolve(request)


@pytest.mark.parametrize(
    "point",
    [{}, {"prior_temperature": 1.0, "c_puct": 0.75}],
)
def test_initial_points_cannot_omit_or_change_unselected_dimensions(point, request_data):
    request = request_data
    request["space"] = {"prior_temperature": {"low": 0.5, "high": 2.0}}
    request["initial_points"] = [point]
    with pytest.raises(ValueError, match="initial point fields"):
        _resolve(request)


@pytest.mark.parametrize("temperature", [0.25, 3.0])
def test_temperature_baseline_control_must_be_inside_search_range(temperature, request_data):
    request = request_data
    request["baseline"]["prior_temperature"] = temperature
    request["space"] = {"prior_temperature": {"low": 0.5, "high": 2.0}}
    request["initial_points"] = []
    with pytest.raises(ValueError, match="initial prior_temperature is outside"):
        _resolve(request)


def test_temperature_log_range_rejects_linear_step(request_data):
    request = request_data
    request["space"] = {"prior_temperature": {"low": 0.5, "high": 2.0, "step": 0.1}}
    request["initial_points"] = []
    with pytest.raises(ValueError, match="prior_temperature bounds fields"):
        _resolve(request)
