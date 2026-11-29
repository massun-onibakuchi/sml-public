import pytest

import splendor_ai.arena.play as arena_module
from splendor_ai.arena.requests import resolve_arena_request, resolve_evaluation_arena_request
from splendor_ai.arena.statistics import promotion_gate
from splendor_ai.bindings import PLAYER_COUNT
from splendor_ai.policies.search import resolve_search
from tests.helpers import teacher
from splendor_game import Catalog


def test_evaluation_arena_resolves_every_closed_policy_family() -> None:
    request = {
        "max_game_plies": 180,
        "start_source": {"kind": "initial_setup"},
        "player_a": {"contract": "sml-uniform-random-policy-v2"},
        "player_b": teacher(),
        "arena_root": 8,
        "pair_count": 3,
    }
    assert resolve_evaluation_arena_request(request) == request

    search = {
        **request,
        "player_b": {
            "contract": "sml-pv-search-policy-v3",
            "model": {"kind": "sml-eat-onnx-v5", "payload_sha256": "a" * 64},
            "search": {
                "contract": "sml-puct-v12",
                "simulation_budget": 1,
                "c_puct": 1.5,
                "prior_temperature": 1.0,
                "fpu_reduction": 0.25,
                "root_noise": None,
                "move_selection": {"temperature": 0.0, "opening": None},
                "reuse_tree": True,
                "cleanup": None,
                "model_simulations": 0,
                "proof": None,
            },
        },
    }
    with pytest.raises(ValueError, match="arena search policy fields"):
        resolve_evaluation_arena_request(
            {**search, "player_b": {**search["player_b"], "selection": "greedy"}}
        )

    for contract, name in (
        ("sml-point-rush-policy-v2", "point rush"),
        ("sml-reserve-anchor-policy-v2", "reserve anchor"),
    ):
        rule = {
            **request,
            "player_a": {"contract": contract, "output_temperature": 0.5},
        }
        assert resolve_evaluation_arena_request(rule) == rule
        with pytest.raises(ValueError, match=f"{name} policy fields"):
            resolve_evaluation_arena_request(
                {**request, "player_a": {"contract": contract}}
            )
        with pytest.raises(ValueError, match="output_temperature must be finite"):
            resolve_evaluation_arena_request(
                {
                    **request,
                    "player_a": {"contract": contract, "output_temperature": 0.0},
                }
            )


@pytest.mark.parametrize("selection", ["greedy", "stage_greedy", "sampled"])
def test_raw_selection_is_closed_and_decoder_options_need_their_selection(
    selection: str,
) -> None:
    from splendor_ai.policies.evaluation import resolve_evaluation_policy

    policy = {
        "contract": "sml-pv-raw-policy-v7",
        "model": {"kind": "sml-eat-onnx-v5", "payload_sha256": "b" * 64},
        "selection": selection,
        "exploration": None,
        "proof": None,
    }
    assert resolve_evaluation_policy(policy) == policy
    explored = {**policy, "exploration": {"floor": 0.1, "reference": {"null_share": None}}}
    proof = {"horizon_turns": 4, "root_node_budget": 20000, "entry_node_budget": 0}
    proven = {**policy, "proof": proof}
    if selection == "sampled":
        assert resolve_evaluation_policy(explored) == explored
        shared = {**policy, "exploration": {"floor": 0.1, "reference": {"null_share": 0.03125}}}
        assert resolve_evaluation_policy(shared) == shared
        with pytest.raises(ValueError, match="null share must lie in"):
            resolve_evaluation_policy(
                {**policy, "exploration": {"floor": 0.1, "reference": {"null_share": 1.0}}}
            )
        with pytest.raises(ValueError, match="proof needs greedy selection"):
            resolve_evaluation_policy(proven)
    else:
        with pytest.raises(ValueError, match="needs sampled selection"):
            resolve_evaluation_policy(explored)
        assert resolve_evaluation_policy(proven) == proven
    with pytest.raises(ValueError, match="unknown raw selection"):
        resolve_evaluation_policy({**policy, "selection": "argmax"})
    with pytest.raises(ValueError, match="entry_node_budget must not exceed"):
        resolve_evaluation_policy({**policy, "proof": {**proof, "entry_node_budget": 20001}})
    with pytest.raises(ValueError, match="raw policy fields"):
        resolve_evaluation_policy(
            {key: value for key, value in policy.items() if key != "proof"}
        )


@pytest.mark.parametrize(
    "profile", ["engine-builder", "reserve-anchor", "point-rush"]
)
def test_denial_profile_is_explicit_and_closed(profile: str) -> None:
    from splendor_ai.policies.evaluation import resolve_evaluation_policy

    policy = {
        "contract": "sml-opponent-denial-policy-v2",
        "opponent_profile": profile,
        "output_temperature": 1.0,
    }
    assert resolve_evaluation_policy(policy) == policy
    for malformed in (
        {key: value for key, value in policy.items() if key != "opponent_profile"},
        {**policy, "opponent_profile": "automatic"},
        {**policy, "opponent_profile": None},
        {**policy, "output_temperature": float("nan")},
        {**policy, "output_temperature": 0.0},
        {**policy, "guess_opponent": True},
    ):
        with pytest.raises(ValueError):
            resolve_evaluation_policy(malformed)


@pytest.mark.parametrize(
    ("cleanup", "message"),
    [
        ({"minimum_visits": 0, "additional_simulations": 0}, "minimum_visits"),
        ({"minimum_visits": 1, "additional_simulations": 0, "extra": 1}, "fields"),
        # 65537 * 65535 is exactly 2**32 - 1; one more forced visit per choice overflows.
        ({"minimum_visits": 65537, "additional_simulations": 1}, "uint32"),
    ],
)
def test_puct_cleanup_allocation_is_closed_and_bounded(cleanup, message) -> None:
    search = {
        "contract": "sml-puct-v12",
        "simulation_budget": 16,
        "c_puct": 1.5,
        "prior_temperature": 1.0,
        "fpu_reduction": 0.25,
        "root_noise": None,
        "move_selection": {"temperature": 0.0, "opening": None},
        "reuse_tree": False,
        "cleanup": {"minimum_visits": 32, "additional_simulations": 0},
        "model_simulations": 0,
        "proof": None,
    }
    with pytest.raises(ValueError, match=message):
        resolve_search({**search, "cleanup": cleanup})


@pytest.mark.parametrize(
    ("proof", "message"),
    [
        ({"horizon_turns": 0, "root_node_budget": 1, "entry_node_budget": 0}, "horizon"),
        ({"horizon_turns": 65, "root_node_budget": 1, "entry_node_budget": 0}, r"\[1, 64\]"),
        ({"horizon_turns": 4, "root_node_budget": 0, "entry_node_budget": 0}, "root_node"),
        ({"horizon_turns": 4, "root_node_budget": 8, "entry_node_budget": 9}, "not exceed"),
        ({"horizon_turns": 4, "root_node_budget": 8}, "fields"),
    ],
)
def test_search_proof_is_closed_and_bounded(proof, message) -> None:
    proving = {
        "contract": "sml-gumbel-alphazero-v8",
        "simulation_budget": 16,
        "max_considered_candidates": 4,
        "improvement_scale": 1.0,
        "reuse_tree": False,
        "model_simulations": 0,
        "proof": {"horizon_turns": 64, "root_node_budget": 8, "entry_node_budget": 8},
    }
    assert resolve_search(proving) == proving
    with pytest.raises(ValueError, match=message):
        resolve_search({**proving, "proof": proof})


def test_promotion_arena_request_stays_search_only() -> None:
    with pytest.raises(ValueError, match="fields"):
        resolve_arena_request(
            {
                "max_game_plies": 180,
                "start_source": {"kind": "initial_setup"},
                "player_a": {"contract": "sml-uniform-random-policy-v2"},
                "player_b": teacher(),
                "arena_root": 0,
                "pair_count": 1,
            }
        )

    with pytest.raises(ValueError, match="uniform random policy fields"):
        resolve_evaluation_arena_request(
            {
                "max_game_plies": 180,
                "start_source": {"kind": "initial_setup"},
                "player_a": {
                    "contract": "sml-uniform-random-policy-v2",
                    "unexpected": True,
                },
                "player_b": teacher(),
                "arena_root": 0,
                "pair_count": 1,
            }
        )


def test_evaluation_arena_rejects_missing_required_model_locator() -> None:
    search = {
        "contract": "sml-puct-v12",
        "simulation_budget": 1,
        "c_puct": 1.5,
        "prior_temperature": 1.0,
        "fpu_reduction": 0.25,
        "root_noise": None,
        "move_selection": {"temperature": 0.0, "opening": None},
        "reuse_tree": True,
        "cleanup": None,
        "model_simulations": 0,
        "proof": None,
    }
    request = {
        "max_game_plies": 180,
        "start_source": {"kind": "initial_setup"},
        "player_a": {
            "contract": "sml-pv-search-policy-v3",
            "model": {"kind": "sml-eat-onnx-v5", "payload_sha256": "a" * 64},
            "search": search,
        },
        "player_b": {"contract": "sml-uniform-random-policy-v2"},
        "arena_root": 1,
        "pair_count": 1,
    }

    with pytest.raises(ValueError, match="do not match"):
        arena_module.run_evaluation_arena(request, model_locations={})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("concurrent_games", 0, "concurrent_games must be a positive uint16"),
        ("concurrent_games", True, "concurrent_games must be an integer"),
        ("parallel_workers", 0, "parallel_workers must be a positive uint16"),
        ("parallel_workers", True, "parallel_workers must be an integer"),
    ],
)
def test_arena_rejects_invalid_execution_settings(
    field: str, value: object, message: str
) -> None:
    kwargs = {"concurrent_games": 32, "parallel_workers": 1, field: value}
    request = {
        "max_game_plies": 180,
        "start_source": {"kind": "initial_setup"},
        "player_a": {"contract": "sml-uniform-random-policy-v2"},
        "player_b": teacher(),
        "arena_root": 0,
        "pair_count": 1,
    }
    with pytest.raises(ValueError, match=message):
        arena_module.run_evaluation_arena(request, **kwargs)


@pytest.mark.parametrize("workers", [0, False])
def test_wall_clock_arena_rejects_falsy_worker_counts(workers: object) -> None:
    request = {
        "max_game_plies": 2,
        "start_source": {"kind": "initial_setup"},
        "player_a": {"contract": "sml-uniform-random-policy-v2"},
        "player_b": {"contract": "sml-uniform-random-policy-v2"},
        "arena_root": 0,
        "pair_count": 1,
        "time_control": {
            "kind": "bank",
            "milliseconds": 1_000,
            "simulated": None,
            "allocation": {"player_a": None, "player_b": None},
        },
    }
    with pytest.raises(ValueError, match="parallel_workers"):
        arena_module.run_timed_arena(request, parallel_workers=workers)


def test_rule_player_games_replay_from_their_recorded_choices() -> None:
    import json

    from splendor_ai.bindings._cppsml import AnalysisEpisode

    catalog = "cppsml/data/sml-standard-catalog-v1/catalog.json"
    request = {
        "max_game_plies": 120,
        "start_source": {"kind": "initial_setup"},
        # Uniform choices reserve with a full hand and claim nobles: CLEANUP keys are exposed.
        "player_a": {"contract": "sml-uniform-random-policy-v2"},
        "player_b": {"contract": "sml-point-rush-policy-v2", "output_temperature": 1.0},
        "arena_root": 27,
        "pair_count": 3,
    }
    value = arena_module.run_evaluation_arena(request, catalog_path=catalog)

    cleanup_keys = 0
    for pair in value["pairs"]:
        for game in pair["games"]:
            assert game["choice_log_probabilities"] == [None] * len(game["choices"])
            # Rule players are asked every exposed decision: each recorded choice is one.
            assert len(game["choices"]) == sum(
                work["main_decisions"] + work["cleanup_decisions"]
                for work in game["work"].values()
            )
            episode = AnalysisEpisode(
                Catalog(catalog),
                PLAYER_COUNT,
                request["max_game_plies"],
                int(pair["start_coordinate"]),
                int(game["episode_seed"]),
            )
            for key in game["choices"]:
                assert not episode.is_terminal()
                cleanup_keys += key.startswith("cleanup|")
                episode.select(key)
            assert episode.is_terminal()
            terminal = json.loads(episode.terminal())
            assert terminal["reason"] == game["terminal_reason"]
            assert game["final_prestige"] == list(terminal["final_prestige"])
            players = json.loads(episode.observe(0))["players"]
            assert game["purchased_cards"] == [player["purchased_cards"] for player in players]
            winner = terminal["winners"][0] if len(terminal["winners"]) == 1 else None
            assert game["result"] == (
                "draw"
                if winner is None
                else "win" if winner == game["player_a_seat"] else "loss"
            )
    assert cleanup_keys > 0



def test_promotion_gate_uses_strict_t_lower_bound() -> None:
    promoted, promote_decision = promotion_gate(
        [1.0] * 800,
        alpha=0.05,
    )
    assert promote_decision == "promote"
    assert promoted["sample_mean"] == 1
    assert promoted["sample_sd"] == 0
    assert promoted["lower_bound"] == 1
    assert promoted["standard_error"] == 0

    rejected, reject_decision = promotion_gate(
        [0.5] * 800,
        alpha=0.05,
    )
    assert reject_decision == "reject"
    assert rejected["lower_bound"] == 0.5


def test_promotion_gate_rejects_undersized_sample() -> None:
    with pytest.raises(ValueError, match="at least 800"):
        promotion_gate(
            [0.5] * 799,
            alpha=0.05,
        )
