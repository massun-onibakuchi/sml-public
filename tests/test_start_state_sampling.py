import json
from pathlib import Path

import pyarrow.parquet as pq

from splendor_ai.starts.sampling import sample_start_states
from splendor_ai.starts.states import open_start_state_set

CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def request(start_source: dict) -> dict:
    return {
        "contract": "sml-start-state-sampling-v1",
        "max_game_plies": 160,
        "start_source": start_source,
        "sampling_root": 2**63 + 17,  # above the 2^53 JSON-number domain
        "trajectory_count": 48,
        "behaviors": [
            {
                "policy": {
                    "contract": "sml-point-rush-policy-v2",
                    "output_temperature": 1.0,
                },
                "weight": 1,
            },
            {"policy": {"contract": "sml-uniform-random-policy-v2"}, "weight": 1},
        ],
        "max_uniform_mix": 0.2,
        "min_rollout_plies": 3,
        "max_start_ply": 90,
        "strata": [
            {"leader_prestige": [0, 9], "candidate_count": [1, 65535], "weight": 1},
            {"leader_prestige": [10, 22], "candidate_count": [1, 65535], "weight": 1},
        ],
    }


def test_archive_rollouts_continue_their_supplied_parent_states(tmp_path: Path) -> None:
    parent = sample_start_states(
        request({"kind": "initial_setup"}),
        tmp_path / "parent",
        catalog_path=CATALOG,
        parallel_workers=2,
    )
    child = sample_start_states(
        request({"kind": "supplied_states", "artifact": parent.states.artifact_ref}),
        tmp_path / "child",
        start_states=parent.states.root,
        catalog_path=CATALOG,
        parallel_workers=3,
    )

    assert (
        open_start_state_set(child.states.root).artifact_ref
        == child.states.artifact_ref
    )
    parent_states = pq.read_table(parent.states.root / "states/part-00000.parquet")[
        "state"
    ].to_pylist()
    child_states = pq.read_table(child.states.root / "states/part-00000.parquet")
    provenance = pq.read_table(child.provenance)
    binding = json.loads(provenance.schema.metadata[b"sml-start-state-sampling"])
    assert binding["start_state_set"] == child.states.artifact_ref
    assert binding["request"]["start_source"]["artifact"] == parent.states.artifact_ref
    assert (
        provenance["start_coordinate"].to_pylist()
        == child_states["start_coordinate"].to_pylist()
    )
    assert sum(child.stratum_attempts) == 48
    assert list(child.stratum_emitted) == [
        provenance["stratum"].to_pylist().count(index) for index in range(2)
    ]
    for row, state in zip(
        provenance.to_pylist(), child_states["state"].to_pylist()
    ):
        source = parent_states[row["source_start_coordinate"]]
        assert row["rollout_plies"] >= 3
        assert state["game_ply"] == source["game_ply"] + row["rollout_plies"] <= 90
        leader = max(player["prestige"] for player in state["players"])
        low, high = binding["request"]["strata"][row["stratum"]]["leader_prestige"]
        assert low <= leader <= high
