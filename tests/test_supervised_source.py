import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from splendor_ai.bindings._cppsml import _generate_supervised_arrow, derive64
from splendor_ai.starts.states import import_start_state_set, open_start_state_set
from splendor_ai.sources import supervised
from splendor_ai.artifacts.identity import manifest_payload_sha256
from splendor_ai.sources.payload import read_decisions
from splendor_ai.sources.supervised import (
    generate_supervised_source,
    open_supervised_source,
)
from tests.helpers import teacher


CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def request() -> dict:
    return {
        "contract": "sml-supervised-generation-v1",
        "max_game_plies": 2,
        "start_source": {"kind": "initial_setup"},
        "execution_root": 991,
        "matchups": [{"teacher_a": teacher(), "teacher_b": teacher(), "group_count": 1}],
    }


def test_generate_and_reload_supervised_source(tmp_path: Path) -> None:
    destination = tmp_path / "source"
    published = generate_supervised_source(request(), destination, catalog_path=CATALOG)

    assert published.artifact_ref["kind"] == "sml-supervised-pv-data-v3"
    assert len(published.artifact_ref["payload_sha256"]) == 64

    reopened = open_supervised_source(destination)
    assert reopened.manifest == published.manifest
    assert reopened.episodes.num_rows == 2
    assert read_decisions(reopened.decision_parts).num_rows == 4
    assert reopened.episodes["orientation"].to_pylist() == [0, 1]
    assert reopened.episodes["terminal_reason"].to_pylist() == [1, 1]
    assert reopened.episodes["winner_seat"].to_pylist() == [None, None]
    assert reopened.episodes["seat_teacher_indices"].to_pylist() == [[0, 0], [0, 0]]
    assert read_decisions(reopened.decision_parts)["decision_ordinal"].to_pylist() == [0, 1, 0, 1]
    assert read_decisions(reopened.decision_parts).schema.field("observation").type.num_fields == 10
    assert pa.types.is_float32(read_decisions(reopened.decision_parts).schema.field("policy_target").type.value_type)
    assert {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()} == {
        "manifest.json",
        "episodes/part-00000.parquet",
        "decisions/part-00000.parquet",
    }


def test_pv_reader_rejects_foreign_game_rules(tmp_path):
    destination = tmp_path / "source"
    generate_supervised_source(request(), destination, catalog_path=CATALOG)
    path = destination / "manifest.json"
    manifest = json.loads(path.read_bytes())
    # A source under any other rule set is not this game, even with a correctly
    # recomputed envelope digest.
    manifest["game_contract"] = "sml-game-2p-no-blind-v1"
    manifest["payload_sha256"] = manifest_payload_sha256(manifest)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        open_supervised_source(destination)


def test_artifact_identity_does_not_depend_on_the_generation_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    windowed = request()
    windowed["matchups"] = [
        {"teacher_a": teacher(), "teacher_b": teacher(), "group_count": 5},
        {"teacher_a": teacher(3), "teacher_b": teacher(), "group_count": 4},
    ]
    digests = {}
    for window in (9, 4, 1):
        monkeypatch.setattr(supervised, "_GENERATION_WINDOW_GROUPS", window)
        published = generate_supervised_source(
            windowed, tmp_path / f"window-{window}", catalog_path=CATALOG
        )
        digests[window] = (
            published.manifest["payload_sha256"],
            published.manifest["tables"]["decisions"]["files"][0]["sha256"],
            published.manifest["decision_count"],
        )

    assert len(set(digests.values())) == 1
    assert digests[1][2] != "0"


def test_generation_rejects_nonclosed_request(tmp_path: Path) -> None:
    invalid = request()
    invalid["unexpected"] = True
    with pytest.raises(ValueError, match="fields"):
        generate_supervised_source(invalid, tmp_path / "source", catalog_path=CATALOG)


def test_teacher_configs_are_deduplicated_in_first_appearance_order(tmp_path: Path) -> None:
    resolved_request = request()
    resolved_request["max_game_plies"] = 1
    resolved_request["matchups"] = [
        {"teacher_a": teacher(2), "teacher_b": teacher(3), "group_count": 1},
        {"teacher_a": teacher(3), "teacher_b": teacher(2), "group_count": 1},
    ]
    published = generate_supervised_source(
        resolved_request, tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)

    configs = source.manifest["source"]["teacher_configs"]
    assert [config["teacher_index"] for config in configs] == [0, 1]
    assert [config["resolved_config"]["max_depth_plies"] for config in configs] == [2, 3]
    assert source.episodes["seat_teacher_indices"].to_pylist() == [
        [0, 1],
        [1, 0],
        [1, 0],
        [0, 1],
    ]


def test_consumer_rejects_unnamed_payload(tmp_path: Path) -> None:
    destination = tmp_path / "source"
    generate_supervised_source(request(), destination, catalog_path=CATALOG)
    (destination / "extra.bin").write_bytes(b"not named")
    with pytest.raises(ValueError, match="unnamed"):
        open_supervised_source(destination)


def test_native_start_state_import_and_supplied_supervised_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    published = generate_supervised_source(
        request(), tmp_path / "original", catalog_path=CATALOG
    )
    original = open_supervised_source(published.root)
    state_schema = pa.schema(
        [
            pa.field("start_coordinate", pa.uint64(), nullable=False),
            pa.field(
                "state",
                read_decisions(original.decision_parts).schema.field("observation").type,
                nullable=False,
            ),
        ]
    )
    authored = pa.Table.from_arrays(
        [
            pa.array([0], type=pa.uint64()),
            read_decisions(original.decision_parts)["observation"].slice(0, 1),
        ],
        schema=state_schema,
    )
    starts = import_start_state_set(
        authored,
        request()["max_game_plies"],
        tmp_path / "starts",
        catalog_path=CATALOG,
    )
    assert starts.state_count == 1
    assert open_start_state_set(starts.root).artifact_ref == starts.artifact_ref

    first_state = authored["state"].chunk(0)
    second_state = read_decisions(original.decision_parts)["observation"].chunk(0).slice(1, 1)
    sliced_authored = pa.Table.from_arrays(
        [
            pa.array([999, 0, 1], type=pa.uint64()),
            pa.chunked_array(
                [
                    pa.concat_arrays(
                        [
                            first_state,
                            first_state,
                            second_state,
                        ]
                    )
                ]
            ),
        ],
        schema=state_schema,
    ).slice(1, 2)
    sliced_starts = import_start_state_set(
        sliced_authored,
        request()["max_game_plies"],
        tmp_path / "sliced-starts",
        catalog_path=CATALOG,
    )
    sliced_table = pq.read_table(sliced_starts.root / "states/part-00000.parquet")
    assert sliced_table["start_coordinate"].to_pylist() == [0, 1]
    assert sliced_table["state"].to_pylist() == [
        first_state[0].as_py(),
        second_state[0].as_py(),
    ]
    assert sliced_table["state"][0].as_py() != sliced_table["state"][1].as_py()

    supplied_request = request()
    supplied_request["start_source"] = {
        "kind": "supplied_states",
        "artifact": sliced_starts.artifact_ref,
    }
    # Repeated starts straddle both selection blocks and shorter generation windows.
    groups = 9
    monkeypatch.setattr(supervised, "_START_READ_GROUPS", 5)
    monkeypatch.setattr(supervised, "_GENERATION_WINDOW_GROUPS", 2)
    supplied_request["matchups"][0]["group_count"] = groups
    published = generate_supervised_source(
        supplied_request,
        tmp_path / "supplied",
        start_states=sliced_starts,
        catalog_path=CATALOG,
    )
    supplied = open_supervised_source(published.root)
    assert supplied.manifest["start_source"] == supplied_request["start_source"]
    coordinates = [derive64(991, "group-start", [group]) % 2 for group in range(groups)]
    assert supplied.episodes["start_coordinate"].to_pylist() == [c for c in coordinates for _ in range(2)]
    assert len(set(supplied.episodes["episode_seed"].to_pylist())) == 2 * groups
    decisions = read_decisions(supplied.decision_parts)
    first_rows = decisions.filter(pa.compute.equal(decisions["decision_ordinal"], 0))
    assert first_rows["observation"].to_pylist() == [
        sliced_table["state"][c].as_py() for c in coordinates for _ in range(2)
    ]

    invalid_rows = authored.to_pylist()
    invalid_rows[0]["state"]["current_player"] = 1
    invalid = pa.Table.from_pylist(invalid_rows, schema=authored.schema)
    with pytest.raises(ValueError, match="current player"):
        import_start_state_set(
            invalid,
            request()["max_game_plies"],
            tmp_path / "invalid-starts",
            catalog_path=CATALOG,
        )

    # Inserting the wire list into a set must not silently normalize invalid input.
    for duplicate_id in (True, False):
        rows = authored.to_pylist()
        ids = rows[0]["state"]["unknown_card_ids"]
        if duplicate_id:
            ids.insert(0, ids[0])
        else:
            ids[0], ids[1] = ids[1], ids[0]
        with pytest.raises(ValueError, match="strictly ascending"):
            import_start_state_set(
                pa.Table.from_pylist(rows, schema=authored.schema), request()["max_game_plies"],
                tmp_path / "invalid-unknown-set", catalog_path=CATALOG,
            )

    # A seat's view is not a start: a concealed reserve without its identity cannot be
    # played by the environment, whichever seat holds it.
    view_rows = authored.to_pylist()
    state = view_rows[0]["state"]
    concealed = state["unknown_card_ids"].pop(0)
    state["players"][1]["reserves"][0] = {"tier": 1, "card_id": None, "concealed": True}
    assert concealed is not None
    view = pa.Table.from_pylist(view_rows, schema=authored.schema)
    with pytest.raises(ValueError, match="view, not a complete world"):
        import_start_state_set(
            view,
            request()["max_game_plies"],
            tmp_path / "view-starts",
            catalog_path=CATALOG,
        )

    duplicate = pa.concat_tables([authored, authored])
    with pytest.raises(ValueError, match="contiguous"):
        import_start_state_set(
            duplicate,
            request()["max_game_plies"],
            tmp_path / "duplicate-starts",
            catalog_path=CATALOG,
        )

    expected_coordinate = derive64(991, "group-start", [0]) % 2
    wrong_coordinate = 1 - expected_coordinate
    wrong_selection = pa.Table.from_arrays(
        [
            pa.array([wrong_coordinate], type=pa.uint64()),
            authored["state"],
        ],
        schema=authored.schema,
    )
    with pytest.raises(ValueError, match="unrequested"):
        _generate_supervised_arrow(
            str(CATALOG),
            request()["max_game_plies"],
            991,
            [
                {
                    "teachers": [{"config": teacher(), "index": 0}] * 2,
                    "group_count": 1,
                }
            ],
            0,
            1,
            wrong_selection.to_reader(),
            2,
        )

    tampered = tmp_path / "tampered-starts"
    shutil.copytree(starts.root, tampered)
    part = tampered / "states/part-00000.parquet"
    payload = bytearray(part.read_bytes())
    payload[len(payload) // 2] ^= 1
    part.write_bytes(payload)
    with pytest.raises(ValueError, match="file payload"):
        open_start_state_set(tampered)
