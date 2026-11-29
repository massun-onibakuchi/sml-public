import json
from pathlib import Path

import pytest

from splendor_ai.loop.records import (
    generation_directory,
    open_generation_record,
    publish_generation_record,
    transferred_actor_generations,
)
from splendor_ai.artifacts.identity import canonical_json_bytes


def _ref(kind: str, digest: str = "a") -> dict[str, str]:
    return {"kind": kind, "payload_sha256": digest * 64}


def _manifest() -> dict:
    checkpoint = _ref("sml-pv-learner-checkpoint-v5", "c")
    return {
        "artifact_contract": "sml-loop-generation-v5",
        "loop": {
            "identity": "b" * 64,
            "generation_index": 0,
            "generation_root": "7",
        },
        "incumbent": {"actor": _ref("sml-eat-onnx-v5"), "checkpoint": checkpoint},
        "self_play": {
            "start_source": {"kind": "initial_setup"},
            "artifact": _ref("sml-self-play-pv-data-v9", "d"),
            "termination_counts": {
                "target_score_equal_turns": "2",
                "max_game_plies": "0",
            },
            "replay_window": [_ref("sml-self-play-pv-data-v9", "d")],
            "supervised_anchor": None,
            "prepared_cache_key": "e" * 64,
        },
        "challenger": {
            "parent_checkpoint": checkpoint,
            "training_identity": "f" * 64,
            "checkpoint": _ref("sml-pv-learner-checkpoint-v5", "9"),
            "actor": _ref("sml-eat-onnx-v5", "8"),
        },
        "arena": {
            "start_source": {"kind": "initial_setup"},
            "search": {"contract": "sml-puct-v12"},
            "pair_count": "1",
            "schedule_sha256": "7" * 64,
            "pairs": [
                {
                    "pair_index": "0",
                    "start_coordinate": "11",
                    "games": [
                        {
                            "orientation": seat,
                            "episode_seed": str(seat + 1),
                            "challenger_seat": seat,
                            "terminal_reason": "target_score_equal_turns",
                            "result": result,
                        }
                        for seat, result in enumerate(("win", "draw"))
                    ],
                    "pair_score": 0.75,
                }
            ],
            "by_challenger_seat": [
                {"seat": 0, "games": "1", "wins": "1", "draws": "0", "losses": "0"},
                {"seat": 1, "games": "1", "wins": "0", "draws": "1", "losses": "0"},
            ],
            "aggregate": {"games": "2", "wins": "1", "draws": "1", "losses": "0"},
            "termination_counts": {
                "target_score_equal_turns": "2",
                "max_game_plies": "0",
            },
        },
        "gate": {
            "config": {"contract": "sml-promotion-gate-v2", "alpha": 0.05},
            "sample_mean": 0.75,
            "sample_sd": 0.25,
            "standard_error": 0.01,
            "t_critical": 1.65,
            "lower_bound": 0.73,
        },
        "decision": "promote",
        "resulting_incumbent": {
            "actor": _ref("sml-eat-onnx-v5", "8"),
            "checkpoint": _ref("sml-pv-learner-checkpoint-v5", "9"),
        },
        "next_challenger_parent": _ref("sml-pv-learner-checkpoint-v5", "9"),
    }


def _write(root: Path, manifest: dict, *, standard: bool = True) -> Path:
    root.mkdir(parents=True)
    payload = {**manifest, "payload_sha256": "0" * 64}
    body = (
        canonical_json_bytes(payload) if standard else json.dumps(payload).encode()
    )
    (root / "manifest.json").write_bytes(body)
    return root


def test_publishing_over_an_existing_record_never_replaces_it(tmp_path: Path) -> None:
    published = publish_generation_record(_manifest(), tmp_path / "record")

    with pytest.raises(FileExistsError):
        publish_generation_record(_manifest(), tmp_path / "record")
    assert open_generation_record(tmp_path / "record").manifest == published.manifest


def test_rejected_publication_leaves_no_record_and_permits_a_retry(
    tmp_path: Path,
) -> None:
    unrecordable = _manifest()
    unrecordable["arena"]["game_contract"] = "sml-game-2p-blind-v1"
    target = tmp_path / "uncreated" / "record"

    with pytest.raises(ValueError, match="arena fields"):
        publish_generation_record(unrecordable, target)
    assert not target.parent.exists()

    retried = publish_generation_record(_manifest(), target)
    assert retried.manifest["decision"] == "promote"


def test_reader_rejects_a_payload_altered_after_publication(tmp_path: Path) -> None:
    record = publish_generation_record(_manifest(), tmp_path / "record")
    altered = dict(record.manifest)
    altered["decision"] = "reject"
    (record.root / "manifest.json").write_bytes(canonical_json_bytes(altered))

    with pytest.raises(ValueError, match="payload identity"):
        open_generation_record(record.root)


def test_reader_rejects_an_unsupported_artifact_contract(tmp_path: Path) -> None:
    foreign = _manifest()
    foreign["artifact_contract"] = "sml-loop-generation-v2"

    with pytest.raises(ValueError, match="unsupported loop generation record"):
        open_generation_record(_write(tmp_path / "record", foreign))


def test_reader_rejects_unknown_and_missing_record_fields(tmp_path: Path) -> None:
    extended = {**_manifest(), "unexpected": True}
    with pytest.raises(ValueError, match="fields do not match"):
        open_generation_record(_write(tmp_path / "extended", extended))

    truncated = _manifest()
    del truncated["gate"]["config"]["alpha"]
    with pytest.raises(ValueError, match="gate config fields"):
        open_generation_record(_write(tmp_path / "truncated", truncated))


def test_reader_rejects_arena_summaries_a_consumer_dereferences(
    tmp_path: Path,
) -> None:
    renamed = _manifest()
    renamed["arena"]["aggregate"]["games"] = renamed["arena"]["aggregate"].pop("losses")
    with pytest.raises(ValueError, match="arena aggregate fields"):
        open_generation_record(_write(tmp_path / "aggregate", renamed))

    single_seat = _manifest()
    del single_seat["arena"]["by_challenger_seat"][1]
    with pytest.raises(ValueError, match="seat summaries are invalid"):
        open_generation_record(_write(tmp_path / "seats", single_seat))

    untagged = _manifest()
    del untagged["arena"]["by_challenger_seat"][0]["seat"]
    with pytest.raises(ValueError, match="arena seat summary fields"):
        open_generation_record(_write(tmp_path / "untagged", untagged))

    reason = _manifest()
    reason["arena"]["termination_counts"]["unknown_reason"] = "0"
    with pytest.raises(ValueError, match="arena termination counts fields"):
        open_generation_record(_write(tmp_path / "reason", reason))


def test_reader_rejects_a_reference_of_the_wrong_kind(tmp_path: Path) -> None:
    mismatched = _manifest()
    mismatched["challenger"]["actor"] = _ref("sml-pv-learner-checkpoint-v5", "8")

    with pytest.raises(ValueError, match="challenger actor kind"):
        open_generation_record(_write(tmp_path / "record", mismatched))


def test_reader_rejects_a_locator_digest_that_is_not_a_sha256(tmp_path: Path) -> None:
    malformed = _manifest()
    malformed["next_challenger_parent"] = {
        "kind": "sml-pv-learner-checkpoint-v5",
        "payload_sha256": "not-a-digest",
    }

    with pytest.raises(ValueError, match="must be a sha256"):
        open_generation_record(_write(tmp_path / "record", malformed))


def test_reader_rejects_a_record_that_is_not_canonical_json(tmp_path: Path) -> None:
    nonfinite = _manifest()
    nonfinite["gate"]["sample_mean"] = float("nan")

    with pytest.raises(ValueError, match="not canonical JSON"):
        open_generation_record(
            _write(tmp_path / "record", nonfinite, standard=False)
        )


def test_reader_rejects_an_overflowing_json_number(tmp_path: Path) -> None:
    overflowing = tmp_path / "record"
    overflowing.mkdir()
    body = json.dumps({**_manifest(), "payload_sha256": "0" * 64})
    (overflowing / "manifest.json").write_bytes(
        body.replace('"sample_mean": 0.75', '"sample_mean": 1e400').encode()
    )

    with pytest.raises(ValueError, match="not representable in JCS"):
        open_generation_record(overflowing)


def test_reader_rejects_unnamed_entries_in_the_record_envelope(
    tmp_path: Path,
) -> None:
    stray_file = publish_generation_record(_manifest(), tmp_path / "file")
    (stray_file.root / "notes.txt").write_text("stray", encoding="utf-8")
    with pytest.raises(ValueError, match="unnamed or missing files"):
        open_generation_record(stray_file.root)

    stray_directory = publish_generation_record(_manifest(), tmp_path / "directory")
    (stray_directory.root / "checkpoints").mkdir()
    with pytest.raises(ValueError, match="unnamed or missing files"):
        open_generation_record(stray_directory.root)


def test_reader_rejects_a_symlinked_record(tmp_path: Path) -> None:
    record = publish_generation_record(_manifest(), tmp_path / "record")
    link = tmp_path / "link"
    link.symlink_to(record.root, target_is_directory=True)

    with pytest.raises(ValueError, match="must not be symlinks"):
        open_generation_record(link)


def test_layout_discovers_generations_past_five_digits(tmp_path: Path) -> None:
    files = ("manifest.json", "model.onnx")

    def transfer(directory: Path) -> None:
        (directory / "record").mkdir(parents=True)
        (directory / "record/manifest.json").write_text("{}", encoding="utf-8")
        (directory / "training/actor").mkdir(parents=True)
        for name in files:
            (directory / "training/actor" / name).write_text("", encoding="utf-8")

    for generation in (99_999, 100_000, 4_294_967_294):
        transfer(generation_directory(tmp_path, generation))
    # A noncanonical alias of generation 1 is not a generation directory.
    transfer(tmp_path / "generation-000001")

    assert transferred_actor_generations(tmp_path, files) == [99_999, 100_000, 4_294_967_294]
