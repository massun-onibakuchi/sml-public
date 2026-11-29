import errno
import json
import math
from pathlib import Path

import pytest
import yaml

from splendor_ai import cli
from splendor_ai.eat.config import resolve_eat_model_config
from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
from splendor_ai.sources.supervised import (
    generate_supervised_source,
    open_supervised_source,
)
from splendor_ai.training.contracts import resolve_training_run
from tests.helpers import teacher, three_way_split


CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def _write_yaml(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_authored_mapping_keeps_scientific_notation_numeric(tmp_path: Path) -> None:
    request_path = _write_yaml(
        tmp_path / "request.yaml",
        """contract: sml-supervised-generation-v1
execution_root: 202609131000
matchups:
- teacher_a: {prior_probability_floor: 1e-12, output_temperature: 1, depth3_self_weight: 0.5}
  group_count: 89964
max_game_plies: 180
""",
    )
    request = cli._mapping(request_path, "request")
    matchup = request["matchups"][0]
    assert matchup["teacher_a"] == {
        "prior_probability_floor": 1e-12,
        "output_temperature": 1,
        "depth3_self_weight": 0.5,
    }
    assert isinstance(matchup["teacher_a"]["prior_probability_floor"], float)
    assert isinstance(matchup["teacher_a"]["output_temperature"], int)
    assert matchup["group_count"] == 89964
    assert request["execution_root"] == 202609131000
    assert request["max_game_plies"] == 180


def test_cli_evaluation_reuses_the_training_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = generate_supervised_source(
        {
            "contract": "sml-supervised-generation-v1",
            "max_game_plies": 120,
            "start_source": {"kind": "initial_setup"},
            "execution_root": 712,
            "matchups": [
                {
                    "teacher_a": teacher(),
                    "teacher_b": teacher(),
                    "group_count": 3,
                }
            ],
        },
        tmp_path / "source",
        catalog_path=CATALOG,
    )
    source = open_supervised_source(published.root)
    split = three_way_split(source)
    model = resolve_eat_model_config(
        {
            "contract": "sml-eat-policy-value-v6",
            "width": 16,
            "state_layers": 1,
            "attention_heads": 2,
            "feed_forward_width": 32,
            "dropout": 0.0,
        }
    )
    run = resolve_training_run(
        {
            "contract": "sml-training-run-v5",
            "sources": [source.artifact_ref],
            "preparation": {
                "feature_contract": "sml-eat-semantic-v5",
                "policy_target_contract": "sml-candidate-policy-target-v1",
                "value_target_contract": "sml-terminal-wdl-v1",
                "split": split,
                "sampling": None,
            },
            "model": {
                "contract": model["contract"],
                "resolved_config": model,
                "config_sha256": sha256_bytes(canonical_json_bytes(model)),
            },
            "initialization": {"kind": "fresh", "parameter_seed": 14},
            "objective": {"value_loss_weight": 0.5, "search_value_mix": None},
            "optimization": {
                "batch_size": 2,
                "sample_order_seed": 8,
                "adamw": {
                    "learning_rate": 1e-3,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "weight_decay": 0.0,
                },
                "schedule": None,
                "precision": "float32",
                "gradient_accumulation": 1,
                "gradient_clipping": None,
                "stopping": {"max_epochs": 1, "max_optimizer_steps": 1},
            },
        }
    )
    run_path = _write_yaml(
        tmp_path / "run.yaml", yaml.safe_dump(run, sort_keys=False)
    )
    cache_root = tmp_path / "cache"
    checkpoint_root = tmp_path / "checkpoints"
    log_root = tmp_path / "logs"
    latest_output = tmp_path / "latest"
    selected_output = tmp_path / "selected"

    assert (
        cli.main(
            [
                "train",
                "--run",
                str(run_path),
                "--source",
                str(source.root),
                "--cache-root",
                str(cache_root),
                "--checkpoint-root",
                str(checkpoint_root),
                "--log-root",
                str(log_root),
                "--checkpoint-interval",
                "1",
                "--latest-output",
                str(latest_output),
                "--selected-output",
                str(selected_output),
                "--catalog",
                str(CATALOG),
            ]
        )
        == 0
    )
    train_result = json.loads(capsys.readouterr().out)
    train_cache_key = train_result["cache_key"]

    assert (
        cli.main(
            [
                "evaluate-test",
                "--checkpoint",
                train_result["selected_checkpoint"]["locator"],
                "--source",
                str(source.root),
                "--cache-root",
                str(cache_root),
                "--log-root",
                str(log_root),
                "--catalog",
                str(CATALOG),
            ]
        )
        == 0
    )
    evaluate_result = json.loads(capsys.readouterr().out)
    assert evaluate_result["cache_key"] == train_cache_key
    assert evaluate_result["metrics"]
    assert all(math.isfinite(value) for value in evaluate_result["metrics"].values())


def test_evaluate_arena_refuses_existing_output_before_running(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = _write_yaml(tmp_path / "evaluation.yaml", "player_a: random\n")
    output = tmp_path / "evidence.json"
    output.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        cli.main(
            [
                "evaluate-arena",
                "--request",
                str(request),
                "--output",
                str(output),
                "--catalog",
                "catalog.json",
            ]
        )
    assert stopped.value.code == 1
    assert "already exists" in capsys.readouterr().err


def test_non_mapping_yaml_fails_without_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = _write_yaml(tmp_path / "request.yaml", "- not\n- a mapping\n")

    with pytest.raises(SystemExit) as stopped:
        cli.main(
            [
                "generate-supervised",
                "--request",
                str(request),
                "--output",
                str(tmp_path / "output"),
                "--catalog",
                "catalog.json",
            ]
        )

    assert stopped.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "must contain one YAML mapping" in captured.err


def test_publish_json_never_replaces_a_concurrent_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "evidence.json"
    original_link = cli.os.link

    def competing_link(source, target):
        if str(target).endswith(".link"):
            return original_link(source, target)
        Path(target).write_text("competitor\n", encoding="utf-8")
        raise FileExistsError

    monkeypatch.setattr(cli.os, "link", competing_link)

    with pytest.raises(FileExistsError, match="already exists"):
        cli._publish_json(destination, {"ours": True})

    assert destination.read_text(encoding="utf-8") == "competitor\n"
    assert list(tmp_path.iterdir()) == [destination]


def test_arena_rejects_unsupported_publication_before_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    destination = tmp_path / "evidence.json"

    def unsupported_link(source, target):
        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

    monkeypatch.setattr(cli.os, "link", unsupported_link)

    with pytest.raises(SystemExit) as stopped:
        cli.main(
            [
                "evaluate-arena",
                "--request",
                str(tmp_path / "unused.yaml"),
                "--output",
                str(destination),
                "--catalog",
                "catalog.json",
            ]
        )

    assert stopped.value.code == 1
    assert "does not support atomic no-replace" in capsys.readouterr().err
    assert not destination.exists()


def test_train_rejects_colliding_outputs_before_preparation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "checkpoint"

    with pytest.raises(SystemExit) as stopped:
        cli.main(
            [
                "train",
                "--run",
                str(tmp_path / "unused.yaml"),
                "--source",
                "source",
                "--cache-root",
                "cache",
                "--checkpoint-root",
                "checkpoints",
                "--log-root",
                "logs",
                "--checkpoint-interval",
                "1",
                "--latest-output",
                str(output),
                "--selected-output",
                str(tmp_path / "alternate" / ".." / "checkpoint"),
                "--catalog",
                "catalog.json",
            ]
        )

    assert stopped.value.code == 1
    assert "must be distinct" in capsys.readouterr().err
