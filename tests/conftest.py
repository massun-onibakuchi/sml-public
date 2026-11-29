from pathlib import Path

import pytest

CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory: pytest.TempPathFactory):
    """A one-step learner checkpoint of a tiny EAT model on one teacher game."""
    from splendor_ai.eat.config import resolve_eat_model_config
    from splendor_ai.preparation.cache import prepare_training_cache
    from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
    from splendor_ai.sources.supervised import generate_supervised_source
    from splendor_ai.training.contracts import resolve_training_run
    from splendor_ai.training.fit import train_fresh
    from tests.helpers import TRAIN_ONLY_SPLIT, teacher

    root = tmp_path_factory.mktemp("onnx-checkpoint")
    source = generate_supervised_source(
        {
            "contract": "sml-supervised-generation-v1",
            "max_game_plies": 240,
            "start_source": {"kind": "initial_setup"},
            "execution_root": 712,
            "matchups": [
                {
                    "teacher_a": teacher(),
                    "teacher_b": teacher(),
                    "group_count": 1,
                }
            ],
        },
        root / "source",
        catalog_path=CATALOG,
    )
    cache = prepare_training_cache(
        [source.root], TRAIN_ONLY_SPLIT, root / "cache", catalog_path=CATALOG
    )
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
    run = {
        "contract": "sml-training-run-v5",
        "sources": [source.artifact_ref],
        "preparation": {
            "feature_contract": "sml-eat-semantic-v5",
            "policy_target_contract": "sml-candidate-policy-target-v1",
            "value_target_contract": "sml-terminal-wdl-v1",
            "split": TRAIN_ONLY_SPLIT,
            "sampling": None,
        },
        "model": {
            "contract": model["contract"],
            "resolved_config": model,
            "config_sha256": sha256_bytes(canonical_json_bytes(model)),
        },
        "initialization": {"kind": "fresh", "parameter_seed": 16},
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
    return train_fresh(
        resolve_training_run(run),
        cache,
        root / "checkpoints",
        root / "logs",
        checkpoint_interval=1,
    )
