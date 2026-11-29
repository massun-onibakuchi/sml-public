"""A real, tiny ONNX actor and a live board server for the UI tests."""

from __future__ import annotations

import threading

import pytest

MAX_GAME_PLIES = 160


@pytest.fixture(scope="session")
def onnx_actor(tmp_path_factory: pytest.TempPathFactory):
    """A seeded, untrained actor exported from its weights: every valid artifact plays."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from splendor_ai.training.checkpoint import export_onnx_model
    from splendor_ai.eat.model import build_eat_model, save_eat_checkpoint
    from splendor_ai.eat.config import EAT_MODEL_CONTRACT, resolve_eat_model_config

    root = tmp_path_factory.mktemp("ui-actor")
    model = build_eat_model(
        resolve_eat_model_config(
            {
                "contract": EAT_MODEL_CONTRACT,
                "width": 16,
                "state_layers": 1,
                "attention_heads": 2,
                "feed_forward_width": 32,
                "dropout": 0.0,
            }
        ),
        14,
    )
    return export_onnx_model(save_eat_checkpoint(root / "actor.pt", model), root / "onnx")


@pytest.fixture
def board_url(onnx_actor, tmp_path):
    from splendor_ai.policies.search import resolve_search
    from ui.board import make_board_server
    from ui.models import Actor, BoardSetup

    search = resolve_search(
        {
            "contract": "sml-puct-v12",
            "simulation_budget": 16,
            "c_puct": 0.75,
            "prior_temperature": 1.0,
            "fpu_reduction": 0.0,
            "root_noise": None,
            "move_selection": {"temperature": 0.0, "opening": None},
            "reuse_tree": True,
            "cleanup": {"minimum_visits": 2, "additional_simulations": 0},
            "model_simulations": 16,
            "proof": None,
        }
    )
    setup = BoardSetup(MAX_GAME_PLIES, search, 1, (Actor("Test actor @1", onnx_actor),))
    server = make_board_server(setup, archive=tmp_path / "games", host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()
    server.server_close()
