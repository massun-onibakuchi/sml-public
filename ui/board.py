"""The LAPIS board: the `splendor_play` host with this setup's actor agents and board."""

from __future__ import annotations

from pathlib import Path

from splendor_play import Archive, BoardServer, make_server
from splendor_ai.bindings.onnx_runtime import runtime_library
from ui.models import Actor, BoardSetup
from ui.search import ActorAgent

STATIC = Path(__file__).with_name("static")
CATALOG = "cppsml/data/sml-standard-catalog-v1/catalog.json"


def make_board_server(
    setup: BoardSetup,
    *,
    archive: str | Path,
    host: str,
    port: int,
    catalog_path: str | Path = CATALOG,
) -> BoardServer:
    """Bind the LAPIS board on an IPv4 loopback address; port 0 picks a free one."""
    runtime = (
        str(runtime_library())
        if any(actor.artifact.uses_onnx_runtime for actor in setup.actors) else ""
    )

    def agent(actor: Actor, seat: int) -> ActorAgent:
        return ActorAgent(setup, actor, seat, catalog_path, runtime)

    return make_server(
        setup, agent, static=STATIC, catalog_path=catalog_path,
        archive=Archive(archive, log_contract=setup.log_contract), host=host, port=port,
    )


__all__ = ["CATALOG", "STATIC", "make_board_server"]
