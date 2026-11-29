"""`uv run python -m ui`: serve the board on localhost: humans and AI actors in any seats."""

from __future__ import annotations

import argparse
from typing import Sequence

from splendor_play import serve
from splendor_ai.bindings import STANDARD_CATALOG
from ui.board import make_board_server
from ui.models import DEFAULT_SETUP, open_board_setup


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ui", description=__doc__)
    parser.add_argument(
        "--setup",
        default=str(DEFAULT_SETUP),
        help="shared board setup JSON (default: ui/versus.json)",
    )
    parser.add_argument("--catalog", default=str(STANDARD_CATALOG))
    parser.add_argument(
        "--archive",
        default=".sml/board-games",
        help="directory where every started game's log is kept and restarted from",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        server = make_board_server(
            open_board_setup(args.setup),
            catalog_path=args.catalog,
            archive=args.archive,
            host=args.host,
            port=args.port,
        )
    except (ImportError, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"python -m ui: error: {error}\n")
    serve(server)


if __name__ == "__main__":
    main()
