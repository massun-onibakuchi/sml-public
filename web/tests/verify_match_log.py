"""Restart browser logs natively, as the localhost board restarts its own.

`uv run python web/tests/verify_match_log.py [--setup SETUP] LOG...`
replays each `sml-match-log-v1` log with `splendor_play.Match.restore`, verifying native
game facts and the result while regenerating presentation. Prints one JSON line per
log; exits non-zero on the first that does not restart.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from splendor_game import Catalog  # noqa: E402
from splendor_play import Match  # noqa: E402
from splendor_ai.bindings import STANDARD_CATALOG  # noqa: E402
from splendor_ai.bindings.onnx_runtime import runtime_library  # noqa: E402
from ui.models import DEFAULT_SETUP, open_board_setup  # noqa: E402
from ui.search import ActorAgent  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", default=str(DEFAULT_SETUP))
    parser.add_argument("logs", nargs="+")
    args = parser.parse_args()
    setup = open_board_setup(args.setup)
    catalog = Catalog(STANDARD_CATALOG)
    runtime = str(runtime_library())
    for path in args.logs:
        match = Match.restore(
            setup, Path(path).read_text(encoding="utf-8"), catalog=catalog,
            agents=lambda actor, seat: ActorAgent(setup, actor, seat, STANDARD_CATALOG, runtime), archive=None,
        )
        try:
            state = json.loads(match.state(match.default_perspective, None))
            print(json.dumps({
                "log": path, "status": state["status"], "steps": len(state["log"]),
                "result": state["result"],
            }))
        finally:
            match.close()


if __name__ == "__main__":
    main()
