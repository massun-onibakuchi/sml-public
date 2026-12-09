"""Stage the browser board's actors: `uv run python web/scripts/stage_models.py`.

Reads the board setup as the localhost board does; each actor keeps its payload identity.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from splendor_ai.nnue.actor import NnueActorArtifact  # noqa: E402
from ui.models import DEFAULT_SETUP, open_board_setup  # noqa: E402

SETUP_CONTRACT = json.loads((REPO / "web/setup-contract.json").read_text(encoding="utf-8"))["setup_contract"]


def stage(
    setup_path: str | Path = DEFAULT_SETUP,
    *,
    out: Path,
) -> dict:
    setup = open_board_setup(setup_path, "browser")
    if out.exists():
        shutil.rmtree(out)
    models = []
    for model in setup.actors:
        artifact = model.artifact
        manifest = artifact.manifest
        folder = Path("models") / model.identity
        (out / folder).mkdir(parents=True, exist_ok=True)
        files = (
            {name: manifest[name]["weights"] for name in ("value", "policy")}
            if isinstance(artifact, NnueActorArtifact) else {"graph": manifest["graph"]}
        )
        staged_model = model.summary()
        if artifact.uses_onnx_runtime:
            staged_model["policy_law"] = artifact.policy_law
        for name, descriptor in files.items():
            relative = folder / descriptor["path"]
            shutil.copyfile(artifact.root / descriptor["path"], out / relative)
            staged_model[name] = {
                "path": relative.as_posix(), "sha256": descriptor["sha256"],
                "byte_count": int(descriptor["byte_count"]),
            }
        models.append(staged_model)
    staged = {
        "setup_contract": SETUP_CONTRACT,
        "max_game_plies": setup.max_game_plies,
        "operators": {family: dict(operator) for family, operator in setup.operators.items()},
        "defaults": {"wasm": setup.defaults["browser-cpu"], "webgpu": setup.defaults["browser-gpu"]},
        "models": models,
    }
    (out / "setup.json").write_text(json.dumps(staged, indent=1), encoding="utf-8")
    return staged


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setup", default=str(DEFAULT_SETUP), help="shared board setup JSON"
    )
    parser.add_argument("--out", default=str(REPO / "web" / "staged"))
    args = parser.parse_args(argv)
    staged = stage(
        args.setup,
        out=Path(args.out),
    )
    labels = ", ".join(model["label"] for model in staged["models"])
    print(f"staged {labels} in {args.out}")


if __name__ == "__main__":
    main()
