"""Stage the browser board's actors: `uv run python web/scripts/stage_models.py`.

Reads the shared board setup exactly as the localhost board does
(`ui.models.open_board_setup`). Each offered actor keeps its payload identity. The
browser verifies the exact graph or pair of integer weights before loading it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from splendor_ai.nnue.actor import NnueActorArtifact  # noqa: E402
from ui.models import DEFAULT_SETUP, open_board_setup  # noqa: E402

SETUP_CONTRACT = "sml-web-setup-v4"


def stage(
    setup_path: str | Path = DEFAULT_SETUP,
    *,
    out: Path,
    webgpu_runtime_url: str | None = None,
    bundle_webgpu_runtime: bool = False,
) -> dict:
    if bundle_webgpu_runtime and webgpu_runtime_url is not None:
        raise ValueError("choose external or bundled WebGPU, not both")
    if webgpu_runtime_url is not None:
        url = urlsplit(webgpu_runtime_url)
        if url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None or url.fragment:
            raise ValueError("the external WebGPU runtime must be an absolute HTTPS URL without credentials or a fragment")
    if bundle_webgpu_runtime:
        webgpu_runtime_url = "ort/ort-wasm-simd-threaded.asyncify.wasm"
    setup = open_board_setup(setup_path)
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
        "search": dict(setup.search),
        "models": models,
        "webgpu_runtime_url": webgpu_runtime_url,
    }
    (out / "setup.json").write_text(json.dumps(staged, indent=1), encoding="utf-8")
    return staged


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setup", default=str(DEFAULT_SETUP), help="shared board setup JSON"
    )
    webgpu = parser.add_mutually_exclusive_group()
    webgpu.add_argument(
        "--webgpu-runtime-url",
        help="enable WebGPU with its binary at an external HTTPS URL (requires CORS); "
        "omitted: CPU only",
    )
    webgpu.add_argument(
        "--bundle-webgpu-runtime",
        action="store_true",
        help="enable WebGPU and bundle its binary for local/other hosting; "
        "the binary exceeds Cloudflare's 25 MiB asset cap",
    )
    parser.add_argument("--out", default=str(REPO / "web" / "staged"))
    args = parser.parse_args(argv)
    staged = stage(
        args.setup,
        out=Path(args.out),
        webgpu_runtime_url=args.webgpu_runtime_url,
        bundle_webgpu_runtime=args.bundle_webgpu_runtime,
    )
    labels = ", ".join(model["label"] for model in staged["models"])
    print(f"staged {labels} in {args.out}")


if __name__ == "__main__":
    main()
