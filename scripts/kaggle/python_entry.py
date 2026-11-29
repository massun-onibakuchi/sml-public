"""Kaggle saved-run entry that runs one Python command of the first staged tree.

Stage it with `prepare.py --entry scripts/kaggle/python_entry.py`; each `--entry-arg` is one
argument of the command, after placeholder substitution: `{input:NAME}` is a bundled
or attached input, `{output}` the saved output directory and `{tree}` the first tree.
An input named `restore` is copied into the output first. Use `--input restore=LOCAL_DIR`
or `--kernel-output restore=OWNER/SLUG:sml-run` to resume from a saved output. For example,
PPO from the incumbent:

    uv run python scripts/kaggle/prepare.py --owner O --slug sml-ppo-p0-1 --tree sml=WORKTREE \\
        --input run=examples/u-ppo.json --input checkpoint=CHECKPOINT_DIR --input onnx=ONNX_DIR \\
        [--input restore=EARLIER_OUTPUT] --entry scripts/kaggle/python_entry.py \\
        --entry-arg=-m --entry-arg=splendor_ai --entry-arg=ppo --entry-arg=--request --entry-arg={input:run} \\
        --entry-arg=--run-root --entry-arg={output}/runs \\
        --entry-arg=--locate --entry-arg=CHECKPOINT_SHA256={input:checkpoint} \\
        --entry-arg=--locate --entry-arg=ONNX_SHA256={input:onnx} \\
        --entry-arg=--catalog --entry-arg={tree}/cppsml/data/sml-standard-catalog-v1/catalog.json \\
        --entry-arg=--device-type --entry-arg=cuda --entry-arg=--stop-after --entry-arg=25 \\
        --device tensorrt --output STAGING

Trees hold only the package sources, so a study's scripts (`artifacts/experiments/<study>/
scripts`) ride as an input directory and run through this entry:
`--input scripts=artifacts/experiments/<study>/scripts --entry-arg={input:scripts}/run.py`.
Use this wrapper for study scripts that need sibling files via `__file__`. It also works
as `--native-entry` for study scripts that do not need the built Python package.

Kaggle's 12-hour limit bounds one run; size `--stop-after` blocks for it.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_PLACEHOLDER = re.compile(r"\{(input:[a-z][a-z0-9_-]*|output|tree)\}")
# Files `workload.py` writes into the output before the entry runs.
_WORKLOAD_EVIDENCE = {"runtime-probe.json"}


def substitute(argument: str, inputs: dict[str, str], output: Path, tree: Path) -> str:
    def value(match: re.Match[str]) -> str:
        name = match.group(1)
        if name == "output":
            return str(output)
        if name == "tree":
            return str(tree)
        try:
            return inputs[name.removeprefix("input:")]
        except KeyError as error:
            raise ValueError(f"no staged input {name}") from error

    return _PLACEHOLDER.sub(value, argument)


def main() -> None:
    inputs = json.loads(os.environ["SML_INPUTS"])
    trees = json.loads(os.environ["SML_TREES"])
    output = Path(os.environ["SML_OUTPUT"])
    tree = Path(next(iter(trees.values())))
    if "restore" in inputs:
        # The workload's own evidence (this host's runtime probe) is not run state.
        restore = Path(inputs["restore"])
        shutil.copytree(
            restore, output, dirs_exist_ok=True,
            ignore=lambda directory, names: [
                name for name in names
                if Path(directory) == restore and name in _WORKLOAD_EVIDENCE
            ],
        )
    argv = [sys.executable, *(substitute(arg, inputs, output, tree) for arg in sys.argv[1:])]
    print(json.dumps({"argv": argv}), flush=True)
    subprocess.run(argv, check=True, cwd=tree)


if __name__ == "__main__":
    main()
