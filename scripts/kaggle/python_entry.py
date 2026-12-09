"""Run one Python command in the first staged tree. Each --entry-arg supplies one argument;
{input:NAME}, {output}, and {tree} resolve on the host. Use restore=LOCAL_DIR or
restore=OWNER/SLUG:sml-run to resume from saved output."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_PLACEHOLDER = re.compile(r"\{(input:[a-z][a-z0-9_-]*|output|tree)\}")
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
        # Keep this host's runtime probe when restoring run state.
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
