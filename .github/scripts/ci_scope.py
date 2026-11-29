"""Conservative CI routing; commit messages never affect coverage."""
import json
import os
from pathlib import Path
import subprocess


MAINTENANCE_PREFIXES = (
    ".agents/skills/", ".agents/friction-log/",
)
MAINTENANCE_FILES = {".codex/config.toml", ".omp/config.yml", ".worktreeinclude"}


def scope(paths):
    native = python = lint = False
    for path in paths:
        if path.lower().endswith(".md") or path.startswith(MAINTENANCE_PREFIXES) or path in MAINTENANCE_FILES:
            continue
        if path.startswith("cppsml/"):
            native = python = lint = True
        elif path.endswith(".py") and not path.startswith(".github/") and path != "setup.py":
            python = True
        else:
            # Dependencies, bindings, build/workflow config, data, and unknown files.
            native = python = lint = True
    return {"native": native, "python": python, "lint": lint}


def changed_paths(event, event_name):
    if event_name == "workflow_dispatch":
        return None
    if event_name == "pull_request":
        base = event["pull_request"]["base"]["sha"]
        head = event["pull_request"]["head"]["sha"]
        revisions = [f"{base}...{head}"]
    elif event_name == "push" and set(event["before"]) != {"0"}:
        revisions = [event["before"], event["after"]]
    else:
        return None
    # Include both sides of renames, deletions, and every file (no API pagination cap).
    data = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", *revisions])
    return data.decode("utf-8").rstrip("\0").split("\0") if data else []


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    try:
        paths = changed_paths(event, os.environ["GITHUB_EVENT_NAME"])
        result = scope(paths) if paths is not None else dict.fromkeys(("native", "python", "lint"), True)
    except (KeyError, subprocess.CalledProcessError, UnicodeError):
        # Missing history must never silently remove coverage.
        result = dict.fromkeys(("native", "python", "lint"), True)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for key, value in result.items():
            print(f"{key}={str(value).lower()}", file=output)
    print(result)
