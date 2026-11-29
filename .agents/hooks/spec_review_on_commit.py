#!/usr/bin/env python3
"""Trigger documentation review after a successful agent-driven git commit.

The OMP adapter also recognizes commits rewritten through ``rtk git`` or
``rtk proxy git``; review is requested after the commit changes HEAD.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PROMPT = """Review the docs/specs/*.md and docs/remote-compute.md changes in {before}..{after}.
Would a future
maintainer make a wrong design decision, or miss a constraint, without this prose?
If two descriptions lead to the same decision, keep the shorter one. If removing
an explanation leaves the decision just as clear, omit it. Replace superseded
wording rather than appending a qualification.
If another document already defines the same constraint, refer to it rather than
restating it here.

Code is the source of truth for implemented behavior; don't duplicate it in prose.
When resolving a discrepancy, respect established conventions in the surrounding code.
Edit only if necessary; leaving it unchanged is a valid outcome."""

REVIEW_PATHS = ("docs/specs/*.md", "docs/remote-compute.md")
GIT_COMMIT = re.compile(
    r"(?:^|[;&|()\n]\s*)(?:rtk\s+(?:proxy\s+)?)?git\s+commit(?:\s|$)",
    re.MULTILINE,
)


def _git(cwd: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _repo_root(cwd: str | Path) -> Path | None:
    root = _git(Path(cwd), "rev-parse", "--show-toplevel")
    return Path(root) if root else None


def _commit_range_has_review_docs(repo: Path, before: str, after: str) -> bool:
    changed = _git(
        repo,
        "diff",
        "--name-only",
        f"{before}..{after}",
        "--",
        *REVIEW_PATHS,
    )
    return bool(changed)


def _state_path(repo: Path, session_id: str, tool_use_id: str) -> Path | None:
    git_dir_raw = _git(repo, "rev-parse", "--git-dir")
    if not git_dir_raw:
        return None

    git_dir = Path(git_dir_raw)
    if not git_dir.is_absolute():
        git_dir = repo / git_dir

    key = hashlib.sha256(f"{session_id}\0{tool_use_id}".encode()).hexdigest()
    return git_dir / "agent-hooks" / "spec-review" / f"{key}.json"


def _review(repo: Path, before: str, session_id: str) -> str | None:
    after = _git(repo, "rev-parse", "HEAD")
    if not after or before == after or not _commit_range_has_review_docs(repo, before, after):
        return None

    if session_id:
        marker = _state_path(repo, session_id, "")
        if marker is None:
            return None
        marker = marker.with_suffix(".notified")
        marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            return None
    return PROMPT.format(before=before, after=after)


def _is_commit_command(payload: dict[str, Any]) -> bool:
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return False
    command = tool_input.get("command")
    return isinstance(command, str) and GIT_COMMIT.search(command) is not None


def _codex_hook() -> None:
    payload = json.load(sys.stdin)
    if payload.get("tool_name") != "Bash" or not _is_commit_command(payload):
        return

    cwd = payload.get("cwd")
    if not isinstance(cwd, str):
        cwd = os.getcwd()
    repo = _repo_root(cwd)
    if repo is None:
        return

    session_id = str(payload.get("session_id", ""))
    tool_use_id = str(payload.get("tool_use_id", ""))
    state_path = _state_path(repo, session_id, tool_use_id)
    if state_path is None:
        return

    event = payload.get("hook_event_name")
    if event == "PreToolUse":
        head = _git(repo, "rev-parse", "HEAD")
        if not head:
            return
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"head": head}), encoding="utf-8")
        return

    if event != "PostToolUse" or not state_path.is_file():
        return

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    finally:
        state_path.unlink(missing_ok=True)

    prompt = _review(repo, state["head"], session_id)
    if not prompt:
        return

    json.dump(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": prompt,
            }
        },
        sys.stdout,
    )


def main() -> None:
    match sys.argv[1:]:
        case ["codex"]:
            _codex_hook()
        case ["review", before, session_id]:
            if prompt := _review(Path.cwd(), before, session_id):
                print(prompt)
        case _:
            raise SystemExit("expected codex or review BEFORE SESSION_ID")


if __name__ == "__main__":
    main()
