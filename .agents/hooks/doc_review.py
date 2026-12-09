#!/usr/bin/env python3
"""snapshot records turn-start Markdown blob IDs; review reports files with added lines at stop,
at most once per session. Skip files matching origin/HEAD."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROMPT = """Docs added or changed this turn:
{changes}

Revert these unless the user asked for that doc change, the experiment-design skill
requires it, or the edit only repairs a statement this turn's code made false, as
AGENTS.md describes. Put summaries, findings, procedures, and proposed doc additions in
your reply instead."""

DOCS = (
    ":(glob)**/*.md",
    ":(exclude,glob)artifacts/**",
    ":(exclude,glob).agents/friction-log/**",
    ":(exclude,glob)docs/findings/*-*.md",
)


def _git(repo: Path, *args: str, stdin: str | None = None) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], input=stdin, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _docs(repo: Path) -> dict[str, str]:
    listed = _git(repo, "ls-files", "--cached", "--others", "--exclude-standard", "--", *DOCS)
    paths = sorted({path for path in (listed or "").splitlines() if (repo / path).is_file()})
    if not paths:
        return {}
    blobs = _git(repo, "hash-object", "-w", "--stdin-paths", stdin="\n".join(paths)) or ""
    return dict(zip(paths, blobs.splitlines(), strict=True))


def _state(repo: Path, session_id: str) -> Path | None:
    git_dir = _git(repo, "rev-parse", "--absolute-git-dir")
    if not git_dir:
        return None
    key = hashlib.sha256(session_id.encode()).hexdigest()
    return Path(git_dir, "agent-hooks", "doc-review", f"{key}.json")


def snapshot(repo: Path, session_id: str) -> None:
    state = _state(repo, session_id)
    head = _git(repo, "rev-parse", "HEAD")
    if state is None or head is None:
        return
    if state.is_file() and json.loads(state.read_text())["reviewed"]:
        return
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"head": head, "docs": _docs(repo), "reviewed": False}))


def review(repo: Path, session_id: str) -> str | None:
    state = _state(repo, session_id)
    if state is None or not state.is_file():
        return None
    before = json.loads(state.read_text())
    if before["reviewed"]:
        return None

    upstream = _git(repo, "rev-parse", "--verify", "--quiet", "origin/HEAD")
    committed = set((_git(repo, "diff", "--name-only", before["head"], "HEAD") or "").splitlines())
    changes = []
    for path, blob in _docs(repo).items():
        old = before["docs"].get(path)
        if blob == old or (upstream and _git(repo, "rev-parse", f"{upstream}:{path}") == blob):
            continue
        if old is None:
            added = len((repo / path).read_text(errors="replace").splitlines())
            entry = f"  new      {path} (+{added})"
        else:
            numstat = _git(repo, "diff", "--numstat", old, blob) or "0\t0"
            added, removed = numstat.split("\t")[:2]
            if added == "0":
                continue
            entry = f"  changed  {path} (+{added} -{removed})"
        changes.append(entry + (" (committed)" if path in committed else ""))
    if not changes:
        return None

    before["reviewed"] = True
    state.write_text(json.dumps(before))
    return PROMPT.format(changes="\n".join(changes))


def _codex() -> None:
    payload = json.load(sys.stdin)
    repo = _git(Path(payload.get("cwd") or "."), "rev-parse", "--show-toplevel")
    if not repo:
        return
    session_id = str(payload.get("session_id", ""))
    match payload.get("hook_event_name"):
        case "UserPromptSubmit":
            snapshot(Path(repo), session_id)
        case "Stop":
            if prompt := review(Path(repo), session_id):
                json.dump({"decision": "block", "reason": prompt}, sys.stdout)


def main() -> None:
    match sys.argv[1:]:
        case ["codex"]:
            _codex()
        case ["snapshot", session_id]:
            snapshot(Path.cwd(), session_id)
        case ["review", session_id]:
            if prompt := review(Path.cwd(), session_id):
                print(prompt)
        case _:
            raise SystemExit("expected codex, snapshot SESSION_ID, or review SESSION_ID")


if __name__ == "__main__":
    main()
