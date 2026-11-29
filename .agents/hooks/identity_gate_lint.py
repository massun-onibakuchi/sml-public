#!/usr/bin/env python3
"""Warn when changed Python code gates execution on administrative metadata."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GUARD_CALL = re.compile(r"^_?(?:require|ensure|assert)\w*$")
EXIT_CALL = re.compile(r"^(?:exit|_exit|sys_exit)$")
TEST_MODULE = re.compile(r"(?:^|/)(?:tests?/|test_[^/]*\.py$|conftest\.py$)")

REVISION = re.compile(
    r"^(?:\w*_)?(?:git_revision|revision|commit_sha|head_sha|short_revision|"
    r"rev_parse)(?:_\w*)?$"
)
LOCKFILE = re.compile(r"uv[_.]lock|^(?:\w*_)?lock(?:file)?_(?:sha\w*|digest|hash)$")
MARKER = re.compile(
    r"^(?:\w*_)?(?:verdict|status|outcome|session_id|attempt|attempt_index|"
    r"reviewed_\w+|qualified|approval)(?:_\w*)?$|^(?:lease|deadline)\w*$"
)
LIVENESS = re.compile(r"lease|heartbeat|expire|deadline")
OUTCOME_LEAF = re.compile(r"^(?:\w*_)?(?:verdict|status|outcome)(?:_\w*)?$")
SCIENTIFIC_LABEL = re.compile(r"^[a-z][a-z0-9_]*$")
RECORD_DIGEST = re.compile(
    r"^(?:\w*_)?(?:design|qualification|receipt|manifest|schedule|transfer|request|"
    r"session|campaign|unit|selection|seal|lock|preflight|plan|spec|inventory|"
    r"wall_time|eta)_(?:sha256|sha1|digest|hash|checksum)$"
)
BUDGET_SUBJECT = re.compile(
    r"^(?:\w*_)?(?:eta|wall_clock|cost_usd)(?:_\w*)?$|^(?:lease|deadline)\w*$|"
    r"^\w+_(?:hours|minutes|seconds)$"
)
BUDGET_LIMIT = re.compile(r"^(?:\w*_)?(?:limit|max|cap|budget|allowance)(?:_\w*)?$")
ANY_DIGEST = re.compile(r"^\w+_(?:sha256|sha1|digest|hash|checksum)$")

IDENTITY_OPS = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)
THRESHOLD_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)
STATE_DIR = Path(tempfile.gettempdir()) / "sml-identity-gate-lint"
STATE_TTL_SECONDS = 7 * 24 * 3600
STATE_MAX_KEYS = 1024


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    span: tuple[int, int]
    label: str
    source: str


@dataclass(frozen=True)
class Guard:
    test: ast.expr
    span: tuple[int, int]


def _terminates(body: Sequence[ast.stmt]) -> bool:
    for node in body:
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            if EXIT_CALL.match(name):
                return True
        if isinstance(node, (ast.With, ast.AsyncWith)) and _terminates(node.body):
            return True
        if isinstance(node, ast.Try) and _terminates(node.body):
            return True
    return False


def _span(node: ast.stmt | ast.expr) -> tuple[int, int]:
    return node.lineno, node.end_lineno or node.lineno


def _guards(tree: ast.AST, allow_assert: bool) -> Iterator[Guard]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            if allow_assert:
                yield Guard(node.test, _span(node))
        elif isinstance(node, ast.If) and (
            _terminates(node.body) or _terminates(node.orelse)
        ):
            yield Guard(node.test, (node.lineno, _span(node)[1]))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Name, ast.Attribute))
            and GUARD_CALL.match(
                node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            )
            and node.args
        ):
            yield Guard(node.args[0], _span(node))


def _field_leaf(node: ast.expr) -> str | None:
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return node.slice.value if isinstance(node.slice.value, str) else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"get", "pop"}
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value
    return None


def _leaf(node: ast.expr) -> str | None:
    field = _field_leaf(node)
    if field is not None:
        return field
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
    return None


def _scientific_label(node: ast.expr) -> bool:
    values = (
        tuple(node.elts)
        if isinstance(node, (ast.Set, ast.List, ast.Tuple))
        else (node,)
    )
    return bool(values) and all(
        isinstance(value, ast.Constant)
        and isinstance(value.value, str)
        and SCIENTIFIC_LABEL.match(value.value)
        for value in values
    )


def _is_limit(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return (
            isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and abs(node.value) >= 1
        )
    leaf = _leaf(node)
    if leaf is None:
        return False
    return leaf.isupper() or bool(BUDGET_LIMIT.match(leaf.lower()))


def _is_pin(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and bool(
            re.fullmatch(r"[0-9a-f]{40,64}", node.value)
        )
    leaf = _leaf(node)
    return bool(leaf and leaf.isupper() and ANY_DIGEST.match(leaf.lower()))


def _identity_label(node: ast.expr, other: ast.expr, text: str) -> str | None:
    if isinstance(
        node, (ast.Constant, ast.JoinedStr, ast.Set, ast.List, ast.Tuple, ast.Dict)
    ):
        return None
    leaf = _leaf(node)
    lowered = leaf.lower() if leaf else ""
    if lowered and REVISION.match(lowered):
        return "revision identity"
    if LOCKFILE.search(lowered) or LOCKFILE.search(text.lower()):
        return "lockfile identity"
    if lowered and RECORD_DIGEST.match(lowered):
        return "record digest"
    field = _field_leaf(node)
    if field is not None and MARKER.match(field.lower()):
        return "administrative marker"
    if lowered and ANY_DIGEST.match(lowered) and _is_pin(other):
        return "pinned digest"
    return None


def _truth_tests(test: ast.expr) -> Iterator[ast.expr]:
    if isinstance(test, ast.BoolOp):
        for value in test.values:
            yield from _truth_tests(value)
        return
    yield test
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        yield test.operand


def _truthiness_label(node: ast.expr) -> str | None:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        node = node.operand
    field = _field_leaf(node)
    if field is None:
        return None
    lowered = field.lower()
    if MARKER.match(lowered) and not OUTCOME_LEAF.match(lowered):
        return "administrative marker"
    return None


def _label(compare: ast.Compare, source: str) -> str | None:
    operands = (compare.left, *compare.comparators)
    for index, op in enumerate(compare.ops):
        for node, other in (
            (operands[index], operands[index + 1]),
            (operands[index + 1], operands[index]),
        ):
            text = ast.get_source_segment(source, node) or ""
            if isinstance(op, IDENTITY_OPS):
                label = _identity_label(node, other, text)
                leaf = (_leaf(node) or "").lower()
                exempt = bool(OUTCOME_LEAF.match(leaf)) and _scientific_label(other)
                if label is not None and not exempt:
                    return label
            if isinstance(op, (*THRESHOLD_OPS, *IDENTITY_OPS)) and _is_limit(other):
                leaf = (_leaf(node) or "").lower()
                if BUDGET_SUBJECT.match(leaf) or LIVENESS.search(text.lower()):
                    return "time or cost budget"
                field = _field_leaf(node)
                if field is not None and MARKER.match(field.lower()):
                    return "administrative marker"
    return None


def scan_source(path: str, source: str) -> list[Finding]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    findings: list[Finding] = []
    seen: set[tuple[int, str]] = set()
    for guard in _guards(tree, allow_assert=not TEST_MODULE.search(path)):
        truth = set(map(id, _truth_tests(guard.test)))
        for node in ast.walk(guard.test):
            if isinstance(node, ast.Compare):
                label = _label(node, source)
            elif id(node) in truth:
                label = _truthiness_label(node)
            else:
                label = None
            if label is None or (node.lineno, label) in seen:
                continue
            seen.add((node.lineno, label))
            findings.append(
                Finding(
                    path=path,
                    line=node.lineno,
                    span=guard.span,
                    label=label,
                    source=" ".join(
                        (ast.get_source_segment(source, node) or "").split()
                    )[:120],
                )
            )
    return sorted(findings, key=lambda f: (f.path, f.line))


def scan_paths(root: Path, paths: Iterable[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        try:
            rel = path.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        findings.extend(scan_source(rel, source))
    return findings


def _git(root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ("git", *args),
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def in_scope(rel: str) -> bool:
    return rel.endswith(".py")


def _added_lines(root: Path, base: str, rel: str, origin: str) -> set[int]:
    diff = _git(root, "diff", "--unified=0", "-M", base, "--", origin, rel)
    if not diff:
        return set()
    added: set[int] = set()
    for line in diff.splitlines():
        if not line.startswith("@@"):
            continue
        match = re.search(r"\+(\d+)(?:,(\d+))?", line)
        if match is None:
            continue
        start = int(match.group(1))
        count = 1 if match.group(2) is None else int(match.group(2))
        added.update(range(start, start + count))
    return added


def _base_ref(root: Path) -> str | None:
    for candidate in ("origin/main", "main"):
        if _git(root, "rev-parse", "--verify", "--quiet", candidate):
            merge_base = _git(root, "merge-base", "HEAD", candidate)
            if merge_base:
                return merge_base
    return None


def _changed(root: Path, base: str) -> dict[str, str]:
    status = _git(root, "diff", "--name-status", "-M", "--diff-filter=d", base) or ""
    changed: dict[str, str] = {}
    for line in status.splitlines():
        fields = line.split("\t")
        if len(fields) == 2:
            changed[fields[1]] = fields[1]
        elif len(fields) == 3:
            changed[fields[2]] = fields[1]
    return changed


def scan_diff(root: Path) -> list[Finding]:
    base = _base_ref(root)
    if base is None:
        return []
    changed = _changed(root, base)
    untracked = (
        _git(root, "ls-files", "--others", "--exclude-standard") or ""
    ).splitlines()
    for rel in untracked:
        changed.setdefault(rel, "")
    findings: list[Finding] = []
    for rel, origin in changed.items():
        if not in_scope(rel) or not (root / rel).exists():
            continue
        added = None if origin == "" else _added_lines(root, base, rel, origin)
        if added is not None and not added:
            continue
        findings.extend(
            finding
            for finding in scan_paths(root, [root / rel])
            if added is None or added & set(range(finding.span[0], finding.span[1] + 1))
        )
    return findings


def render(findings: Sequence[Finding]) -> str:
    header = (
        "Mechanical warning: code you changed gates execution on administrative"
        " metadata."
    )
    guidance = (
        "Administrative metadata is evidence, not execution eligibility. Record these"
        " values in receipts and let an agent judge them, or move the check into a"
        " disposable script. Keep the gate only when exact identity is required for"
        " substantive correctness (resume identity, cache identity, holdout"
        " membership, payload integrity); say which one applies if you keep it."
    )
    body = [f"- {f.path}:{f.line} ({f.label}) {f.source}" for f in findings]
    return "\n".join([header, "", *body, "", guidance])


def _state_path(root: Path, session_id: str) -> Path:
    key = hashlib.sha256(f"{root}\n{session_id}".encode()).hexdigest()[:32]
    return STATE_DIR / key


def _finding_key(finding: Finding) -> str:
    # Line numbers shift as code around a gate changes; the gate itself does not.
    identity = f"{finding.path}\0{finding.label}\0{finding.source}"
    return hashlib.sha256(identity.encode()).hexdigest()


def _unreported(
    root: Path, session_id: str | None, findings: Sequence[Finding]
) -> list[Finding]:
    """Drop findings this session was already told about, and remember the rest."""
    if not session_id or not findings:
        return list(findings)
    marker = _state_path(root, session_id)
    try:
        reported = marker.read_text(encoding="utf-8").split()
    except OSError:
        reported = []
    seen = set(reported)
    fresh = [f for f in findings if _finding_key(f) not in seen]
    if not fresh:
        return []
    keys = [*reported, *dict.fromkeys(map(_finding_key, fresh))][-STATE_MAX_KEYS:]
    try:
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        now = time.time()
        for stale in marker.parent.iterdir():
            if now - stale.stat().st_mtime > STATE_TTL_SECONDS:
                stale.unlink(missing_ok=True)
        marker.write_text("\n".join(keys), encoding="utf-8")
    except OSError:
        pass
    return fresh


def _hook(root: Path) -> None:
    try:
        payload: dict[str, Any] = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        payload = {}
    if payload.get("stop_hook_active") is True:
        return
    session_id = payload.get("session_id")
    findings = _unreported(
        root, session_id if isinstance(session_id, str) else None, scan_diff(root)
    )
    if not findings:
        return
    json.dump({"decision": "block", "reason": render(findings)}, sys.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", default="check", choices=("check", "hook", "text")
    )
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument(
        "--session-id",
        help="report each finding at most once per session (hook mode reads stdin)",
    )
    # Intermixed: before Python 3.12.x, `parse_args` binds both optional
    # positionals before `--session-id` and rejects trailing paths.
    args = parser.parse_intermixed_args(argv)

    root_raw = _git(Path.cwd(), "rev-parse", "--show-toplevel")
    root = Path(root_raw) if root_raw else Path.cwd()

    if args.mode == "hook":
        _hook(root)
        return 0

    findings = _unreported(
        root,
        args.session_id,
        scan_paths(root, args.paths) if args.paths else scan_diff(root),
    )
    if not findings:
        return 0
    print(render(findings))
    return 0 if args.mode == "text" else 1


if __name__ == "__main__":
    raise SystemExit(main())
