#!/usr/bin/env python3
"""Reject links to prunable evidence from maintained code and documentation.

Prose in README.md files, docs/*.md, and docs/specs/* is checked outside Markdown
fences. README link destinations are resolved relative to the README; top-level docs
also recognize research/... and reports/... links. Code is checked only in comments
and Python docstrings/string statements, not ordinary string literals. Other files in
docs/research/, docs/reports/, and artifacts/ are excluded. In addition,
docs/remote-compute.md cannot link to the repository's artifacts/ tree.
HTTP(S) web links are allowed.

Research and report files are prunable investigation artifacts, not durable authority.
Keep durable rationale inline or in a spec instead of linking to those files.

By default, check added lines since the main merge-base plus untracked files; explicit
paths check full files. OMP and Pi stop hooks use the exit status of `check`;
`hook` mode emits the same findings as a JSON stop decision.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import posixpath
import re
import subprocess
import sys
import tokenize
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINK = re.compile(
    r"(?:docs/research/|docs/reports/|\.\./research/|\.\./reports/)[\w./-]+\.md"
)
ROOT_DOC_LINK = re.compile(
    LINK.pattern + r"|(?<![\w./-])(?:\./)?(?:research|reports)/[\w./-]+\.md"
)
MARKDOWN_DESTINATION = re.compile(r"(?:\]\(\s*|\]:\s*)<?([^\s)>]+)")
WEB_URL = re.compile(r"https?://[^\s<>()\"']+", re.IGNORECASE)
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
FENCED_BLOCK = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)

SPEC_DIR = "docs/specs/"
REMOTE_COMPUTE_DOC = "docs/remote-compute.md"
EXCLUDED_DIRS = ("docs/research/", "docs/reports/", "artifacts/")

C_FAMILY = {
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh",
    ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java",
}
HASH_COMMENT = {
    ".sh", ".bash", ".yml", ".yaml", ".toml", ".cfg", ".ini",
    ".mk", ".cmake", ".pyx", ".pxd", ".pxi",
}
HASH_COMMENT_NAMES = {"Makefile", "Dockerfile", "CMakeLists.txt"}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    text: str
    artifact_link: bool = False


def _spans(pattern: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    return [m.span() for m in pattern.finditer(text)]


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in spans)


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _comment_marker(line: str, markers: tuple[str, ...]) -> int | None:
    """Index of the first marker outside a quoted string, else None."""
    quote = None
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            i += 1
            continue
        for marker in markers:
            if line.startswith(marker, i):
                return i
        i += 1
    return None


def _marker_comment_spans(text: str, markers: tuple[str, ...]) -> list[tuple[int, int]]:
    spans = []
    offset = 0
    for line in text.splitlines(keepends=True):
        bare = line.rstrip("\n")
        start = _comment_marker(bare, markers)
        if start is not None:
            spans.append((offset + start, offset + len(bare)))
        offset += len(line)
    return spans


def _python_comment_spans(text: str) -> list[tuple[int, int]] | None:
    """Exact `#` comment spans via tokenize; None if the file fails to tokenize."""
    offsets = _line_offsets(text)
    spans = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                spans.append(
                    (
                        offsets[tok.start[0] - 1] + tok.start[1],
                        offsets[tok.end[0] - 1] + tok.end[1],
                    )
                )
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return None
    return spans


def _python_string_statement_spans(text: str) -> list[tuple[int, int]]:
    """Spans of bare string-literal statements: docstrings and banner comments."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    offsets = _line_offsets(text)
    spans = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        value = node.value
        if value.end_lineno is None or value.end_col_offset is None:
            continue
        spans.append(
            (
                offsets[value.lineno - 1] + value.col_offset,
                offsets[value.end_lineno - 1] + value.end_col_offset,
            )
        )
    return spans


def _context(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    if end == -1:
        end = len(text)
    return " ".join(text[start:end].split())[:160]


def _line_number(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def in_scope(rel: str) -> bool:
    return Path(rel).name == "README.md" or not rel.startswith(EXCLUDED_DIRS)


def is_prose(rel: str) -> bool:
    return Path(rel).name == "README.md" or rel.startswith(SPEC_DIR) or (
        Path(rel).parent == Path("docs") and rel.endswith(".md")
    )


def _local_link_path(path: str, target: str) -> str | None:
    try:
        parsed = urlsplit(target)
    except ValueError:
        return None
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    target_path = unquote(parsed.path)
    if target_path.startswith("/"):
        return posixpath.normpath(target_path.lstrip("/"))
    return posixpath.normpath(posixpath.join(posixpath.dirname(path), target_path))


def scan_prose(path: str, text: str) -> list[Finding]:
    fenced = _spans(FENCED_BLOCK, text)
    web_urls = _spans(WEB_URL, text)
    findings = []
    links = ROOT_DOC_LINK if Path(path).parent == Path("docs") else LINK
    for match in links.finditer(text):
        pos = match.start()
        if _in_spans(pos, fenced) or _in_spans(pos, web_urls):
            continue
        findings.append(Finding(path, _line_number(text, pos), _context(text, pos)))
    remote_compute = path == REMOTE_COMPUTE_DOC
    if remote_compute or Path(path).name == "README.md":
        matched_lines = {finding.line for finding in findings}
        for match in MARKDOWN_DESTINATION.finditer(text):
            pos = match.start(1)
            line = _line_number(text, pos)
            if line in matched_lines or _in_spans(pos, fenced):
                continue
            target = _local_link_path(path, match.group(1))
            if target is None:
                continue
            if remote_compute:
                prohibited = target.partition("/")[0] == "artifacts"
            else:
                prohibited = target.endswith(".md") and target.startswith(("docs/research/", "docs/reports/"))
            if prohibited:
                findings.append(Finding(path, line, _context(text, pos), artifact_link=remote_compute))
                matched_lines.add(line)
    return sorted(findings, key=lambda finding: finding.line)


def scan_code(path: str, text: str) -> list[Finding]:
    ext = Path(path).suffix
    name = Path(path).name
    if ext == ".py":
        spans = _python_comment_spans(text)
        if spans is None:
            spans = _marker_comment_spans(text, ("#",))
        spans = spans + _python_string_statement_spans(text)
    elif ext in C_FAMILY:
        spans = _marker_comment_spans(text, ("//",)) + _spans(BLOCK_COMMENT, text)
    elif ext in HASH_COMMENT or name in HASH_COMMENT_NAMES:
        spans = _marker_comment_spans(text, ("#",))
    else:
        spans = []
    web_urls = _spans(WEB_URL, text)
    findings = []
    for match in LINK.finditer(text):
        pos = match.start()
        if _in_spans(pos, spans) and not _in_spans(pos, web_urls):
            findings.append(Finding(path, _line_number(text, pos), _context(text, pos)))
    return findings


def scan_text(rel: str, text: str) -> list[Finding]:
    return scan_prose(rel, text) if is_prose(rel) else scan_code(rel, text)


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


def _base_ref(root: Path) -> str | None:
    for candidate in ("origin/main", "main"):
        if _git(root, "rev-parse", "--verify", "--quiet", candidate) is None:
            continue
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


def scan_paths(root: Path, paths: Sequence[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        try:
            rel = path.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        if in_scope(rel):
            findings.extend(scan_text(rel, text))
    return sorted(findings, key=lambda f: (f.path, f.line))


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
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        findings.extend(
            finding
            for finding in scan_text(rel, text)
            if added is None or finding.line in added
        )
    return sorted(findings, key=lambda f: (f.path, f.line))


def render(findings: Sequence[Finding]) -> str:
    guidance = []
    if any(not finding.artifact_link for finding in findings):
        guidance.append(
            "Do not cite docs/research/ or docs/reports/ from maintained prose or code comments."
            " Inline the durable rationale or cite a spec instead."
        )
    if any(finding.artifact_link for finding in findings):
        guidance.append(
            f"Do not link to artifacts/ from {REMOTE_COMPUTE_DOC}."
            " State the operating constraint inline or link to a maintained script or spec."
        )
    body = "\n".join(f"- {f.path}:{f.line} {f.text}" for f in findings)
    return "\n\n".join([*guidance, body])


def _hook(root: Path) -> None:
    findings = scan_diff(root)
    if not findings:
        return
    json.dump({"decision": "block", "reason": render(findings)}, sys.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", default="check", choices=("check", "hook", "text")
    )
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args(argv)

    root_raw = _git(Path.cwd(), "rev-parse", "--show-toplevel")
    root = Path(root_raw) if root_raw else Path.cwd()

    if args.mode == "hook":
        _hook(root)
        return 0

    findings = scan_paths(root, args.paths) if args.paths else scan_diff(root)
    if not findings:
        return 0
    print(render(findings))
    return 0 if args.mode == "text" else 1


if __name__ == "__main__":
    raise SystemExit(main())
