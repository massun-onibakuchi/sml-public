"""Shared parser, validation, and diff selection for report metadata."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "docs" / "reports"
REPORT_NAME = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})-.+\.md$")
KEY = re.compile(r"^[a-z][a-z0-9_]*$")
TAG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)?$")
TEXT_LIMITS = {
    "question": 240,
    "hypothesis": 300,
    "conclusion": 400,
    "scope": 300,
}
TAG_MAX_CHARS = 20
TAG_MAX_COUNT = 5

KINDS = {"experiment", "precommitment", "synthesis", "investigation"}
STATUSES = {"planned", "running", "completed", "stopped", "invalid"}
OUTCOMES = {"supports", "weakens", "mixed", "inconclusive", "none"}
RELEVANCE = {"active", "scoped", "superseded"}
FIELD_ORDER = (
    "kind",
    "status",
    "question",
    "hypothesis",
    "outcome",
    "conclusion",
    "relevance",
    "scope",
    "tags",
)
REQUIRED_KEYS = set(FIELD_ORDER)
FIELD_HELP = {
    "kind": "record type",
    "status": "execution/document lifecycle",
    "question": "decision-relevant question",
    "hypothesis": "falsifiable expectation for an experiment; null when not applicable",
    "outcome": "effect of the evidence on the hypothesis",
    "conclusion": "claim supported by this report's evidence",
    "relevance": "current retrieval status",
    "scope": "boundary within which the conclusion applies",
    "tags": "retrieval terms",
}
SEMANTIC_RULES = (
    "Completed report evidence is historical; do not rewrite observations to match later beliefs.",
    "Express changes in applicability through relevance and scope rather than rewriting prior evidence.",
    "Current beliefs spanning multiple reports belong in research synthesis, not retroactive edits to individual reports.",
)


class CatalogError(ValueError):
    pass


def read_frontmatter(path: Path) -> dict[str, Any]:
    """Parse a `---`-fenced block of `<key>: <JSON literal>` lines."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "---":
        raise CatalogError(f"{path}: missing frontmatter")

    try:
        end = lines.index("---", 1)
    except ValueError as exc:
        raise CatalogError(f"{path}: unterminated frontmatter") from exc

    metadata: dict[str, Any] = {}
    for line_number, line in enumerate(lines[1:end], start=2):
        key, separator, raw = line.partition(":")
        key = key.strip()
        raw = raw.strip()
        if not separator or not KEY.fullmatch(key) or not raw:
            raise CatalogError(
                f"{path}:{line_number}: expected '<key>: <JSON literal>'"
            )
        if key in metadata:
            raise CatalogError(f"{path}:{line_number}: duplicate key {key!r}")
        try:
            metadata[key] = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CatalogError(
                f"{path}:{line_number}: value for {key!r} must be a JSON literal"
            ) from exc

    return metadata


def _nonempty_string(path: Path, metadata: dict[str, Any], key: str) -> str:
    value = metadata[key]
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{path}: {key!r} must be a non-empty string")
    return value.strip()


def _bounded_text(path: Path, metadata: dict[str, Any], key: str) -> str:
    value = _nonempty_string(path, metadata, key)
    limit = TEXT_LIMITS[key]
    if len(value) > limit:
        raise CatalogError(f"{path}: {key!r} must be <= {limit} characters")
    return value


def parse_report(path: Path) -> dict[str, Any]:
    match = REPORT_NAME.match(path.name)
    if not match:
        raise CatalogError(
            f"{path}: active reports must be named YYYY-MM-DD-<slug>.md"
        )

    try:
        report_date = date.fromisoformat(match.group("date")).isoformat()
    except ValueError as exc:
        raise CatalogError(f"{path}: invalid date in filename") from exc

    metadata = read_frontmatter(path)
    missing = sorted(REQUIRED_KEYS - metadata.keys())
    if missing:
        raise CatalogError(f"{path}: missing frontmatter keys: {', '.join(missing)}")
    unknown = sorted(metadata.keys() - REQUIRED_KEYS)
    if unknown:
        raise CatalogError(f"{path}: unknown frontmatter keys: {', '.join(unknown)}")

    kind = _nonempty_string(path, metadata, "kind")
    status = _nonempty_string(path, metadata, "status")
    question = _bounded_text(path, metadata, "question")
    outcome = _nonempty_string(path, metadata, "outcome")
    conclusion = _bounded_text(path, metadata, "conclusion")
    relevance = _nonempty_string(path, metadata, "relevance")
    scope = _bounded_text(path, metadata, "scope")

    hypothesis = metadata["hypothesis"]
    if hypothesis is not None:
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise CatalogError(f"{path}: hypothesis must be null or a non-empty string")
        hypothesis = hypothesis.strip()
        if len(hypothesis) > TEXT_LIMITS["hypothesis"]:
            raise CatalogError(
                f"{path}: 'hypothesis' must be <= {TEXT_LIMITS['hypothesis']} characters"
            )

    tags = metadata["tags"]
    if not isinstance(tags, list) or not 1 <= len(tags) <= TAG_MAX_COUNT:
        raise CatalogError(f"{path}: tags must contain 1-{TAG_MAX_COUNT} entries")
    if any(not isinstance(tag, str) or not tag.strip() for tag in tags):
        raise CatalogError(f"{path}: every tag must be a non-empty string")
    tags = [tag.strip() for tag in tags]
    if len(set(tags)) != len(tags):
        raise CatalogError(f"{path}: tags must not contain duplicates")
    for tag in tags:
        if len(tag) > TAG_MAX_CHARS:
            raise CatalogError(
                f"{path}: tag {tag!r} must be <= {TAG_MAX_CHARS} characters"
            )
        if TAG.fullmatch(tag) is None:
            raise CatalogError(
                f"{path}: tag {tag!r} must be one or two lowercase kebab-case words"
            )

    if kind not in KINDS:
        raise CatalogError(f"{path}: unknown kind {kind!r}")
    if status not in STATUSES:
        raise CatalogError(f"{path}: unknown status {status!r}")
    if outcome not in OUTCOMES:
        raise CatalogError(f"{path}: unknown outcome {outcome!r}")
    if relevance not in RELEVANCE:
        raise CatalogError(f"{path}: unknown relevance {relevance!r}")
    if kind == "experiment" and not hypothesis:
        raise CatalogError(f"{path}: experiment reports require a hypothesis")
    if kind == "experiment" and status == "completed" and outcome == "none":
        raise CatalogError(f"{path}: completed experiments require an outcome")
    if status in {"planned", "running"} and outcome != "none":
        raise CatalogError(
            f"{path}: planned/running reports must keep outcome='none'"
        )

    return {
        "date": report_date,
        "file": path.name,
        "kind": kind,
        "status": status,
        "outcome": outcome,
        "relevance": relevance,
        "question": question,
        "hypothesis": hypothesis,
        "conclusion": conclusion,
        "scope": scope,
        "tags": tags,
    }


def render_contract() -> str:
    lines = [
        "Report frontmatter contract",
        "",
        "Use one <key>: <JSON literal> per frontmatter line.",
        "The filename owns the date: YYYY-MM-DD-<slug>.md.",
        "",
    ]
    enums = {
        "kind": KINDS,
        "status": STATUSES,
        "outcome": OUTCOMES,
        "relevance": RELEVANCE,
    }
    for key in FIELD_ORDER:
        detail = FIELD_HELP[key]
        constraints: list[str] = []
        if key in enums:
            constraints.append("values: " + " | ".join(sorted(enums[key])))
        if key in TEXT_LIMITS:
            constraints.append(f"max {TEXT_LIMITS[key]} characters")
        if key == "tags":
            constraints.extend(
                [
                    f"{1}-{TAG_MAX_COUNT} entries",
                    "unique",
                    f"max {TAG_MAX_CHARS} characters each",
                    "lowercase word or word-word",
                ]
            )
        suffix = f" ({'; '.join(constraints)})" if constraints else ""
        lines.append(f"- {key}: {detail}{suffix}")

    lines.extend(
        [
            "",
            "Cross-field rules:",
            "- experiment requires a non-null hypothesis",
            "- completed experiment requires outcome != none",
            "- planned or running reports require outcome = none",
            "",
            "Semantic rules:",
            *(f"- {rule}" for rule in SEMANTIC_RULES),
        ]
    )
    return "\n".join(lines)


def _scan_reports(paths: Iterable[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in paths:
        try:
            records.append(parse_report(path))
        except CatalogError as exc:
            errors.append(str(exc))
    return records, errors


def validate_reports(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records, errors = _scan_reports(paths)
    if errors:
        raise CatalogError("\n".join(errors))
    return records


def load_catalog(report_dir: Path = REPORT_DIR) -> tuple[list[dict[str, Any]], list[str]]:
    paths = [
        path
        for path in sorted(report_dir.glob("*.md"))
        if path.name != "AGENTS.md"
    ]
    records, errors = _scan_reports(paths)
    records.sort(key=lambda item: (item["date"], item["file"]), reverse=True)
    return records, errors


def git_optional(root: Path, *args: str) -> str | None:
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


def main_ref(root: Path) -> str:
    """Return the first of origin/main or main that exists."""

    for candidate in ("origin/main", "main"):
        if git_optional(root, "rev-parse", "--verify", "--quiet", candidate) is not None:
            return candidate
    raise CatalogError("neither origin/main nor main exists")


def merge_base_with_main(root: Path) -> str:
    for candidate in ("origin/main", "main"):
        if git_optional(root, "rev-parse", "--verify", "--quiet", candidate) is None:
            continue
        merge_base = git_optional(root, "merge-base", "HEAD", candidate)
        if merge_base:
            return merge_base
    raise CatalogError("cannot determine merge base with origin/main or main")


def changed_paths(root: Path, pathspec: str) -> list[str]:
    """Return existing files under `pathspec` changed from the main-branch merge base.

    The diff includes committed, staged, and unstaged changes plus untracked files.
    Deleted files are ignored.
    """

    base = merge_base_with_main(root)
    status = git_optional(
        root,
        "diff",
        "--name-status",
        "-M",
        "--diff-filter=ACMR",
        base,
        "--",
        pathspec,
    )
    if status is None:
        raise CatalogError(f"git diff failed while selecting changed {pathspec}")

    rels: set[str] = set()
    for line in status.splitlines():
        fields = line.split("\t")
        if len(fields) == 2:
            rels.add(fields[1])
        elif len(fields) == 3 and fields[0].startswith("R"):
            rels.add(fields[2])

    untracked = git_optional(
        root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "--",
        pathspec,
    )
    if untracked is None:
        raise CatalogError(f"git ls-files failed while selecting untracked {pathspec}")
    rels.update(untracked.splitlines())

    return sorted(rel for rel in rels if (root / rel).is_file())


def _is_active_report_path(rel: str) -> bool:
    path = Path(rel)
    return (
        path.parent.as_posix() == "docs/reports"
        and path.name != "AGENTS.md"
        and REPORT_NAME.fullmatch(path.name) is not None
    )


def changed_report_paths(root: Path = REPO_ROOT) -> list[Path]:
    """Return existing active reports changed from the main-branch merge base."""

    return [
        root / rel
        for rel in changed_paths(root, "docs/reports")
        if _is_active_report_path(rel)
    ]
