from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "docs" / "reports"
FINDING_DIR = REPO_ROOT / "docs" / "findings"
REPORT_NAME = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})-.+\.md$")
FINDING_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)+\.md$")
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
OPEN_STATUSES = {"planned", "running"}
FIELD_ORDER = (
    "kind",
    "status",
    "question",
    "hypothesis",
    "outcome",
    "conclusion",
    "reviewed_findings",
    "distilled_findings",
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
    "scope": "boundary within which the conclusion applies",
    "tags": "retrieval terms",
    "reviewed_findings": "docs/findings notes that shaped a decision in this design, not every note read",
    "distilled_findings": (
        "docs/findings notes created or updated from this report's evidence; null while planned "
        "or running. Closing a study distills each reusable result; [] means none was recorded"
    ),
}
SEMANTIC_RULES = (
    "Completed report evidence is historical; do not rewrite observations to match later beliefs.",
    "Reusable conclusions and their current applicability live in docs/findings notes, one mechanism per note; update those notes rather than rewriting prior evidence.",
    "Do not restate known dead ends in a report; list the notes you relied on in reviewed_findings and describe only how this design treats them.",
)


class CatalogError(ValueError):
    pass


def read_frontmatter(path: Path, text: str | None = None) -> dict[str, Any]:
    """Parse a `---`-fenced block of `<key>: <JSON literal>` lines from `path` or its `text`."""
    lines = (path.read_text(encoding="utf-8") if text is None else text).splitlines()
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


def _finding_names(path: Path, value: Any, key: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(name, str) or FINDING_NAME.fullmatch(name) is None for name in value
    ):
        raise CatalogError(f"{path}: {key!r} must be a list of docs/findings file names")
    if len(set(value)) != len(value):
        raise CatalogError(f"{path}: {key!r} must not contain duplicates")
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
    if kind == "experiment" and not hypothesis:
        raise CatalogError(f"{path}: experiment reports require a hypothesis")
    if kind == "experiment" and status == "completed" and outcome == "none":
        raise CatalogError(f"{path}: completed experiments require an outcome")
    if status in OPEN_STATUSES and outcome != "none":
        raise CatalogError(
            f"{path}: planned/running reports must keep outcome='none'"
        )

    reviewed = _finding_names(path, metadata["reviewed_findings"], "reviewed_findings")
    distilled = metadata["distilled_findings"]
    if status in OPEN_STATUSES:
        if distilled is not None:
            raise CatalogError(
                f"{path}: planned/running reports must keep distilled_findings=null"
            )
    elif distilled is None:
        raise CatalogError(
            f"{path}: a {status} report must list the docs/findings notes its evidence created "
            "or updated in distilled_findings ([] only when it yields no reusable finding)"
        )
    else:
        distilled = _finding_names(path, distilled, "distilled_findings")

    return {
        "date": report_date,
        "file": path.name,
        "kind": kind,
        "status": status,
        "outcome": outcome,
        "question": question,
        "hypothesis": hypothesis,
        "conclusion": conclusion,
        "scope": scope,
        "tags": tags,
        "reviewed_findings": reviewed,
        "distilled_findings": distilled,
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
            "- planned or running reports require distilled_findings = null",
            "- completed, stopped or invalid reports require a distilled_findings list",
            "- every listed finding must exist under docs/findings/",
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


def validate_reports(
    paths: Iterable[Path], finding_dir: Path = FINDING_DIR, root: Path = REPO_ROOT
) -> list[dict[str, Any]]:
    paths = list(paths)
    records, errors = _scan_reports(paths)
    by_name = {path.name: path for path in paths}
    # Notes may later be pruned; only names this change cites anew must exist.
    for record in records:
        base = frontmatter_at_base(by_name[record["file"]], root) or {}
        for key in ("reviewed_findings", "distilled_findings"):
            cited = base.get(key) if isinstance(base.get(key), list) else []
            for name in record[key] or ():
                if name not in cited and not (finding_dir / name).is_file():
                    errors.append(f"{record['file']}: {key} names missing finding {name!r}")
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


def frontmatter_at_base(path: Path, root: Path = REPO_ROOT) -> dict[str, Any] | None:
    """The file's frontmatter at main's merge base; None if it did not exist there or git cannot
    tell."""
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
        base = merge_base_with_main(root)
    except (ValueError, CatalogError):
        return None
    text = git_optional(root, "show", f"{base}:{rel}")
    if text is None:
        return None
    try:
        return read_frontmatter(path, text)
    except CatalogError:
        return None


def changed_paths(root: Path, pathspec: str) -> list[str]:
    """Existing paths changed since main’s merge base, including staged, unstaged and untracked
    files."""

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
    return [
        root / rel
        for rel in changed_paths(root, "docs/reports")
        if _is_active_report_path(rel)
    ]
