#!/usr/bin/env python3
"""Catalog, search and lint distilled experiment findings (docs/findings/).

Note frontmatter is the only index. Staleness is derived when read, by comparing each note's
recorded regime with docs/findings/regime.json and checking its code anchors; notes never carry
a hand-maintained freshness field."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

from report_metadata import (
    FINDING_DIR,
    FINDING_NAME,
    KEY,
    OPEN_STATUSES,
    REPO_ROOT,
    CatalogError,
    changed_paths,
    git_optional,
    frontmatter_at_base,
    read_frontmatter,
)
from research_report_link_lint import scan_text as scan_doc_links

REGIME_FILE = "regime.json"
VERDICTS = {
    "effective": "adopt: the change paid under the recorded regime",
    "ineffective": "reject: the change did not pay under the recorded regime",
    "conditional": "pays only under a stated condition, or the evidence cannot settle it yet",
    "superseded": "replaced by superseded_by; hidden from default listings",
}
CONFIDENCE = {
    "high": "replicated seeds or a strength confirmation whose interval settles the verdict",
    "medium": "one seed, or proxy metrics with a clear margin",
    "low": "a probe, one noisy run or numbers recovered from logs; a warning, not a ban",
}
SUBSYSTEMS = (
    "architecture",
    "training",
    "teacher",
    "search",
    "self-play",
    "inference",
    "evaluation",
    "infra",
)
SYMPTOMS = {
    "overfitting": "held-out loss stalls or worsens while training loss falls",
    "fit-variance": "seed-to-seed spread of fits rivals the effect",
    "transfer-gap": "the student absorbs little of a better teacher or search label",
    "proxy-mismatch": "offline metric gains do not become playing strength",
    "policy-dilution": "policy mass spreads over equivalent or weak actions",
    "value-ceiling": "value loss stops improving with more data or capacity",
    "hidden-info-gap": "concealed cards or opponent intent are mis-modelled",
    "anchor-drift": "re-anchored targets or self-referential lineages drift",
    "entropy-collapse": "policy entropy or breadth collapses during training",
    "gpu-latency": "per-move GPU inference cost erodes searched strength",
    "precision-drift": "reduced precision changes targets or decisions",
    "sample-inefficiency": "the gain costs more rows, steps or L4 hours than an alternative",
    "eval-confounder": "a measurement artefact masks or fakes the effect",
    "throughput-bottleneck": "a pipeline stage caps rows, games or fits per hour",
    "repeated-trial": "a measured dead end is re-proposed or rerun without new evidence",
    "knowledge-loss": "reusable results stay buried in study logs or vanish when those are pruned",
}
FIELD_HELP = {
    "verdict": "the single verdict this note records",
    "confidence": "strength of the evidence behind the verdict",
    "subsystem": "primary subsystem; also the filename prefix",
    "symptoms": "bottlenecks or failure modes the note addresses",
    "techniques": "changes tried, as reusable kebab-case names; reuse names already in use",
    "regime": (
        "only the regime.json keys whose change could overturn the verdict (see Revisit when), "
        "with the values measured under; usually not incumbent"
    ),
    "recorded": "date the finding was first measured (YYYY-MM-DD)",
    "verified": "date of the latest measurement; a re-read without measuring does not count",
    "commit": "7-40 hex SHA of the measured code; the base commit for an unmerged trial",
    "supersedes": "notes this note replaces",
    "superseded_by": "replacing note; required exactly when verdict is superseded",
    "summary": "numbers, baseline and core reason, enough to decide whether to open the note",
    "code_anchors": "repo paths the finding depends on; [] unless implementation-specific",
}
FIELD_ORDER = tuple(FIELD_HELP)
SUMMARY_MAX = 200
LIST_LIMITS = {"symptoms": 3, "techniques": 3}
TECHNIQUE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
TECHNIQUE_MAX = 32
COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
SECTIONS = ("Change", "Measurement", "Mechanism", "Revisit when", "Source")
MEASUREMENT_LABELS = ("Workload", "Hardware", "Result", "Command")
# Size is budgeted in characters, not lines: a line cap is met by lengthening lines, which saves
# the reader nothing. The only way under a character budget is to cut or split the note.
BODY_MAX_CHARS = 6500
SUPERSEDED_PRUNE_DAYS = 30
LOW_CONFIDENCE_PRUNE_DAYS = 60
BODY_TEMPLATE = """\
# <change or target>: <verdict in one sentence>

## Change
Exact difference from the baseline: structure, hyperparameters, where it applies. For an
unmerged trial, say so and summarise the diff.

## Measurement
- Workload: rows/window, evaluation sets, currency, seeds
- Hardware: device and precision
- Result: baseline -> changed value, difference with 95% CI or seed spread, guardrails, cost
- Command: rerunnable command and arguments at `commit`

## Mechanism
Why the verdict holds: the causal account that lets a later reader transfer or revisit it.

## Revisit when
- One bullet per independent trigger: the regime key, code or resource change that could
  overturn the verdict. A bullet holds only in full; spell out "both ... and" when a trigger has
  several required parts, so a partial match is never read as a licence to rerun.

## Source
Commit or PR and primary-data locators only."""
GRANULARITY = (
    "One verdict: if the evidence would be 'mixed', split the note by mechanism.",
    "One decision: the note maps to one adopt/reject/revisit choice in a future plan; a sweep "
    "over one mechanism stays in one note.",
    "One revisit condition: measurements that would be overturned by different conditions "
    "belong in different notes.",
    f"Self-contained in at most {BODY_MAX_CHARS:,} body characters; longer notes mix mechanisms or "
    "carry an execution log that belongs in the report.",
)
LIFECYCLE = (
    "Re-measured under the same regime with the same verdict: update the note in place "
    "(verified, commit, Measurement); compress the old numbers to one line.",
    "Verdict reversed or replaced by a different mechanism: write a new note with supersedes "
    "and set the old note's verdict to superseded and superseded_by to the new note.",
    "A baseline change (promotion, optimizer, search, loop) edits regime.json only; "
    "check-drift then flags the notes whose regime no longer holds. Regime values are labels "
    "compared exactly: record sizes and counts in Measurement, not in regime.",
    f"Delete a superseded note {SUPERSEDED_PRUNE_DAYS} days after its successor carries the "
    "point, a note whose feature left the product without a general lesson, or a low-confidence "
    f"note unverified for {LOW_CONFIDENCE_PRUNE_DAYS} days whose regime has shifted. Deleting a "
    "superseded note also removes it from its successor's supersedes.",
    "Keep plausible dead ends that agents keep re-proposing as long as their regime holds.",
)
WHEN = (
    "Before a report is closed (completed, stopped or invalid): create or update one note per "
    "mechanism and list them in the report's distilled_findings.",
    "After abandoning a trial or probe without a report: record the note directly.",
    "After re-testing a note whose Revisit-when condition held: update it or supersede it.",
    "Not while an experiment is planned or running, and not for ideas without measurements.",
)
STOPWORDS = frozenset(
    """a about after all an and any are as at be been before but by can could do does done
    during each for from had has have how if in into is it its more most no not of on only or
    other our over per same should so than that the their then there these this those through
    to under up us use used using vs was we were what when where whether which while who why
    will with without would yes""".split()
)


def _today() -> date:
    return date.today()


def load_regime(finding_dir: Path = FINDING_DIR) -> dict[str, str]:
    path = finding_dir / REGIME_FILE
    try:
        regime = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError(f"{path}: unreadable regime: {exc}") from exc
    if not isinstance(regime, dict) or not regime:
        raise CatalogError(f"{path}: regime must be a non-empty JSON object")
    for key, value in regime.items():
        if not KEY.fullmatch(key) or not isinstance(value, str) or not value.strip():
            raise CatalogError(f"{path}: {key!r} must be a snake_case key with a non-empty string")
    return regime


def _date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _terms(problems: list[str], metadata: dict[str, Any], key: str) -> list[str]:
    value = metadata.get(key)
    limit = LIST_LIMITS[key]
    if not isinstance(value, list) or not 1 <= len(value) <= limit:
        problems.append(f"{key} must list 1-{limit} entries")
        return []
    if any(not isinstance(term, str) for term in value):
        problems.append(f"{key} entries must be strings")
        return []
    if len(set(value)) != len(value):
        problems.append(f"{key} must not repeat entries")
    good = value
    if key == "symptoms":
        problems.extend(
            f"unknown symptom {term!r}; use the contract vocabulary or extend SYMPTOMS deliberately"
            for term in value
            if term not in SYMPTOMS
        )
    else:
        problems.extend(
            f"technique {term!r} must be kebab-case, at most {TECHNIQUE_MAX} characters"
            for term in value
            if not TECHNIQUE.fullmatch(term) or len(term) > TECHNIQUE_MAX
        )
    return good


def _names(problems: list[str], value: Any, key: str, own: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(name, str) or not FINDING_NAME.fullmatch(name) for name in value
    ):
        problems.append(f"{key} must be a list of finding file names")
        return []
    if own in value:
        problems.append(f"{key} must not name the note itself")
    return value


def _body(problems: list[str], lines: list[str]) -> str:
    while lines and not lines[-1].strip():
        lines.pop()
    size = len("\n".join(lines))
    if size > BODY_MAX_CHARS:
        problems.append(
            f"body has {size:,} characters; the limit is {BODY_MAX_CHARS:,}. Cut the execution log or "
            "split by mechanism; line wrapping does not change the count"
        )
    title = ""
    sections: dict[str, list[str]] = {}
    order: list[str] = []
    current: list[str] | None = None
    fenced = False
    for line in lines:
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("# ") and not title and not order:
            title = line[2:].strip()
            continue
        if not fenced and line.startswith("## "):
            name = line[3:].strip()
            order.append(name)
            current = sections.setdefault(name, [])
            continue
        if current is not None:
            current.append(line)
        elif line.strip() and not title:
            problems.append("body must start with a '# <change>: <verdict>' title")
            title = "?"
    if not title:
        problems.append("body must start with a '# <change>: <verdict>' title")
    if tuple(order) != SECTIONS:
        problems.append(
            "body sections must be exactly: " + ", ".join(f"## {name}" for name in SECTIONS)
            + f" (found: {', '.join(order) or 'none'})"
        )
    for name in SECTIONS:
        if name in sections and not any(line.strip() for line in sections[name]):
            problems.append(f"section '## {name}' is empty")
    measurement = [line.replace("*", "").strip() for line in sections.get("Measurement", [])]
    for label in MEASUREMENT_LABELS:
        # A parenthetical qualifier is fine: "- Result (control vs change):".
        if not any(re.match(rf"-\s*{label}(\s*\([^)]*\))?\s*:", line) for line in measurement):
            problems.append(f"Measurement must include a '- {label}:' item")
    return title


def parse_finding(path: Path, regime: dict[str, str]) -> dict[str, Any]:
    """Validate one note's structure and return its record; raise listing every problem."""
    problems: list[str] = []
    name = path.name
    if not FINDING_NAME.fullmatch(name):
        problems.append("file name must be <subsystem>-<slug>.md in lowercase kebab-case")
    metadata = read_frontmatter(path)
    missing = [key for key in FIELD_ORDER if key not in metadata]
    unknown = sorted(metadata.keys() - set(FIELD_ORDER))
    if missing:
        problems.append(f"missing frontmatter keys: {', '.join(missing)}")
    if unknown:
        problems.append(f"unknown frontmatter keys: {', '.join(unknown)}")

    def enum(key: str, allowed: Iterable[str]) -> Any:
        value = metadata.get(key)
        if not isinstance(value, str) or value not in allowed:
            problems.append(f"{key} must be one of {', '.join(allowed)}")
        return value

    verdict = enum("verdict", VERDICTS)
    enum("confidence", CONFIDENCE)
    subsystem = enum("subsystem", SUBSYSTEMS)
    if subsystem in SUBSYSTEMS and (not name.startswith(f"{subsystem}-") or name == f"{subsystem}-.md"):
        problems.append(f"file name must start with '{subsystem}-' followed by a slug")
    symptoms = _terms(problems, metadata, "symptoms")
    techniques = _terms(problems, metadata, "techniques")

    note_regime = metadata.get("regime")
    if not isinstance(note_regime, dict) or not note_regime:
        problems.append("regime must be a non-empty object of regime.json keys")
        note_regime = {}
    for key, value in note_regime.items():
        if key not in regime:
            problems.append(f"regime key {key!r} is not declared in {REGIME_FILE}")
        if not isinstance(value, str) or not value.strip():
            problems.append(f"regime value for {key!r} must be a non-empty string")

    recorded, verified = _date(metadata.get("recorded")), _date(metadata.get("verified"))
    if recorded is None or verified is None:
        problems.append("recorded and verified must be YYYY-MM-DD dates")
    elif verified < recorded:
        problems.append("verified must not precede recorded")
    commit = metadata.get("commit")
    if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
        problems.append("commit must be a 7-40 character lowercase hex SHA")

    supersedes = _names(problems, metadata.get("supersedes"), "supersedes", name)
    superseded_by = metadata.get("superseded_by")
    if superseded_by is not None:
        _names(problems, [superseded_by], "superseded_by", name)
    if (verdict == "superseded") != (superseded_by is not None):
        problems.append("superseded_by is required exactly when verdict is superseded")

    summary = metadata.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        problems.append("summary must be a non-empty string")
    elif len(summary) > SUMMARY_MAX:
        problems.append(f"summary must be <= {SUMMARY_MAX} characters (has {len(summary)})")
    anchors = metadata.get("code_anchors")
    if not isinstance(anchors, list) or any(not isinstance(item, str) or not item for item in anchors):
        problems.append("code_anchors must be a list of repo-relative paths")
        anchors = []

    lines = path.read_text(encoding="utf-8").splitlines()
    title = _body(problems, lines[lines.index("---", 1) + 1 :])
    if problems:
        raise CatalogError("\n".join(f"{path.name}: {problem}" for problem in problems))
    return {
        "file": name,
        "title": title,
        "verdict": verdict,
        "confidence": metadata["confidence"],
        "subsystem": subsystem,
        "symptoms": symptoms,
        "techniques": techniques,
        "regime": note_regime,
        "recorded": recorded.isoformat(),
        "verified": verified.isoformat(),
        "commit": commit,
        "supersedes": supersedes,
        "superseded_by": superseded_by,
        "summary": summary.strip(),
        "code_anchors": anchors,
    }


def note_paths(finding_dir: Path = FINDING_DIR) -> list[Path]:
    return sorted(path for path in finding_dir.glob("*.md") if path.name != "AGENTS.md")


def load_findings(
    finding_dir: Path = FINDING_DIR, root: Path = REPO_ROOT
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse every note and derive its drift from regime.json and its code anchors."""
    regime = load_regime(finding_dir)
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in note_paths(finding_dir):
        try:
            record = parse_finding(path, regime)
        except CatalogError as exc:
            errors.append(str(exc))
            continue
        record["drift"] = {
            key: {"recorded": value, "current": regime[key]}
            for key, value in record["regime"].items()
            if regime.get(key) != value
        }
        record["missing_anchors"] = [a for a in record["code_anchors"] if not (root / a).exists()]
        records.append(record)
    records.sort(key=lambda r: (SUBSYSTEMS.index(r["subsystem"]), r["file"]))
    return records, errors


def link_problems(records: Iterable[dict[str, Any]]) -> list[str]:
    """supersedes and superseded_by must agree in both directions and never cycle."""
    by_name = {record["file"]: record for record in records}
    problems: list[str] = []
    for name, record in by_name.items():
        for old in record["supersedes"]:
            target = by_name.get(old)
            if target is None:
                problems.append(f"{name}: supersedes missing note {old!r} (if it was pruned, drop it from supersedes)")
            elif target["superseded_by"] != name:
                problems.append(f"{name}: supersedes {old}, whose superseded_by must be {name!r}")
        successor = record["superseded_by"]
        if successor is not None:
            target = by_name.get(successor)
            if target is None:
                problems.append(f"{name}: superseded_by missing note {successor!r}")
            elif name not in target["supersedes"]:
                problems.append(f"{name}: superseded_by {successor}, whose supersedes must list {name!r}")
        seen = {name}
        while successor is not None and successor in by_name:
            if successor in seen:
                problems.append(f"{name}: superseded_by chain forms a cycle")
                break
            seen.add(successor)
            successor = by_name[successor]["superseded_by"]
    return problems


def authoring_problems(path: Path, record: dict[str, Any], root: Path) -> list[str]:
    """Checks that hold when a note is written but may lapse later (deleted code, pruned links)."""
    problems: list[str] = []
    if git_optional(root, "cat-file", "-e", f"{record['commit']}^{{commit}}") is None:
        problems.append(f"commit {record['commit']} is not a commit in this repository")
    problems.extend(f"code anchor {anchor!r} does not exist" for anchor in record["missing_anchors"])
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    problems.extend(
        f"line {link.line} cites prunable evidence ({link.text}); notes must stand alone: cite the "
        "commit, PR and artifacts instead"
        for link in scan_doc_links(rel, path.read_text(encoding="utf-8"))
    )
    return [f"{path.name}: {problem}" for problem in problems]


def changed_note_paths(root: Path = REPO_ROOT) -> list[Path]:
    return [
        root / rel
        for rel in changed_paths(root, "docs/findings")
        if Path(rel).parent.as_posix() == "docs/findings"
        and rel.endswith(".md")
        and Path(rel).name != "AGENTS.md"
    ]


def lint(
    paths: Iterable[Path] | None = None, finding_dir: Path = FINDING_DIR, root: Path = REPO_ROOT
) -> list[str]:
    """Structure and links of every note; authoring checks of the given or changed notes."""
    records, errors = load_findings(finding_dir, root)
    errors.extend(link_problems(records))
    by_name = {record["file"]: record for record in records}
    targets = changed_note_paths(root) if paths is None else list(paths)
    for path in targets:
        record = by_name.get(path.name)
        if record is not None and path.resolve().parent == finding_dir.resolve():
            errors.extend(authoring_problems(path, record, root))
    return errors


# Retrieval: a small idf-weighted bag of words over each note's title, summary and controlled
# terms. Technique and symptom words weigh double; they are the vocabulary a plan names. The
# smoothed idf (1 + ln N/df) keeps a word's weight at least 1 in a small corpus.
def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if len(w) > 1 and w not in STOPWORDS]


def _note_weights(record: dict[str, Any]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for token in _tokens(f"{record['title']} {record['summary']} {record['subsystem']}"):
        weights[token] = 1.0
    for term in (*record["techniques"], *record["symptoms"]):
        for token in _tokens(term):
            weights[token] = 2.0
    return weights


def rank(records: list[dict[str, Any]], text: str) -> list[tuple[float, dict[str, Any]]]:
    query = set(_tokens(text))
    if not query or not records:
        return []
    weights = [_note_weights(record) for record in records]
    frequency: dict[str, int] = {}
    for note in weights:
        for token in note:
            frequency[token] = frequency.get(token, 0) + 1
    scored = []
    for record, note in zip(records, weights):
        score = sum(
            weight * (1 + math.log(len(records) / frequency[token]))
            for token, weight in note.items()
            if token in query
        )
        if score > 0:
            scored.append((score, record))
    scored.sort(key=lambda item: (-item[0], item[1]["file"]))
    return scored


# A related note scores at least an absolute floor and a share of the best match, since longer
# reports accumulate incidental overlap with every note.
RELATED_MIN_SCORE = 5.0
RELATED_SHARE_OF_BEST = 0.6
RELATED_LIMIT = 4


def related(
    report: Path, records: list[dict[str, Any]], root: Path = REPO_ROOT
) -> tuple[str | None, list[dict[str, Any]]]:
    """Current notes matching a report's frontmatter and headings that it does not list yet.
    A report already closed at main's merge base is historical evidence: nothing to suggest."""
    metadata = read_frontmatter(report)
    status = metadata.get("status")
    status = status if isinstance(status, str) else None
    if status not in OPEN_STATUSES:
        base = frontmatter_at_base(report, root)
        if base is not None and base.get("status") not in OPEN_STATUSES:
            return status, []
    listed = set()
    for key in ("reviewed_findings", "distilled_findings"):
        value = metadata.get(key)
        if isinstance(value, list):
            listed.update(item for item in value if isinstance(item, str))
    headings = " ".join(
        line.lstrip("#") for line in report.read_text(encoding="utf-8").splitlines()
        if line.startswith("#")
    )
    fields = [metadata.get(key) for key in ("question", "hypothesis", "scope", "tags")]
    text = " ".join(" ".join(v) if isinstance(v, list) else str(v or "") for v in fields)
    current = [r for r in records if r["verdict"] != "superseded"]
    ranked = rank(current, f"{text} {headings}")
    floor = max(RELATED_MIN_SCORE, RELATED_SHARE_OF_BEST * ranked[0][0]) if ranked else 0
    matches = [r for score, r in ranked if score >= floor and r["file"] not in listed]
    return status, matches[:RELATED_LIMIT]


def _cell(value: Any) -> str:
    if isinstance(value, list):
        value = ", ".join(value)
    return " ".join(str(value).split()).replace("|", "\\|") or "—"


def drift_text(record: dict[str, Any], values: bool = True) -> str:
    parts = [f"{key} {v['recorded']}→{v['current']}" if values else key for key, v in record["drift"].items()]
    parts.extend(f"missing {anchor}" for anchor in record["missing_anchors"])
    return "; ".join(parts)


def print_table(records: list[dict[str, Any]]) -> None:
    columns = ("Finding", "Verdict", "Conf.", "Techniques", "Symptoms", "Verified", "Drift", "Summary")
    print("| " + " | ".join(columns) + " |")
    print("|" + " --- |" * len(columns))
    for r in records:
        cells = (r["file"], r["verdict"], r["confidence"], r["techniques"], r["symptoms"],
                 r["verified"], drift_text(r, values=False), r["summary"])
        print("| " + " | ".join(_cell(cell) for cell in cells) + " |")


def render_contract(records: list[dict[str, Any]], regime: dict[str, str]) -> str:
    in_use: dict[str, int] = {}
    for record in records:
        for technique in record["techniques"]:
            in_use[technique] = in_use.get(technique, 0) + 1
    lines = [
        "Finding contract (docs/findings/<subsystem>-<slug>.md)",
        "",
        "One note records one verdict about one mechanism, effective or not, and stands alone:",
        "it must not depend on docs/reports or docs/research, which may be pruned.",
        "Frontmatter: one <key>: <JSON literal> per line; every key is required (write them in this order):",
    ]
    for key in FIELD_ORDER:
        lines.append(f"- {key}: {FIELD_HELP[key]}")
    lines += ["", "verdict:", *(f"- {k}: {v}" for k, v in VERDICTS.items())]
    lines += ["", "confidence:", *(f"- {k}: {v}" for k, v in CONFIDENCE.items())]
    lines += ["", "subsystem: " + " | ".join(SUBSYSTEMS)]
    lines += ["", f"symptoms (1-{LIST_LIMITS['symptoms']}, controlled):",
              *(f"- {k}: {v}" for k, v in SYMPTOMS.items())]
    lines += ["", f"techniques (1-{LIST_LIMITS['techniques']}, kebab-case); in use:",
              "- " + (", ".join(f"{k} ({n})" for k, n in sorted(in_use.items())) or "none")]
    lines += ["", f"regime keys and current values ({REGIME_FILE}); record only the keys the verdict depends on:",
              *(f"- {k}: {v}" for k, v in regime.items())]
    lines += ["", f"summary: <= {SUMMARY_MAX} characters.",
              f"Body: <= {BODY_MAX_CHARS:,} characters, exactly these sections:", "", BODY_TEMPLATE]
    lines += ["", "Granularity (all must hold):", *(f"- {rule}" for rule in GRANULARITY)]
    lines += ["", "Lifecycle:", *(f"- {rule}" for rule in LIFECYCLE)]
    lines += ["", "When to write:", *(f"- {rule}" for rule in WHEN)]
    return "\n".join(lines)


def drift_report(records: list[dict[str, Any]], today: date) -> dict[str, list[dict[str, Any]]]:
    by_name = {record["file"]: record for record in records}
    shifted = [r for r in records if r["verdict"] != "superseded" and (r["drift"] or r["missing_anchors"])]
    prune = []
    for r in records:
        successor = by_name.get(r["superseded_by"] or "")
        if successor and today - date.fromisoformat(successor["recorded"]) >= timedelta(days=SUPERSEDED_PRUNE_DAYS):
            prune.append({**r, "reason": f"superseded by {successor['file']} for {SUPERSEDED_PRUNE_DAYS}+ days"})
        elif (r["confidence"] == "low" and r["drift"]
              and today - date.fromisoformat(r["verified"]) >= timedelta(days=LOW_CONFIDENCE_PRUNE_DAYS)):
            prune.append({**r, "reason": f"low confidence, regime shifted, unverified for {LOW_CONFIDENCE_PRUNE_DAYS}+ days"})
    return {"revisit": shifted, "prune": prune}


def _print_errors(errors: list[str]) -> None:
    for error in errors:
        print(f"finding catalog: skipped invalid note: {error}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    catalog = commands.add_parser("catalog", help="list current notes (default)")
    query = commands.add_parser("query", help="filter and rank notes")
    for sub in (catalog, query):
        sub.add_argument("--all", action="store_true", help="include superseded notes")
        sub.add_argument("--json", action="store_true", help="emit full records")
    query.add_argument("--subsystem", choices=SUBSYSTEMS)
    query.add_argument("--symptom", choices=sorted(SYMPTOMS))
    query.add_argument("--technique")
    query.add_argument("--verdict", choices=tuple(VERDICTS))
    query.add_argument("--text", help="rank notes by words in their title, summary and terms")
    rel = commands.add_parser("related", help="notes a report's design or results should account for")
    rel.add_argument("report", type=Path)
    commands.add_parser("contract", help="print the note schema, vocabulary and lifecycle")
    lint_parser = commands.add_parser("lint", help="validate notes; exit 1 on failure")
    lint_parser.add_argument("--path", action="append", type=Path, help="notes being written (default: changed from main)")
    commands.add_parser("hook", help="Codex Stop hook: block on lint failure")
    drift = commands.add_parser("check-drift", help="notes to revisit or prune")
    drift.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["catalog"])
    command = args.command

    try:
        if command in {"lint", "hook"}:
            if command == "hook":
                try:
                    payload = json.load(sys.stdin)
                except (json.JSONDecodeError, ValueError):
                    payload = {}
                if payload.get("stop_hook_active") is True:
                    return 0
            errors = lint(getattr(args, "path", None))
        else:
            records, errors = load_findings()
    except CatalogError as exc:
        errors, records = [str(exc)], []
        if command not in {"lint", "hook"}:
            print(f"finding catalog: {exc}", file=sys.stderr)
            return 1

    if command in {"lint", "hook"}:
        if not errors:
            return 0
        message = "Finding lint failed:\n" + "\n".join(f"- {e}" for e in "\n".join(errors).splitlines())
        message += "\nContract: python3 .agents/hooks/finding_catalog.py contract"
        if command == "hook":
            json.dump({"decision": "block", "reason": message}, sys.stdout)
            return 0
        print(message)
        return 1

    _print_errors(errors)
    if command == "contract":
        print(render_contract(records, load_regime()))
        return 0
    if command == "related":
        try:
            status, matches = related(args.report, records)
        except (CatalogError, OSError):
            return 0  # The report lint owns malformed reports.
        if matches:
            closing = status is not None and status not in OPEN_STATUSES
            print(f"Existing findings related to {args.report.name} that it does not list yet:")
            for r in matches:
                drift_note = f"; regime since changed: {drift_text(r, values=False)}" if r["drift"] else ""
                print(f"- docs/findings/{r['file']} [{r['verdict']}, {r['confidence']}{drift_note}]: {r['summary']}")
            print(
                "Update a matching note in place when this evidence re-measures its mechanism, and list "
                "the notes you created or updated in distilled_findings."
                if closing else
                "Read the ones that bear on this design before fixing arms or gates; do not rerun an "
                "ineffective finding without new discriminating evidence or its 'Revisit when' condition. "
                "List the notes you consulted in reviewed_findings."
            )
        return 0
    if command == "check-drift":
        report = drift_report(records, _today())
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        print("Revisit (regime shifted or code anchor missing):")
        print("\n".join(f"- {r['file']} [{r['verdict']}]: {drift_text(r)}" for r in report["revisit"]) or "- none")
        print("Prune candidates:")
        print("\n".join(f"- {r['file']}: {r['reason']}" for r in report["prune"]) or "- none")
        return 0

    selected = records if args.all else [r for r in records if r["verdict"] != "superseded"]
    if command == "query":
        selected = [
            r for r in selected
            if (args.subsystem is None or r["subsystem"] == args.subsystem)
            and (args.symptom is None or args.symptom in r["symptoms"])
            and (args.technique is None or args.technique in r["techniques"])
            and (args.verdict is None or r["verdict"] == args.verdict)
        ]
        if args.text:
            selected = [r for _, r in rank(selected, args.text)]
    if args.json:
        print(json.dumps(selected, ensure_ascii=False, indent=2))
    else:
        print_table(selected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
