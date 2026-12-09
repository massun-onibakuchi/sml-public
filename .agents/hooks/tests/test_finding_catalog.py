import json
from pathlib import Path

import finding_catalog
from report_metadata import CatalogError, validate_reports

BODY = """
# Wider trunk: no net gain

## Change
256 -> 384 wide.

## Measurement
- Workload: 5.2M rows, two seeds
- Hardware: L4, FP32
- Result: +4.1 RawElo, -8.5 NetGPU
- Command: `python -m splendor_ai fit-arm`

## Mechanism
Capacity fits training rows, not held-out ones.

## Revisit when
- A larger window.

## Source
PR #1117.
"""


def note(directory: Path, name: str, **fields: object) -> Path:
    metadata = {
        "verdict": "ineffective",
        "confidence": "high",
        "subsystem": name.split("-")[0],
        "symptoms": ["overfitting"],
        "techniques": ["width-scaling"],
        "regime": {"optimizer": "adamw"},
        "recorded": "2026-12-03",
        "verified": "2026-12-03",
        "commit": "bafcb58609",
        "supersedes": [],
        "superseded_by": None,
        "summary": "Wider trunk overfits.",
        "code_anchors": [],
        **fields,
    }
    lines = ["---", *(f"{key}: {json.dumps(value)}" for key, value in metadata.items()), "---"]
    path = directory / name
    path.write_text("\n".join(lines) + BODY)
    return path


def findings(tmp_path: Path, regime: dict[str, str]) -> Path:
    directory = tmp_path / "docs" / "findings"
    directory.mkdir(parents=True)
    (directory / "regime.json").write_text(json.dumps(regime))
    return directory


def test_regime_drift_is_derived_and_superseded_notes_leave_the_default_view(tmp_path: Path) -> None:
    directory = findings(tmp_path, {"optimizer": "muon", "model": "eat-256x6"})
    note(
        directory,
        "teacher-score-margin.md",
        verdict="ineffective",
        symptoms=["proxy-mismatch"],
        techniques=["margin-value-target"],
        summary="Predicting the size of a win hurt win-share loss.",
    )
    note(directory, "architecture-width-384x6.md", supersedes=["architecture-width-320x6.md"])
    note(
        directory,
        "architecture-width-320x6.md",
        verdict="superseded",
        superseded_by="architecture-width-384x6.md",
        regime={"model": "eat-256x6"},
    )

    records, errors = finding_catalog.load_findings(directory, tmp_path)
    assert errors == []
    by_name = {record["file"]: record for record in records}
    assert by_name["architecture-width-384x6.md"]["drift"] == {
        "optimizer": {"recorded": "adamw", "current": "muon"}
    }
    assert by_name["architecture-width-320x6.md"]["drift"] == {}
    assert finding_catalog.lint([], directory, tmp_path) == []

    report = tmp_path / "2026-12-08-wider.md"
    report.write_text('---\nquestion: "Does a wider trunk overfit?"\ntags: ["width"]\n---\n# Wider trunk\n')
    _, related = finding_catalog.related(report, records)
    assert [record["file"] for record in related] == ["architecture-width-384x6.md"]
    report.write_text(
        '---\nquestion: "Does a wider trunk overfit?"\n'
        'reviewed_findings: ["architecture-width-384x6.md"]\n---\n# Wider trunk\n'
    )
    assert finding_catalog.related(report, records)[1] == []


def test_lint_rejects_one_sided_supersession_and_mixed_verdicts(tmp_path: Path) -> None:
    directory = findings(tmp_path, {"optimizer": "adamw"})
    note(directory, "training-new.md", supersedes=["training-old.md"])
    note(directory, "training-old.md")
    note(directory, "training-mixed.md", verdict="mixed")
    note(directory, "training-listed.md", verdict=["effective"], symptoms=[["overfitting"]])

    errors = "\n".join(finding_catalog.lint([], directory, tmp_path))
    assert "training-new.md: supersedes training-old.md, whose superseded_by must be 'training-new.md'" in errors
    assert "training-mixed.md: verdict must be one of" in errors
    # Malformed values are lint findings, never a crash of the Stop hook.
    assert "training-listed.md: verdict must be one of" in errors
    assert "training-listed.md: symptoms entries must be strings" in errors


def test_size_budget_cannot_be_met_by_lengthening_lines(tmp_path: Path) -> None:
    directory = findings(tmp_path, {"optimizer": "adamw"})
    note(directory, "training-short.md")
    stuffed = note(directory, "training-stuffed.md")
    # Same section layout and line count as a valid note, but every Mechanism line is very long.
    text = stuffed.read_text().replace(
        "Capacity fits training rows, not held-out ones.",
        "\n".join("Capacity fits training rows, not held-out ones. " * 40 for _ in range(4)),
    )
    stuffed.write_text(text)

    errors = "\n".join(finding_catalog.lint([], directory, tmp_path))
    assert "training-stuffed.md: body has" in errors and "characters" in errors
    assert "training-short.md" not in errors


def test_reports_name_existing_findings_and_close_with_a_distilled_list(tmp_path: Path) -> None:
    directory = findings(tmp_path, {"optimizer": "adamw"})
    note(directory, "training-warm-start.md")
    reports = tmp_path / "docs" / "reports"
    reports.mkdir()

    def report(status: str, distilled: object, reviewed: object = ()) -> Path:
        path = reports / "2026-12-08-study.md"
        path.write_text(
            "---\n"
            'kind: "experiment"\n'
            f"status: {json.dumps(status)}\n"
            'question: "Q?"\n'
            'hypothesis: "H."\n'
            f'outcome: {json.dumps("none" if status == "planned" else "supports")}\n'
            'conclusion: "C."\n'
            f"reviewed_findings: {json.dumps(list(reviewed))}\n"
            f"distilled_findings: {json.dumps(distilled)}\n"
            'scope: "S."\n'
            'tags: ["eat"]\n'
            "---\n"
        )
        return path

    validate_reports([report("planned", None, ["training-warm-start.md"])], directory)
    validate_reports([report("completed", ["training-warm-start.md"])], directory)
    for status, distilled, message in (
        ("completed", None, "must list the docs/findings notes"),
        ("planned", [], "must keep distilled_findings=null"),
        ("completed", ["training-gone.md"], "names missing finding 'training-gone.md'"),
    ):
        try:
            validate_reports([report(status, distilled)], directory)
        except CatalogError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"{message!r} was accepted")
