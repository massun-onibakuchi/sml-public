from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HOOK = ROOT / ".agents/hooks/research_report_link_lint.py"
SPEC = importlib.util.spec_from_file_location("research_report_link_lint", HOOK)
assert SPEC is not None and SPEC.loader is not None
lint = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lint
SPEC.loader.exec_module(lint)


def test_spec_prose_flags_absolute_and_relative_links() -> None:
    text = (
        "# Spec\n\n"
        "See [recipe](docs/research/example.md) for background.\n\n"
        "Also [audit](../reports/2026-01-01-audit.md).\n"
    )
    findings = lint.scan_text("docs/specs/example.md", text)
    assert [f.line for f in findings] == [3, 5]


@pytest.mark.parametrize(
    "path", ["README.md", "docs/guide.md", "docs/specs/example.md"]
)
def test_prose_ignores_fenced_code_blocks(path: str) -> None:
    text = "# Guide\n\n```md\ndocs/reports/2026-01-01-example.md\n```\n"
    assert lint.scan_text(path, text) == []


@pytest.mark.parametrize("path", [
    "docs/remote-compute.md",
    "docs/specs/example.md",
    "docs/specs/nested/example.md",
    "docs/specs/contract.txt",
])
def test_prose_scope_flags_report_links(path: str) -> None:
    findings = lint.scan_text(path, "# Guide\n\nSee [audit](docs/reports/audit.md).\n")
    assert [(f.path, f.line) for f in findings] == [(path, 3)]


@pytest.mark.parametrize("target", [
    "reports/audit.md",
    "./reports/audit.md#results",
    "research/experiment.md",
    "./research/experiment.md",
    "../docs/reports/audit.md",
])
def test_root_document_flags_relative_links(target: str) -> None:
    findings = lint.scan_text("docs/guide.md", f"See [evidence]({target}).\n")
    assert [(f.path, f.line) for f in findings] == [("docs/guide.md", 1)]


def test_root_document_flags_reference_style_link() -> None:
    text = "See [audit].\n\n[audit]: reports/audit.md\n"
    assert [f.line for f in lint.scan_text("docs/guide.md", text)] == [3]


@pytest.mark.parametrize("target", [
    "./reports/",
    "specs/../%72eports/timing.csv#results",
    "https://github.com/massun-onibakuchi/sml/blob/main/docs/reports/timing.md",
    "https://raw.githubusercontent.com/massun-onibakuchi/sml/main/docs/reports/timing.md",
])
def test_remote_compute_rejects_report_destinations(target: str) -> None:
    text = f"[measurements]: {target}\n[contract](specs/model-training.md)\n"
    assert [f.line for f in lint.scan_text("docs/remote-compute.md", text)] == [1]


def test_other_markdown_is_not_prose_scope() -> None:
    assert lint.scan_text("docs/guides/example.md", "See docs/reports/audit.md.\n") == []


@pytest.mark.parametrize("path", ["README.md", "web/README.md", "artifacts/run/README.md"])
def test_readme_flags_research_and_report_links(tmp_path: Path, path: str) -> None:
    readme = tmp_path / path
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text("See docs/reports/audit.md.\n")
    assert [f.line for f in lint.scan_paths(tmp_path, [readme])] == [1]


@pytest.mark.parametrize(("path", "target"), [
    ("docs/reports/README.md", "audit.md"),
    ("docs/research/README.md", "./experiment.md#results"),
    ("docs/guides/README.md", "../research/experiment.md"),
    ("README.md", "/docs/reports/audit.md"),
    ("README.md", "docs/%72eports/audit.md"),
])
def test_readme_resolves_relative_artifact_links(path: str, target: str) -> None:
    assert [f.line for f in lint.scan_text(path, f"[audit]: {target}\n")] == [1]


@pytest.mark.parametrize("path", ["README.md", "script.py"])
def test_web_links_are_allowed(path: str) -> None:
    text = (
        "# https://example.com/docs/reports/audit.md\n"
        "# docs/reports/audit.md\n"
    )
    assert [finding.line for finding in lint.scan_text(path, text)] == [2]


def test_readme_allows_unrelated_relative_link() -> None:
    assert lint.scan_text("web/README.md", "[guide](guide.md)\n") == []


def test_relative_link_requires_the_research_or_report_directory() -> None:
    assert lint.scan_text("docs/guide.md", "See [audit](assets/reports/audit.md).\n") == []
    assert lint.scan_text("docs/specs/example.md", "See [audit](reports/audit.md).\n") == []


def test_code_flags_python_hash_comments_but_not_bare_directory_literals() -> None:
    text = (
        "REPORT_DIR = 'docs/reports'\n"
        "# see docs/reports/2026-01-01-example.md for background\n"
        "x = 1  # docs/research/example.md\n"
    )
    findings = lint.scan_code("scripts/example.py", text)
    assert [f.line for f in findings] == [2, 3]


def test_code_flags_python_docstrings() -> None:
    text = '"""Design authority: docs/reports/2026-01-01-example.md."""\nX = 1\n'
    assert [f.line for f in lint.scan_code("scripts/example.py", text)] == [1]


def test_code_flags_c_family_line_and_block_comments() -> None:
    text = (
        "// see docs/research/example-line.md\n"
        "/* see docs/research/example-block.md */\n"
        "int x = 1;\n"
    )
    assert [f.line for f in lint.scan_code("src/example.hpp", text)] == [1, 2]


def test_code_ignores_comment_markers_embedded_in_a_string_literal() -> None:
    text = (
        'text = "# see docs/reports/2026-01-01-example.md for background"\n'
        'other = "x = 1  // docs/research/example.md"\n'
    )
    assert lint.scan_code("scripts/example.py", text) == []
    assert lint.scan_code("src/example.hpp", text) == []


def test_code_ignores_non_comment_occurrences() -> None:
    text = 'PATH = "docs/research/example.md"\n'
    assert lint.scan_code("scripts/example.py", text) == []


def test_research_report_and_artifacts_paths_are_excluded_from_scope() -> None:
    assert lint.in_scope("docs/research/example.md") is False
    assert lint.in_scope("docs/reports/2026-01-01-example.md") is False
    assert lint.in_scope("artifacts/experiments/foo/scripts/protocol.py") is False
    assert lint.in_scope("scripts/example.py") is True


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "a@b.c")
    _git(root, "config", "user.name", "a")
    (root / "docs/specs").mkdir(parents=True)
    (root / "docs/specs/example.md").write_text("# Example\n\nClean.\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def test_stop_check_rejects_artifact_destinations_only_in_remote_compute(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(repo)
    guide = repo / "docs/remote-compute.md"
    guide.write_text(
        "[script](../artifacts/study/run.py)\n"
        "See [results].\n\n"
        "[results]: /%61rtifacts/study/results.json#summary\n"
        "[core](../splendor_ai/artifacts/envelope.py)\n"
        "[website](https://example.com/artifacts/study)\n"
        "```md\n[example](../artifacts/study/run.py)\n```\n"
    )
    (repo / "docs/other.md").write_text("[script](../artifacts/study/run.py)\n")

    assert lint.main([]) == 1
    output = capsys.readouterr().out
    assert "Do not link to artifacts/ from docs/remote-compute.md" in output
    assert [line for line in output.splitlines() if line.startswith("- ")] == [
        "- docs/remote-compute.md:1 [script](../artifacts/study/run.py)",
        "- docs/remote-compute.md:4 [results]: /%61rtifacts/study/results.json#summary",
    ]

    guide.write_text("See [Compute](#choose-a-host).\n")
    assert lint.main([]) == 0


def test_scan_diff_is_silent_with_no_new_links(repo: Path) -> None:
    assert lint.scan_diff(repo) == []


def test_scan_diff_flags_only_the_added_line_on_a_feature_branch(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "feature")
    spec = repo / "docs/specs/example.md"
    spec.write_text(spec.read_text() + "\nSee [bad](docs/reports/2026-05-05-bad.md).\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "add violation")

    findings = lint.scan_diff(repo)
    assert len(findings) == 1
    assert findings[0].path == "docs/specs/example.md"


def test_scan_diff_ignores_docs_research_and_reports_self_references(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "docs/research").mkdir()
    (repo / "docs/research/note.md").write_text(
        "See docs/reports/2026-05-05-bad.md for more.\n"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "add research note")

    assert lint.scan_diff(repo) == []


@pytest.mark.parametrize("state", ["untracked", "staged", "committed"])
def test_scan_diff_flags_root_prose_at_each_edit_stage(repo: Path, state: str) -> None:
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "docs/guide.md").write_text("See [audit](reports/audit.md).\n")
    if state != "untracked":
        _git(repo, "add", "-A")
    if state == "committed":
        _git(repo, "commit", "-q", "-m", "add violation")
    findings = lint.scan_diff(repo)
    assert [(f.path, f.line) for f in findings] == [("docs/guide.md", 1)]


def test_scan_diff_does_not_reject_unchanged_prose_links(repo: Path) -> None:
    guide = repo / "docs/guide.md"
    guide.write_text("# Guide\n\nSee [audit](reports/audit.md).\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "existing reference")
    _git(repo, "checkout", "-q", "-b", "feature")
    guide.write_text(guide.read_text() + "\nNew self-contained rationale.\n")
    assert lint.scan_diff(repo) == []
