import subprocess
from pathlib import Path

import pytest

from spec_review_on_commit import _is_commit_command, _review


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m 'update spec'",
        "rtk git commit -m 'update spec'",
        "rtk proxy git commit -m 'update spec'",
        "echo ready && rtk git commit -m 'update spec'",
        "rtk git add docs/specs/x.md && rtk git commit -m 'update spec'",
    ],
)
def test_is_commit_command_recognizes_supported_forms(command: str) -> None:
    assert _is_commit_command({"tool_input": {"command": command}})


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "rtk git status",
        "echo 'rtk git commit -m update spec'",
    ],
)
def test_is_commit_command_ignores_non_commit_commands(command: str) -> None:
    assert not _is_commit_command({"tool_input": {"command": command}})


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("docs/specs/example.md", True),
        ("docs/remote-compute.md", True),
        ("docs/other.md", False),
    ],
)
def test_review_scope(tmp_path: Path, path: str, expected: bool) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("commit", "--allow-empty", "-m", "initial")
    before = git("rev-parse", "HEAD")
    document = tmp_path / path
    document.parent.mkdir(parents=True, exist_ok=True)
    document.write_text("# Documentation\n", encoding="utf-8")
    git("add", path)
    git("commit", "-m", "update documentation")

    prompt = _review(tmp_path, before, "")
    assert (prompt is not None) is expected
    if prompt:
        assert "docs/remote-compute.md" in prompt
        assert "docs/specs/*.md" in prompt
