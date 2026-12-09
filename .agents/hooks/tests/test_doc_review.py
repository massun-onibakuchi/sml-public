import importlib.util
import subprocess
from pathlib import Path

HOOKS = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("doc_review", HOOKS / "doc_review.py")
doc_review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doc_review)


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def write(root: Path, path: str, text: str = "text\n") -> None:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)


def commit(repo: Path) -> None:
    git(repo, "add", ".")
    git(repo, "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-qm", "work")


def clone(tmp_path: Path) -> Path:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "-b", "main")
    git(upstream, "config", "receive.denyCurrentBranch", "ignore")
    write(upstream, "README.md", "one\ntwo\n")
    write(upstream, "docs/specs/a.md")
    commit(upstream)
    git(tmp_path, "clone", "-q", str(upstream), "work")
    return tmp_path / "work"


def test_reports_additions_once_per_session(tmp_path: Path) -> None:
    repo = clone(tmp_path)
    write(repo, "docs/specs/a.md", "edited by the owner before the turn\n")
    doc_review.snapshot(repo, "s")

    write(repo, "README.md", "one\ntwo\nthree\n")
    commit(repo)
    write(repo, "docs/new.md")
    write(repo, "artifacts/experiments/x/y/README.md")
    write(repo, ".agents/friction-log/README.md")

    prompt = doc_review.review(repo, "s")
    assert prompt is not None
    assert "README.md (+1 -0) (committed)" in prompt
    assert "docs/new.md (+1)" in prompt
    assert "specs/a.md" not in prompt
    assert "artifacts" not in prompt and "friction" not in prompt
    assert doc_review.review(repo, "s") is None

    doc_review.snapshot(repo, "s")
    write(repo, "docs/later.md")
    assert doc_review.review(repo, "s") is None

    doc_review.snapshot(repo, "other")
    write(repo, "docs/other.md")
    assert doc_review.review(repo, "other") is not None


def test_ignores_deletions_and_synced_upstream(tmp_path: Path) -> None:
    repo = clone(tmp_path)
    upstream = tmp_path / "upstream"
    doc_review.snapshot(repo, "s")

    write(repo, "README.md", "one\n")
    write(upstream, "docs/specs/a.md", "upstream change\n")
    commit(upstream)
    git(repo, "pull", "-q", "--no-rebase", "origin", "main")
    assert doc_review.review(repo, "s") is None


def test_needs_a_turn_snapshot(tmp_path: Path) -> None:
    repo = clone(tmp_path)
    write(repo, "docs/new.md")
    assert doc_review.review(repo, "s") is None
