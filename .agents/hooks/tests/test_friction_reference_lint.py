import importlib.util
import subprocess
from pathlib import Path

HOOKS = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(HOOKS))
spec = importlib.util.spec_from_file_location("friction_reference_lint", HOOKS / "friction_reference_lint.py")
lint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lint)


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_changed_and_untracked_files(tmp_path):
    git(tmp_path, "init", "-b", "main")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "Test")
    reference = ".agents/" + "friction-log/123/friction.md"
    (tmp_path / "code.py").write_text(f'old = "{reference}"\n')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "base")
    (tmp_path / "code.py").write_text(f'old = "{reference}"\nnew = "{reference}"\n')
    (tmp_path / "doc.md").write_text(f"See {reference}\n")
    record = tmp_path / reference
    record.parent.mkdir(parents=True)
    record.write_text(f"Related: {reference}\n")
    findings = lint.scan(tmp_path)
    assert len(findings) == 2
    assert any("code.py:2" in item for item in findings)
    assert any("doc.md:1" in item for item in findings)
    (tmp_path / "doc.md").unlink()
    (tmp_path / "code.py").write_text(f'old = "{reference}"\n')
    assert lint.scan(tmp_path) == []
