import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from ci_scope import changed_paths, scope


class ScopeTest(unittest.TestCase):
    def test_routes(self):
        cases = [
            (["README.md", "cppsml/README.md"], (False, False, False)),
            ([".agents/skills/example/agents/openai.yaml", ".codex/config.toml"], (False, False, False)),
            (["splendor_ai/train.py", "tests/test_train.py"], (False, True, False)),
            (["cppsml/src/search.cpp"], (True, True, True)),
            (["splendor_ai/bindings/_cppsml.pyx"], (True, True, True)),
            (["uv.lock"], (True, True, True)),
            (["pyproject.toml", "setup.py", "MANIFEST.in"], (True, True, True)),
            ([".github/workflows/native-tests.yml"], (True, True, True)),
            ([".github/scripts/ci_scope.py"], (True, True, True)),
            (["README.md", "cppsml/CMakeLists.txt"], (True, True, True)),
            ([".omp/config.yml", "scripts/colab/runner.py"], (False, True, False)),
            (["unknown.json", ".gitattributes", ".gitignore"], (True, True, True)),
        ]
        for paths, expected in cases:
            with self.subTest(paths=paths):
                self.assertEqual(tuple(scope(paths).values()), expected)

    def test_manual_and_new_branch_are_full(self):
        self.assertIsNone(changed_paths({}, "workflow_dispatch"))
        self.assertIsNone(changed_paths({"before": "0" * 40}, "push"))

    def test_main_code_then_docs_push_preserves_running_checks(self):
        # Each push routes only its own delta: A needs heavy checks, B does not.
        # Workflow concurrency must therefore preserve A when B arrives.
        self.assertTrue(all(scope(["cppsml/src/search.cpp"]).values()))
        self.assertFalse(any(scope(["README.md"]).values()))
        workflows = Path(__file__).resolve().parents[1] / "workflows"
        for filename in ("native-tests.yml", "cpp-lint.yml"):
            with self.subTest(workflow=filename):
                workflow = (workflows / filename).read_text()
                setting = next(line.strip() for line in workflow.splitlines()
                               if line.strip().startswith("cancel-in-progress:"))
                self.assertEqual(setting, "cancel-in-progress: ${{ github.event_name == 'pull_request' }}")
                # A third push must not replace a pending code push either.
                group = next(line.strip() for line in workflow.splitlines()
                             if line.strip().startswith("group:"))
                self.assertIn("github.event_name != 'pull_request' && github.run_id || 'automatic'", group)

    def test_git_diff_includes_deleted_and_renamed_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                def git(*args):
                    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode().strip()
                git("init")
                git("config", "user.email", "test@example.com")
                git("config", "user.name", "Test")
                Path("old.py").write_text("pass\n")
                Path("deleted.cpp").write_text("int a;\n")
                git("add", ".")
                git("commit", "-m", "base")
                base = git("rev-parse", "HEAD")
                Path("old.py").rename("guide.md")
                Path("deleted.cpp").unlink()
                git("add", "-A")
                git("commit", "-m", "chore: rename and delete runtime files")
                head = git("rev-parse", "HEAD")
                for event, name in [({"before": base, "after": head}, "push"),
                                    ({"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}, "pull_request")]:
                    self.assertEqual(set(changed_paths(event, name)), {"old.py", "guide.md", "deleted.cpp"})
                    self.assertTrue(all(scope(changed_paths(event, name)).values()))
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
