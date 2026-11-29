"""CLI-level capability-boundary regressions; fixtures are parsed, never imported."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / "dependency_lint.py"


def put(root: Path, path: str, text: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    put(tmp_path, "splendor_ai/__init__.py", "")
    put(tmp_path, "splendor_ai/eat/__init__.py", 'raise RuntimeError("must not import")\n')
    put(tmp_path, "splendor_ai/eat/actor.py", "from splendor_ai.artifacts import identity\n")
    put(tmp_path, "splendor_ai/eat/model.py", "import torch\n")
    put(tmp_path, "splendor_ai/artifacts/identity.py", "import json\nfrom splendor_game import Episode\n")
    put(tmp_path, "splendor_ai/actors/published.py", "from splendor_ai.eat.actor import open_onnx_model\n")
    put(tmp_path, "splendor_ai/arena/play.py", "from splendor_ai.actors.published import open_actor\n")
    put(tmp_path, "splendor_ai/training/fit.py", "import torch\nfrom splendor_ai.eat import model\n")
    put(tmp_path, "splendor_ai/cli.py", "from splendor_ai.training import fit\n")
    return tmp_path


def run(root: Path, mode: str = "check", event: dict | None = None):
    return subprocess.run(
        [sys.executable, "-S", str(HOOK), mode, "--root", str(root)],
        capture_output=True, text=True, input=json.dumps(event or {}), timeout=10,
    )


def test_allows_downward_imports_and_does_not_execute_sources(tree: Path) -> None:
    result = run(tree)
    assert result.returncode == 0, result.stdout


def test_an_upward_import_is_a_layer_finding_even_when_lazy(tree: Path) -> None:
    put(tree, "splendor_ai/eat/actor.py", "def export():\n    from splendor_ai.training import fit\n")
    result = run(tree)
    assert result.returncode == 1
    assert "splendor_ai/eat/actor.py:2: [layer] splendor_ai.eat may not import" in result.stdout


def test_an_undeclared_package_must_declare_its_layer(tree: Path) -> None:
    put(tree, "splendor_ai/shared/tools.py", "import json\n")
    result = run(tree)
    assert result.returncode == 1
    assert "[layer] undeclared capability package: splendor_ai.shared" in result.stdout


def test_torch_free_drivers_cannot_reach_torch_through_an_allowed_package(tree: Path) -> None:
    put(tree, "splendor_ai/actors/published.py", "from splendor_ai.eat import model\n")
    result = run(tree)
    assert result.returncode == 1
    assert "[torch-free] forbidden dependency: torch" in result.stdout
    assert "via splendor_ai/actors/published.py -> splendor_ai/eat/model.py" in result.stdout


def test_a_native_capability_cannot_include_outside_its_graph(tree: Path) -> None:
    put(tree, "cppsml/src/search/tree.cpp", '#include "cppsml/dfpn/proof.hpp"\n#include "x.hpp"\n')
    put(tree, "cppsml/include/cppsml/rule/rule_policy.hpp", '#include "splendor/state.hpp"\n')
    assert run(tree).returncode == 0
    put(tree, "cppsml/src/rule/rule.cpp", '#include "cppsml/rule/rule_policy.hpp"\n\n'
        '#include "search/tree_internal.hpp"\n')
    put(tree, "cppsml/src/features/rows.cpp", '#include "cppsml/common/game.hpp"\n')
    result = run(tree)
    assert result.returncode == 1
    assert "cppsml/src/rule/rule.cpp:3: [native-layer] rule may not include" in result.stdout
    assert "[native-layer] undeclared capability: features" in result.stdout


@pytest.mark.parametrize(
    "header",
    ['"dfpn/solver_internal.hpp"', '"../dfpn/solver_internal.hpp"',
     "<dfpn/solver_internal.hpp>", "<./cppsml/eat/features.hpp>"],
)
def test_search_may_use_the_public_proof_api_but_not_solver_internals_or_features(
    tree: Path, header: str,
) -> None:
    put(tree, "cppsml/src/search/proof.cpp", f'#include "cppsml/dfpn/session.hpp"\n#include {header}\n')
    result = run(tree)
    assert result.returncode == 1
    assert result.stdout.count("[native-layer]") == 1
    assert "cppsml/src/search/proof.cpp:2:" in result.stdout


def test_literal_dynamic_imports_are_followed_and_unresolved_ones_fail(tree: Path) -> None:
    put(tree, "splendor_ai/eat/actor.py", 'import importlib\nimportlib.import_module("torch")\n')
    assert "forbidden dependency: torch" in run(tree).stdout
    put(tree, "splendor_ai/eat/actor.py", "import importlib\nname = 'x'\nimportlib.import_module(name)\n")
    result = run(tree)
    assert result.returncode == 1
    assert "cannot statically resolve dynamic import" in result.stdout


def test_hook_blocks_and_parse_errors_do_not_fail_open(tree: Path) -> None:
    put(tree, "splendor_ai/artifacts/identity.py", "import torch\n")
    blocked = run(tree, "hook")
    assert blocked.returncode == 0
    assert json.loads(blocked.stdout)["decision"] == "block"
    put(tree, "splendor_ai/artifacts/identity.py", "def incomplete(\n")
    broken = run(tree)
    assert broken.returncode == 1
    assert "splendor_ai/artifacts/identity.py" in broken.stdout


def test_hook_reentry_terminates_but_check_remains_enforced(tree: Path) -> None:
    put(tree, "splendor_ai/artifacts/identity.py", "import torch\n")
    assert run(tree, "hook", {"stop_hook_active": True}).stdout == ""
    assert run(tree).returncode == 1


def test_private_names_stay_in_their_module_except_native_entry_points(tree: Path) -> None:
    put(tree, "splendor_ai/arena/tuning.py",
        "from splendor_ai.bindings._cppsml import _run_arenas\n"
        "from splendor_ai.bindings import _cppsml\n"
        "from splendor_ai.arena.play import __all__\n")
    put(tree, "ui/search.py", "from splendor_ai.bindings._cppsml import _TurnTimer\n")
    assert run(tree).returncode == 0
    put(tree, "splendor_ai/arena/tuning.py", "from .play import (\n    run,\n    _execution,\n)\n")
    put(tree, "ui/board.py", "from splendor_ai.eat.model import _REFERENCE_SPANS\n")
    result = run(tree)
    assert result.returncode == 1
    assert "splendor_ai/arena/tuning.py:1: [private] splendor_ai.arena.play._execution" in result.stdout
    assert "ui/board.py:1: [private] splendor_ai.eat.model._REFERENCE_SPANS" in result.stdout


def test_private_attributes_of_imported_modules_are_findings(tree: Path) -> None:
    put(tree, "splendor_ai/arena/cells.py",
        "from splendor_ai.bindings import _cppsml as _native\n_native._run()\n")
    assert run(tree).returncode == 0
    put(tree, "splendor_ai/arena/cells.py",
        "import splendor_ai.eat.model as m\nfrom splendor_ai.eat import model\n"
        "import splendor_ai.arena.play\n"
        "m._SPANS\nmodel._SPANS\nsplendor_ai.arena.play._execution\n")
    result = run(tree)
    assert result.returncode == 1
    assert "cells.py:4: [private] splendor_ai.eat.model._SPANS" in result.stdout
    assert "cells.py:5: [private] splendor_ai.eat.model._SPANS" in result.stdout
    assert "cells.py:6: [private] splendor_ai.arena.play._execution" in result.stdout


def test_only_the_bindings_owner_spells_the_catalog_path(tree: Path) -> None:
    literal = '"cppsml/data/sml-standard-catalog-v1/catalog.json"'
    put(tree, "splendor_ai/bindings/__init__.py", f"STANDARD_CATALOG = {literal}\n")
    assert run(tree).returncode == 0
    put(tree, "tests/test_x.py", f"import pathlib\nCATALOG = pathlib.Path({literal})\n")
    put(tree, "web/node_modules/pkg/x.py", f"C = {literal}\n")
    result = run(tree)
    assert result.returncode == 1
    assert result.stdout.count("[catalog]") == 1
    assert "tests/test_x.py:2: [catalog]" in result.stdout


def test_native_code_has_one_sha256_and_one_json_parser(tree: Path) -> None:
    put(tree, "extern/splendor-game/include/splendor/sha256.hpp", "constexpr int k = 0x428a2f98;\n")
    put(tree, "cppsml/src/search/config.cpp", '#include "splendor/json.hpp"\n')
    assert run(tree).returncode == 0
    put(tree, "cppsml/src/training/sampling.cpp", "// round\nconst unsigned k[] = {0x428A2F98U};\n")
    put(tree, "web/engine/bindings.cpp", '#include "nlohmann/json.hpp"\n')
    put(tree, "scripts/tool/main.cpp", "class JsonCursor {};\n")
    result = run(tree)
    assert result.returncode == 1
    assert "cppsml/src/training/sampling.cpp:2: [native-sha256]" in result.stdout
    assert "web/engine/bindings.cpp:1: [native-json]" in result.stdout
    assert "scripts/tool/main.cpp:1: [native-json]" in result.stdout
