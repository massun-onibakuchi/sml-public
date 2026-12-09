#!/usr/bin/env python3
"""Lint Python imports, native includes, public APIs without a product caller and per-element
bridge conversions, without loading code. This checks source boundaries, not runtime isolation."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
from collections import Counter, deque
from functools import cache
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

# Allowed imports beyond self. cli and __main__ compose all capabilities; the root imports none.
PACKAGES: dict[str, tuple[str, ...]] = {
    "artifacts": (),
    "bindings": (),
    "eat": ("artifacts", "bindings"),
    "nnue": ("artifacts", "bindings"),
    "actors": ("artifacts", "bindings", "eat", "nnue"),
    "policies": ("actors", "artifacts", "bindings"),
    "starts": ("artifacts", "bindings", "policies"),
    "sources": ("actors", "artifacts", "bindings", "policies", "starts"),
    "arena": ("actors", "artifacts", "bindings", "policies", "starts"),
    "preparation": ("artifacts", "bindings", "eat", "nnue", "sources"),
    "training": ("artifacts", "bindings", "eat", "nnue", "preparation", "sources"),
    "ppo": ("actors", "arena", "artifacts", "bindings", "eat", "policies", "training"),
    "loop": (
        "actors", "arena", "artifacts", "bindings", "policies", "preparation",
        "sources", "starts", "training",
    ),
}
_COMPOSITION_ROOTS = {"cli", "__main__"}
# These checkout trees consume the installed product, never the reverse.
_OUTER_TREES = {"ui", "web", "scripts", "tests", "artifacts"}
# Published-actor consumers, offline preparation, rollout collection and lightweight contracts
# must stay transitively training-free.
TORCH_FREE = (
    "splendor_ai/artifacts",
    "splendor_ai/bindings",
    "splendor_ai/policies",
    "splendor_ai/starts",
    "splendor_ai/sources",
    "splendor_ai/arena",
    "splendor_ai/actors",
    "splendor_ai/preparation",
    "splendor_ai/eat/layout.py",
    "splendor_ai/eat/config.py",
    "splendor_ai/eat/actor.py",
    "splendor_ai/eat/features.py",
    "splendor_ai/nnue/actor.py",
    "splendor_ai/nnue/config.py",
    "splendor_ai/training/contracts.py",
    "splendor_ai/training/window/cadence.py",
    "splendor_ai/training/window/currency.py",
    "splendor_ai/training/window/metrics.py",
    "splendor_ai/training/window/plan.py",
    "splendor_ai/ppo/game_stages.py",
    "splendor_ai/ppo/rollout.py",
    "splendor_ai/ppo/value_targets.py",
    "splendor_ai/loop/elo.py",
    "splendor_ai/loop/records.py",
)
TRAINING_STACK = ("torch", "lightning", "pytorch_lightning")

# Prepared caches and EAT evidence windows feed one update engine as separate row sources
# (docs/specs/experiment-system.md#architecture): the evidence side never reads the prepared-cache
# path, and only composition roots reach into the evidence side.
EVIDENCE_WINDOW = ("splendor_ai.preparation.evidence", "splendor_ai.training.window")
PREPARED_CACHE = (
    *(f"splendor_ai.preparation.{name}" for name in (
        "cache", "composition", "features", "policy_targets", "sampling", "split")),
    *(f"splendor_ai.training.{name}" for name in (
        "data", "evaluation", "fit", "learner", "reference_entropy", "row_metrics", "value_means")),
)

# Public functions and classes need a product caller; tests alone do not keep one (AGENTS.md:
# no test-only helpers on a public API). `path:name` entries are reviewed exceptions.
PUBLIC_API_EXEMPT: set[str] = set()
_PRODUCT_TREES = ("splendor_ai", "scripts", "ui", "artifacts")

# Allowed includes beyond self; engine and vendored headers are always available.
NATIVE_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "common": (),
    "policy": ("common",),
    "rule": ("common",),
    "dfpn": ("common",),
    "search": ("common", "dfpn"),
    "eat": ("common", "policy"),
    "nnue": ("common",),
    "inference": ("common", "eat", "policy"),
    "actor": ("common", "inference", "nnue", "policy"),
    "play": ("actor", "common", "search"),
    "episode": ("actor", "common", "policy", "rule", "search"),
    "arena": ("actor", "common", "eat", "policy", "rule", "search"),
    "training": ("common", "search"),
    "arrow": ("actor", "common", "eat", "episode", "nnue"),
    "bindings": (
        "actor", "arena", "arrow", "common", "eat", "episode", "inference", "nnue", "play",
        "policy", "rule", "search", "training",
    ),
}
# Browser-facing `turn.{hpp,cpp}` (`cppsml_play`) must remain actor-free.
_NATIVE_FILE_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "cppsml/include/cppsml/play/turn.hpp": ("common", "search"),
    "cppsml/src/play/turn.cpp": ("common", "search"),
}
_CMAKE_TARGET_CAPABILITY: dict[str, tuple[str, tuple[str, ...] | None]] = {
    "cppsml_common": ("common", None),
    "cppsml_policy": ("policy", None),
    "cppsml_rules": ("rule", None),
    "cppsml_dfpn": ("dfpn", None),
    "cppsml_search": ("search", None),
    "cppsml_eat": ("eat", None),
    "cppsml_nnue": ("nnue", None),
    "cppsml_onnx": ("inference", None),
    "cppsml_actor": ("actor", None),
    "cppsml_play": ("play", ("common", "search")),
    "cppsml_play_actor": ("play", None),
    "cppsml_episode": ("episode", None),
    "cppsml_arena": ("arena", None),
    "cppsml_training": ("training", None),
    "cppsml_arrow": ("arrow", None),
    "cppsml_bindings": ("bindings", None),
}
_CMAKE_VENDORED_TARGETS = frozenset({"cppsml_nanoarrow"})
_NATIVE_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"]+)[>"]', re.MULTILINE)
_CYTHON_EXTERN = re.compile(r'^[ \t]*cdef[ \t]+extern[ \t]+from[ \t]+"([^"]+)"', re.MULTILINE)
_CMAKE_ADD_LIBRARY = re.compile(r"\badd_library\(\s*(cppsml_\w+)\b")
_CMAKE_LINK_LIBRARIES = re.compile(r"\btarget_link_libraries\(\s*(cppsml_\w+)\b([^)]*)\)", re.DOTALL)


def _matches(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == prefix or module.startswith(prefix + ".") for prefix in prefixes)


def _package(root: Path, path: Path) -> list[str]:
    return list(path.relative_to(root).parent.parts)


def _absolute(root: Path, path: Path, module: str, level: int) -> str:
    if not level:
        return module
    package = _package(root, path)
    if level > len(package):
        raise ValueError(f"relative import leaves package: {path.relative_to(root)}")
    return ".".join([*package[: len(package) - level + 1], *filter(None, module.split("."))])


def _imports(
    root: Path, path: Path, tree: ast.AST, *, require_resolved: bool,
) -> list[tuple[int, str]]:
    edges = []
    loaders = {"__import__"}
    importlib_names = {"importlib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                edges.append((node.lineno, alias.name))
                if alias.name == "importlib":
                    importlib_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and not require_resolved:
                continue
            module = _absolute(root, path, node.module or "", node.level)
            edges.append((node.lineno, module))
            for alias in node.names:
                if alias.name != "*":
                    edges.append((node.lineno, module + "." + alias.name))
                if module == "importlib" and alias.name == "import_module":
                    loaders.add(alias.asname or alias.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        loader = isinstance(func, ast.Name) and func.id in loaders
        loader |= (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in importlib_names
            and func.attr == "import_module"
        )
        if not loader:
            continue
        name_arg = (
            node.args[0]
            if node.args
            else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
        )
        if not isinstance(name_arg, ast.Constant) or not isinstance(name_arg.value, str):
            if not require_resolved:
                continue
            raise ValueError(
                f"{path.relative_to(root)}:{node.lineno}: cannot statically resolve dynamic import"
            )
        name = name_arg.value
        if name.startswith("."):
            if not require_resolved:
                continue
            raise ValueError(
                f"{path.relative_to(root)}:{node.lineno}: unresolved relative dynamic import"
            )
        edges.append((node.lineno, name))
    return edges


def _capability(root: Path, path: Path) -> str:
    parts = path.relative_to(root / "splendor_ai").parts
    if len(parts) > 1:
        return parts[0]
    return "" if parts[0] == "__init__.py" else Path(parts[0]).stem


def _layer_findings(root: Path, path: Path, edges: list[tuple[int, str]]) -> list[str]:
    own = _capability(root, path)
    location = path.relative_to(root)
    if own and own not in PACKAGES and own not in _COMPOSITION_ROOTS:
        return [f"{location}:1: [layer] undeclared capability package: splendor_ai.{own}"]
    allowed = {own, *PACKAGES.get(own, ())}
    findings = []
    for line, module in edges:
        parts = module.split(".")
        if parts[0] in _OUTER_TREES:
            findings.append(f"{location}:{line}: [layer] product code may not import {module}")
        if (own in _COMPOSITION_ROOTS or parts[0] != "splendor_ai"
                or len(parts) < 2 or parts[1] in allowed):
            continue
        findings.append(
            f"{location}:{line}: [layer] splendor_ai.{own or '__init__'} may not import "
            f"{module}"
        )
    return findings


def _row_source_findings(root: Path, path: Path, edges: list[tuple[int, str]]) -> list[str]:
    if _capability(root, path) in _COMPOSITION_ROOTS:
        return []
    location = path.relative_to(root)
    module = ".".join(location.with_suffix("").parts).removesuffix(".__init__")
    forbidden = PREPARED_CACHE if _matches(module, EVIDENCE_WINDOW) else EVIDENCE_WINDOW
    return [
        f"{location}:{line}: [row-source] {module} may not import {prefix}"
        for line, target in edges
        for prefix in forbidden
        if _matches(target, (prefix,))
    ]


def _module_cycle(root: Path, modules: dict[Path, list[tuple[int, str]]]) -> list[str]:
    """Exclude implicit parent initialization from the import graph."""
    graph = {
        ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__"):
        {module for _, module in edges}
        for path, edges in modules.items()
    }
    try:
        TopologicalSorter({
            name: sorted((edges & graph.keys()) - {name}) for name, edges in graph.items()
        }).prepare()
    except CycleError as error:
        # Reverse graphlib's order for importer -> importee.
        return ["[module-cycle] " + " -> ".join(reversed(error.args[1]))]
    return []


_CATALOG_TREES = ("splendor_ai", "ui", "tests", "web", "scripts")
_PYTHON_TREES = (*_CATALOG_TREES, ".agents", ".github", "artifacts", "cppsml", "examples")
_PRIVATE_TREES = ("splendor_ai", "ui")
_CATALOG_SUFFIX = "sml-standard-catalog-v1/catalog.json"
CATALOG_PATH_EXEMPT = {
    "splendor_ai/bindings/__init__.py",
    "scripts/kaggle/python_entry.py",  # Remote kernel source tree.
}
_SKIPPED_PARTS = frozenset({"node_modules", "build", "dist", "target", ".venv", "venv", "__pycache__"})


_NATIVE_MODULE = "splendor_ai.bindings._cppsml"


def _private_name(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _is_module(root: Path, module: str) -> bool:
    parts = module.split(".")
    return root.joinpath(*parts).with_suffix(".py").is_file() or root.joinpath(
        *parts, "__init__.py"
    ).is_file()


def _private_findings(root: Path, path: Path, tree: ast.AST, location: str) -> list[str]:
    findings = []
    modules: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "splendor_ai":
                    if alias.asname:
                        modules[alias.asname] = alias.name
                    else:
                        modules["splendor_ai"] = "splendor_ai"
        elif isinstance(node, ast.ImportFrom):
            module = _absolute(root, path, node.module or "", node.level)
            if module != "splendor_ai" and not module.startswith("splendor_ai."):
                continue
            for alias in node.names:
                target = f"{module}.{alias.name}"
                if target == _NATIVE_MODULE or _is_module(root, target):
                    modules[alias.asname or alias.name] = target
                if _private_name(alias.name) and module != _NATIVE_MODULE and target != _NATIVE_MODULE:
                    findings.append(
                        f"{location}:{node.lineno}: [private] {target} is private to its module"
                    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or not _private_name(node.attr):
            continue
        base = _dotted(node.value)
        if base is None:
            continue
        head, _, rest = base.partition(".")
        if head not in modules:
            continue
        module = modules[head] + (f".{rest}" if rest else "")
        if module != _NATIVE_MODULE and _is_module(root, module):
            findings.append(
                f"{location}:{node.lineno}: [private] {module}.{node.attr} is private to its module"
            )
    return findings


def _source_findings(root: Path, path: Path, tree: ast.AST) -> list[str]:
    location = path.relative_to(root).as_posix()
    findings = [
        f"{location}:{node.lineno}: [catalog] use splendor_ai.bindings.STANDARD_CATALOG"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.endswith(_CATALOG_SUFFIX)
        and location not in CATALOG_PATH_EXEMPT
    ]
    if location.split("/", 1)[0] in _PRIVATE_TREES:
        findings.extend(_private_findings(root, path, tree, location))
    return findings


_PANDAS_REMEDY = "use Polars or PyArrow instead"
_REQUIREMENT_NAME = re.compile(r"\s*([A-Za-z0-9_.-]+)")


def _pandas_metadata_findings(root: Path) -> list[str]:
    findings = []
    manifest = root / "pyproject.toml"
    if manifest.is_file():
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        project = data.get("project", {})
        sections = {
            "build-system.requires": data.get("build-system", {}).get("requires", []),
            "project.dependencies": project.get("dependencies", []),
            **{f"project.optional-dependencies.{key}": value
               for key, value in project.get("optional-dependencies", {}).items()},
            **{f"dependency-groups.{key}": value
               for key, value in data.get("dependency-groups", {}).items()},
        }
        for section, requirements in sections.items():
            for requirement in requirements:
                # Dependency groups may also contain {include-group = "..."} entries.
                match = _REQUIREMENT_NAME.match(requirement) if isinstance(requirement, str) else None
                if match and match[1].lower() == "pandas":
                    findings.append(f"pyproject.toml: {section}: [pandas] {requirement}; {_PANDAS_REMEDY}")

    lock = root / "uv.lock"
    if lock.is_file():
        data = tomllib.loads(lock.read_text(encoding="utf-8"))
        if any(package["name"].lower() == "pandas" for package in data.get("package", [])):
            findings.append(f"uv.lock: [pandas] pandas is in the resolved dependencies; {_PANDAS_REMEDY}")
    return findings


def _check_header_boundary(
    location: str, text: str, own: str, allowed: set[str], pattern: re.Pattern[str]
) -> list[str]:
    findings = []
    for match in pattern.finditer(text):
        header = match.group(1)
        parts = Path(header).parts
        if ".." in parts:
            reason = f"parent-relative include: {header}"
        elif len(parts) > 1 and parts[0] in NATIVE_CAPABILITIES and parts[0] != own:
            reason = f"{own} may not include a private header of {parts[0]}: {header}"
        elif len(parts) > 2 and parts[0] == "cppsml" and parts[1] not in allowed:
            reason = f"{own} may not include {header}"
        else:
            continue
        line = text.count("\n", 0, match.start()) + 1
        findings.append(f"{location}:{line}: [native-layer] {reason}")
    return findings


def _cmake_link_findings(root: Path) -> list[str]:
    cmake = root / "cppsml/CMakeLists.txt"
    if not cmake.is_file():
        return []
    raw_lines = cmake.read_text(errors="replace").splitlines()
    stripped_lines = []
    for raw in raw_lines:
        if raw.lstrip().startswith("enable_testing("):
            break
        stripped_lines.append(raw.split("#", 1)[0])
    product_cmake = "\n".join(stripped_lines)
    findings = []
    for match in _CMAKE_ADD_LIBRARY.finditer(product_cmake):
        target = match.group(1)
        if target not in _CMAKE_TARGET_CAPABILITY and target not in _CMAKE_VENDORED_TARGETS:
            line = product_cmake.count("\n", 0, match.start()) + 1
            findings.append(
                f"cppsml/CMakeLists.txt:{line}: [native-layer] undeclared CMake library: {target}"
            )
    for match in _CMAKE_LINK_LIBRARIES.finditer(product_cmake):
        target = match.group(1)
        if target in _CMAKE_VENDORED_TARGETS or target not in _CMAKE_TARGET_CAPABILITY:
            continue
        own, override = _CMAKE_TARGET_CAPABILITY[target]
        allowed = {own, *(NATIVE_CAPABILITIES[own] if override is None else override)}
        line = product_cmake.count("\n", 0, match.start()) + 1
        for token in match.group(2).split():
            if not token.startswith("cppsml_") or token in _CMAKE_VENDORED_TARGETS:
                continue
            if token not in _CMAKE_TARGET_CAPABILITY:
                findings.append(
                    f"cppsml/CMakeLists.txt:{line}: [native-layer] {target} may not link {token}"
                )
            elif _CMAKE_TARGET_CAPABILITY[token][0] not in allowed:
                findings.append(
                    f"cppsml/CMakeLists.txt:{line}: [native-layer] {target} may not link {token}"
                )
    return findings


def _native_findings(root: Path) -> list[str]:
    findings = []
    for base in (root / "cppsml/include/cppsml", root / "cppsml/src"):
        if not base.is_dir():
            continue
        for directory in sorted(path for path in base.iterdir() if path.is_dir()):
            own = directory.name
            if own not in NATIVE_CAPABILITIES:
                findings.append(
                    f"{directory.relative_to(root)}: [native-layer] undeclared capability: {own}"
                )
                continue
            default_allowed = {own, *NATIVE_CAPABILITIES[own]}
            for path in sorted(directory.rglob("*")):
                if path.suffix not in {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl"}:
                    continue
                location = path.relative_to(root).as_posix()
                override = _NATIVE_FILE_CAPABILITIES.get(location)
                allowed = default_allowed if override is None else {own, *override}
                findings.extend(
                    _check_header_boundary(location, path.read_text(), own, allowed, _NATIVE_INCLUDE)
                )
    bindings_allowed = {"bindings", *NATIVE_CAPABILITIES["bindings"]}
    for path in sorted((root / "splendor_ai/bindings").glob("*.p*")):
        if path.suffix not in {".pxi", ".pyx"}:
            continue
        location = path.relative_to(root).as_posix()
        text = path.read_text(errors="replace")
        for pattern in (_NATIVE_INCLUDE, _CYTHON_EXTERN):
            findings.extend(_check_header_boundary(location, text, "bindings", bindings_allowed, pattern))
    findings.extend(_cmake_link_findings(root))
    return findings


# Detect duplicate SHA-256 by its first round constant; check for vendored JSON parsers and
# hand-written cursors.
_SHA256_OWNER = "extern/splendor-game/include/splendor/sha256.hpp"
_SHA256_CONSTANT = re.compile(r"0x428a2f98", re.IGNORECASE)
_FOREIGN_JSON = re.compile(r"nlohmann|rapidjson|simdjson|picojson|yyjson|picosha2|class\s+Json\w*Cursor")
_NATIVE_TREES = ("cppsml", "web/engine", "scripts", "extern/splendor-game/include",
                 "extern/splendor-game/src")
_NATIVE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl", ".pxi", ".pyx"}


def _one_owner_findings(root: Path) -> list[str]:
    findings = []
    for tree in _NATIVE_TREES:
        base = root / tree
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix not in _NATIVE_SUFFIXES or _SKIPPED_PARTS.intersection(path.parts):
                continue
            location = path.relative_to(root).as_posix()
            text = path.read_text(errors="replace")
            if location != _SHA256_OWNER and (match := _SHA256_CONSTANT.search(text)):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{location}:{line}: [native-sha256] use splendor/sha256.hpp")
            if match := _FOREIGN_JSON.search(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(
                    f"{location}:{line}: [native-json] use splendor/json.hpp and splendor/sha256.hpp"
                )
    return findings


_WORD = re.compile(r"[A-Za-z_]\w*")


def _product_words(root: Path, trees: tuple[str, ...], suffixes: set[str]) -> dict[Path, Counter]:
    """Identifier counts per product source; tests never count as callers."""
    counts = {}
    for tree in trees:
        for path in sorted((root / tree).rglob("*")):
            parts = set(path.relative_to(root).parts)
            if path.suffix in suffixes and not parts & (_SKIPPED_PARTS | {"tests"}):
                counts[path] = Counter(_WORD.findall(path.read_text(errors="replace")))
    return counts


def _defined_top_level_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, ast.Tuple):
                    names.update(elt.id for elt in target.elts if isinstance(elt, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name.split(".", 1)[0])
    return names


def _has_main_guard(tree: ast.Module) -> bool:
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        ):
            return True
    return False


def _unused_public_findings(root: Path, trees: dict[Path, ast.AST]) -> list[str]:
    """Public top-level functions and classes of `splendor_ai` that no other product source names."""
    per_file = _product_words(root, _PRODUCT_TREES, {".py", ".pxi", ".pyx"})
    words = Counter()
    for counts in per_file.values():
        words.update(counts)
    findings = []
    for path, tree in trees.items():
        location = path.relative_to(root).as_posix()
        defined = _defined_top_level_names(tree)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
            ):
                for element in getattr(node.value, "elts", ()):
                    if not isinstance(element, ast.Constant) or not isinstance(element.value, str):
                        continue
                    if _private_name(element.value):
                        findings.append(
                            f"{location}:{node.lineno}: [public-unused] __all__ may not export "
                            f"private symbol {element.value}"
                        )
                    elif element.value not in defined:
                        findings.append(
                            f"{location}:{node.lineno}: [public-unused] __all__ exports undefined "
                            f"symbol {element.value}"
                        )
        cli_entry = _has_main_guard(tree) or _capability(root, path) in _COMPOSITION_ROOTS
        own_counts = per_file.get(path, Counter())
        for node in tree.body:
            if (not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    or node.name.startswith("_") or f"{location}:{node.name}" in PUBLIC_API_EXEMPT):
                continue
            if cli_entry and node.name == "main":
                continue
            if words[node.name] - own_counts[node.name] <= 0:
                findings.append(
                    f"{location}:{node.lineno}: [public-unused] {node.name} has no product caller "
                    f"outside {location}; tests or same-file calls alone do not keep a public helper"
                )
    return findings


# A free function declared at namespace scope of a public header.
_NATIVE_DECLARATION = re.compile(
    r"^(?:\[\[nodiscard\]\]\s*)?(?:(?:inline|constexpr|static)\s+)*"
    r"(?!return\b|if\b|for\b|while\b|switch\b|case\b|else\b|using\b|typedef\b|template\b|friend\b)"
    r"[A-Za-z_][\w:]*(?:<[^;(){}]*>)?[\s*&]+[*&]?([a-z_]\w*)\s*\(",
    re.MULTILINE,
)
_NATIVE_USERS = ("cppsml/src", "cppsml/include", "cppsml/tools", "cppsml/benchmarks", "web/engine")


def _unused_native_findings(root: Path) -> list[str]:
    """Public cppsml functions that nothing outside their own capability names."""
    include = root / "cppsml/include/cppsml"
    if not include.is_dir():
        return []
    words = _product_words(root, _NATIVE_USERS, {".c", ".cc", ".cpp", ".h", ".hh", ".hpp", ".inl"})
    words.update(_product_words(root, ("splendor_ai/bindings",), {".pxi", ".pyx"}))
    findings = []
    for header in sorted(include.rglob("*.hpp")):
        own = header.relative_to(include).parts[0]
        own_include = include / own
        own_src = root / "cppsml/src" / own
        text = header.read_text(errors="replace")
        for match in _NATIVE_DECLARATION.finditer(text):
            name = match.group(1)
            elsewhere = sum(
                counts[name]
                for path, counts in words.items()
                if not (path.is_relative_to(own_include) or path.is_relative_to(own_src))
            )
            if not elsewhere:
                line = text.count("\n", 0, match.start()) + 1
                findings.append(
                    f"{header.relative_to(root)}:{line}: [native-unused] {name} has no product caller "
                    f"outside cppsml/{own}"
                )
    return findings


_STD_CONTAINER = r"(?:vector|deque|map|set|unordered_map|unordered_set)"
# A std container initialized or assigned from a Python object converts it element by element.
_PYTHON_COERCION = re.compile(
    rf"^[ \t]*cdef[ \t]+(?:const[ \t]+)?{_STD_CONTAINER}\[[^\]\n]*\]"
    r"[ \t]+(\w+)[ \t]*=[ \t]*(?![ \t]*[A-Za-z_][\w.]*[ \t]*\()\S.*$",
    re.MULTILINE,
)
_CONTAINER_DECL = re.compile(
    rf"^[ \t]*cdef[ \t]+(?:const[ \t]+)?{_STD_CONTAINER}\[([^\]\n]+)\][ \t]+(\w+)\b",
    re.MULTILINE,
)
_CONTAINER_CAST = re.compile(rf"<(?:const[ \t]+)?{_STD_CONTAINER}\[[^\]\n]*\]>")
_NUMERIC_TYPES = frozenset({
    "int", "long", "float", "double", "size_t", "Py_ssize_t", "bint",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
})


def _bridge_findings(root: Path) -> list[str]:
    findings = []
    for path in sorted((root / "splendor_ai/bindings").glob("*.p*")):
        if path.suffix not in {".pxi", ".pyx"}:
            continue
        location = path.relative_to(root).as_posix()
        text = path.read_text(errors="replace")
        if location not in CATALOG_PATH_EXEMPT:
            for line_no, raw in enumerate(text.splitlines(), 1):
                if _CATALOG_SUFFIX in raw:
                    findings.append(
                        f"{location}:{line_no}: [catalog] use splendor_ai.bindings.STANDARD_CATALOG"
                    )
        for match in _PYTHON_COERCION.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            findings.append(
                f"{location}:{line}: [bridge-buffer] {match.group(1)} is filled from a "
                "Python object element by element; pass a typed contiguous buffer"
            )
        for match in _CONTAINER_CAST.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            findings.append(
                f"{location}:{line}: [bridge-buffer] Cython container cast converts a Python object "
                "element by element; pass a typed contiguous buffer"
            )
        declared = [(m.group(1).strip(), m.group(2)) for m in _CONTAINER_DECL.finditer(text)]
        for elem_type, name in declared:
            assign = re.compile(
                rf"^[ \t]*{re.escape(name)}[ \t]*=(?!=)[ \t]*(?![ \t]*[A-Za-z_][\w.]*[ \t]*\()\S.*$",
                re.MULTILINE,
            )
            for match in assign.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(
                    f"{location}:{line}: [bridge-buffer] {name} is filled from a "
                    "Python object element by element; pass a typed contiguous buffer"
                )
            to_seq = re.compile(
                rf"(?:\b(?:list|tuple)\([ \t]*{re.escape(name)}[ \t]*\)"
                rf"|<(?:list|tuple|object)>[ \t]*{re.escape(name)}\b)"
            )
            for match in to_seq.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(
                    f"{location}:{line}: [bridge-buffer] {name} is converted to a Python sequence "
                    "element by element; write into a typed contiguous buffer"
                )
            if elem_type in _NUMERIC_TYPES:
                ret_vec = re.compile(
                    rf"^[ \t]*return(?![^\n]*\b\w+\([^\n]*\b{re.escape(name)}\b)[^\n]*\b{re.escape(name)}\b",
                    re.MULTILINE,
                )
                for match in ret_vec.finditer(text):
                    line = text.count("\n", 0, match.start()) + 1
                    findings.append(
                        f"{location}:{line}: [bridge-buffer] {name} is returned as a Python list "
                        "element by element; return a NumPy array"
                    )
    return findings


def scan(root: Path) -> list[str]:
    root = root.resolve()
    findings: list[str] = []

    @cache
    def module_paths(module: str) -> tuple[Path, ...]:
        parts = module.split(".")
        result = [root.joinpath(*parts[:end], "__init__.py") for end in range(1, len(parts) + 1)]
        result.append(root.joinpath(*parts).with_suffix(".py"))
        return tuple(path for path in result if path.is_file())

    def inspect(path: Path) -> None:
        location = path.relative_to(root)
        if _SKIPPED_PARTS.intersection(location.parts):
            return
        top = location.parts[0]
        try:
            tree = ast.parse(path.read_bytes(), filename=str(location))
        except SyntaxError as error:
            raise ValueError(f"{location}:{error.lineno}: {error.msg}") from error
        edges = _imports(root, path, tree, require_resolved=top == "splendor_ai")
        for line in {line for line, module in edges if _matches(module, ("pandas",))}:
            findings.append(f"{location}:{line}: [pandas] pandas import; {_PANDAS_REMEDY}")
        if top == "splendor_ai":
            modules[path] = edges
            trees[path] = tree
            findings.extend(_layer_findings(root, path, edges))
            findings.extend(_row_source_findings(root, path, edges))
        if top in _CATALOG_TREES:
            findings.extend(_source_findings(root, path, tree))

    modules: dict[Path, list[tuple[int, str]]] = {}
    trees: dict[Path, ast.AST] = {}
    for path in sorted(root.glob("*.py")):
        inspect(path)
    for tree_name in _PYTHON_TREES:
        for path in sorted((root / tree_name).rglob("*.py")):
            inspect(path)
    findings.extend(_pandas_metadata_findings(root))
    findings.extend(_module_cycle(root, modules))

    def torch_free(path: Path) -> bool:
        location = path.relative_to(root).as_posix()
        return any(location == entry or location.startswith(entry + "/") for entry in TORCH_FREE)

    queue = deque(
        (path, (str(path.relative_to(root)),)) for path in modules if torch_free(path)
    )
    seen = set()
    while queue:
        path, chain = queue.popleft()
        if path in seen:
            continue
        seen.add(path)
        edges = modules.get(path)
        if edges is None:
            edges = _imports(root, path, ast.parse(path.read_bytes(), filename=str(path)),
                             require_resolved=True)
        for line, module in edges:
            if _matches(module, TRAINING_STACK):
                findings.append(
                    f"{path.relative_to(root)}:{line}: [torch-free] forbidden dependency: "
                    f"{module} (via {' -> '.join(chain)})"
                )
                continue
            queue.extend(
                (child, (*chain, str(child.relative_to(root)))) for child in module_paths(module)
            )
    findings.extend(_native_findings(root))
    findings.extend(_one_owner_findings(root))
    findings.extend(_unused_public_findings(root, trees))
    findings.extend(_unused_native_findings(root))
    findings.extend(_bridge_findings(root))
    return sorted(set(findings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("check", "hook"), default="check")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    try:
        if args.mode == "hook":
            payload = json.loads(sys.stdin.read() or "{}")
            if payload.get("stop_hook_active") is True:
                return 0
        findings = scan(args.root)
    except (OSError, ValueError, SyntaxError) as error:
        findings = [f"dependency-lint: cannot statically inspect the import graph: {error}"]
    if not findings:
        return 0
    reason = "Static dependency boundary violations:\n" + "\n".join(
        f"- {finding}" for finding in findings
    )
    if args.mode == "hook":
        print(json.dumps({"decision": "block", "reason": reason}))
        return 0
    print(reason)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
