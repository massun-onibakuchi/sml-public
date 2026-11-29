#!/usr/bin/env python3
"""Check the capability dependency graphs of `splendor_ai` and `cppsml` statically.

Python 3.11+; standard library only; nothing is imported or compiled. Every
`splendor_ai` module's local imports, lazy ones included, may reach only the capability
packages its own package declares in `PACKAGES`: the graph points downward, and an
undeclared package is a finding. The torch-free modules (`TORCH_FREE`: execution drivers,
their contracts and published-actor access) must not reach the training stack through any
chain of local imports. Literal `importlib.import_module`/`__import__` calls are
followed; unresolved dynamic imports fail inspection rather than passing. Native includes
across capabilities must use public `cppsml/<capability>/` headers allowed by
`NATIVE_CAPABILITIES`. This is a static source boundary, not a runtime isolation proof. The
game engine and the play host live in the `splendor-game` repository, which cannot import
this one.

Source rules keep eliminated duplication from returning. `[private]`: `splendor_ai` and
`ui` modules reach no `_private` name of another `splendor_ai` module, by import or by
attribute of an imported module; the native extension's raw entry points
(`splendor_ai.bindings._cppsml`) are the one exception.
`[catalog]`: `splendor_ai.bindings.STANDARD_CATALOG` is the one path of the standard catalog
in Python; no other module spells it (`CATALOG_PATH_EXEMPT` lists remote-tree templates).
`[native-sha256]`, `[native-json]`: native code (engine, cppsml, browser glue, tools) has one
SHA-256 (`splendor/sha256.hpp`) and one JSON parser (`splendor/json.hpp`): no second
implementation, vendored library or hand-written JSON cursor.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import deque
from functools import cache
from pathlib import Path

# Each capability package and the packages it may import besides itself. `cli` (with
# `__main__`) composes every capability; the package root imports none.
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
# Arenas, episode producers and boards open published actors without the training stack:
# these modules, and everything they import, never reach it.
TORCH_FREE = (
    "splendor_ai/artifacts",
    "splendor_ai/bindings",
    "splendor_ai/policies",
    "splendor_ai/starts",
    "splendor_ai/sources",
    "splendor_ai/arena",
    "splendor_ai/actors",
    "splendor_ai/eat/layout.py",
    "splendor_ai/eat/config.py",
    "splendor_ai/eat/actor.py",
    "splendor_ai/nnue/actor.py",
    "splendor_ai/nnue/config.py",
)
TRAINING_STACK = ("torch", "lightning", "pytorch_lightning")

# Each native capability (`cppsml/include/cppsml/<name>/`, `cppsml/src/<name>/`) and the
# capabilities its includes may reach besides itself; the engine (`splendor/`) and vendored
# libraries are always available.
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
    "play": ("actor", "common", "eat", "policy", "search"),
    "episode": ("actor", "common", "policy", "rule", "search"),
    "arena": ("actor", "common", "dfpn", "eat", "episode", "policy", "rule", "search"),
    "training": ("common", "search"),
    "arrow": ("actor", "common", "eat", "episode", "nnue", "policy", "rule", "search"),
    "bindings": (
        "actor", "arena", "arrow", "common", "eat", "episode", "inference", "nnue", "play",
        "policy", "rule", "search", "training",
    ),
}
_NATIVE_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"]+)[>"]', re.MULTILINE)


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


def _imports(root: Path, path: Path, tree: ast.AST) -> list[tuple[int, str]]:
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
            raise ValueError(
                f"{path.relative_to(root)}:{node.lineno}: cannot statically resolve dynamic import"
            )
        name = name_arg.value
        if name.startswith("."):
            raise ValueError(
                f"{path.relative_to(root)}:{node.lineno}: unresolved relative dynamic import"
            )
        edges.append((node.lineno, name))
    return edges


def _capability(root: Path, path: Path) -> str:
    """The capability package of a module below `splendor_ai`: its first path component
    (a top-level module's stem), or the empty string for the package root."""
    parts = path.relative_to(root / "splendor_ai").parts
    if len(parts) > 1:
        return parts[0]
    return "" if parts[0] == "__init__.py" else Path(parts[0]).stem


def _layer_findings(root: Path, path: Path, edges: list[tuple[int, str]]) -> list[str]:
    own = _capability(root, path)
    if own in _COMPOSITION_ROOTS:
        return []
    location = path.relative_to(root)
    if own and own not in PACKAGES:
        return [f"{location}:1: [layer] undeclared capability package: splendor_ai.{own}"]
    allowed = {own, *PACKAGES.get(own, ())}
    findings = []
    for line, module in edges:
        parts = module.split(".")
        if parts[0] != "splendor_ai" or len(parts) < 2 or parts[1] in allowed:
            continue
        findings.append(
            f"{location}:{line}: [layer] splendor_ai.{own or '__init__'} may not import "
            f"{module}"
        )
    return findings


# Python trees whose modules may not spell the catalog path, and those that may not import
# another module's private names.
_CATALOG_TREES = ("splendor_ai", "ui", "tests", "web", "scripts")
_PRIVATE_TREES = ("splendor_ai", "ui")
_CATALOG_SUFFIX = "sml-standard-catalog-v1/catalog.json"
CATALOG_PATH_EXEMPT = {
    "splendor_ai/bindings/__init__.py",  # the owner
    "scripts/kaggle/python_entry.py",  # a path in the remote kernel's source tree
}
# Generated, vendored and environment directories inside the scanned trees.
_SKIPPED_PARTS = frozenset({"node_modules", "build", "dist", "target", ".venv", "__pycache__"})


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
    """`_private` names of another `splendor_ai` module reached by `from m import _x` or by
    attribute access through an imported module (`m._x`), except native entry points."""
    findings = []
    modules: dict[str, str] = {}  # local name -> imported splendor_ai module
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


def _native_findings(root: Path) -> list[str]:
    """Every include of a native capability that reaches a capability its entry in
    `NATIVE_CAPABILITIES` does not allow, and every undeclared capability directory."""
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
            allowed = {own, *NATIVE_CAPABILITIES[own]}
            for path in sorted(directory.rglob("*")):
                if path.suffix not in {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl"}:
                    continue
                text = path.read_text()
                for match in _NATIVE_INCLUDE.finditer(text):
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
                    findings.append(f"{path.relative_to(root)}:{line}: [native-layer] {reason}")
    return findings


# The engine owns the one SHA-256 and the one JSON parser (game-engine spec, dependency
# boundary). A second SHA-256 carries its first round constant; a second JSON parser is a
# vendored library or a hand-written cursor.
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


def scan(root: Path) -> list[str]:
    root = root.resolve()
    findings: list[str] = []

    @cache
    def module_paths(module: str) -> tuple[Path, ...]:
        parts = module.split(".")
        result = [root.joinpath(*parts[:end], "__init__.py") for end in range(1, len(parts) + 1)]
        result.append(root.joinpath(*parts).with_suffix(".py"))
        return tuple(path for path in result if path.is_file())

    @cache
    def imports(path: Path) -> list[tuple[int, str]]:
        try:
            return _imports(root, path, ast.parse(path.read_text(), filename=str(path)))
        except SyntaxError as error:
            raise ValueError(f"{path.relative_to(root)}:{error.lineno}: {error.msg}") from error

    modules = sorted((root / "splendor_ai").rglob("*.py"))
    for path in modules:
        findings.extend(_layer_findings(root, path, imports(path)))
    for tree_name in _CATALOG_TREES:
        for path in sorted((root / tree_name).rglob("*.py")):
            if _SKIPPED_PARTS.intersection(path.relative_to(root).parts):
                continue
            try:
                tree = ast.parse(path.read_text(), filename=str(path))
            except SyntaxError as error:
                raise ValueError(f"{path.relative_to(root)}:{error.lineno}: {error.msg}") from error
            findings.extend(_source_findings(root, path, tree))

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
        for line, module in imports(path):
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
