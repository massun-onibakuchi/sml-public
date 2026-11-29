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
`NATIVE_CAPABILITIES`. This is a static source boundary, not a runtime isolation proof. The game engine and the play host live in the `splendor-game`
repository, which cannot import this one.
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
