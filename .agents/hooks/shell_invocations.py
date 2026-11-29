"""Executable invocations in an agent's shell command, for activity-armed hooks."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterator

_SHELL_BOUNDARY = re.compile(r"[;&|()\n]")
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*\Z")
# `uv run` options that consume the next token (`uv run --help`). The value of
# `--group colab` must not be mistaken for the `colab` executable.
_UV_RUN_VALUE_OPTIONS = frozenset(
    {
        "--extra", "--no-extra", "--group", "--no-group", "--only-group",
        "--no-editable-package", "--env-file", "-w", "--with", "--with-editable",
        "--with-requirements", "--package", "--python-platform", "--index",
        "--default-index", "-i", "--index-url", "--extra-index-url", "-f",
        "--find-links", "--index-strategy", "--keyring-provider", "-P",
        "--upgrade-package", "--upgrade-group", "--resolution", "--prerelease",
        "--prerelease-package", "--fork-strategy", "--exclude-newer",
        "--exclude-newer-package", "--no-sources-package", "--reinstall-package",
        "--link-mode", "-C", "--config-setting", "--config-settings-package",
        "--no-build-isolation-package", "--no-build-package", "--no-binary-package",
        "--cache-dir", "--refresh-package", "-p", "--python", "--color",
        "--allow-insecure-host", "--directory", "--project", "--config-file",
    }
)
# `uvx` / `uv tool run` options that consume the next token (`uvx --help`).
_UV_TOOL_RUN_VALUE_OPTIONS = _UV_RUN_VALUE_OPTIONS | frozenset(
    {"--from", "-c", "--constraints", "-b", "--build-constraints", "--overrides", "--torch-backend"}
)


def _strip_shell_prefix(tokens: list[str]) -> list[str]:
    while tokens and _ASSIGNMENT.fullmatch(tokens[0]):
        tokens.pop(0)
    if tokens[:1] == ["env"]:
        tokens.pop(0)
        while tokens and (_ASSIGNMENT.fullmatch(tokens[0]) or tokens[0].startswith("-")):
            tokens.pop(0)
    if tokens[:1] == ["nohup"]:
        tokens.pop(0)
    if tokens[:1] == ["rtk"]:
        tokens.pop(0)
        if tokens[:1] == ["proxy"]:
            tokens.pop(0)
    return tokens


def _skip_options(tokens: list[str], index: int, value_options: frozenset[str]) -> list[str]:
    while index < len(tokens) and tokens[index].startswith("-"):
        option = tokens[index]
        index += 1
        if option == "--":
            break
        if option in value_options:
            index += 1
    return tokens[index:]


def _strip_uv_run(tokens: list[str]) -> list[str]:
    if tokens[:2] == ["uv", "run"]:
        return _skip_options(tokens, 2, _UV_RUN_VALUE_OPTIONS)
    if tokens[:1] == ["uvx"] or tokens[:3] == ["uv", "tool", "run"]:
        tokens = _skip_options(tokens, 1 if tokens[0] == "uvx" else 3, _UV_TOOL_RUN_VALUE_OPTIONS)
        # The tool may carry its version: `uvx NAME@VERSION`.
        return [tokens[0].split("@", 1)[0], *tokens[1:]] if tokens else tokens
    return tokens


def invocations(command: str) -> Iterator[list[str]]:
    """Yield each simple command's argv after launcher prefixes (env, nohup, rtk, uv run, uvx)."""
    # A backslash-newline continues one shell command; it is not a boundary.
    for segment in _SHELL_BOUNDARY.split(command.replace("\\\n", " ")):
        try:
            tokens = _strip_uv_run(_strip_shell_prefix(shlex.split(segment)))
        except ValueError:
            continue
        if tokens:
            yield tokens
