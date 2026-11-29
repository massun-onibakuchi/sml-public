"""Keep ordinary agent Runpod launches on the single-GPU fallback policy."""

from __future__ import annotations

import sys
from pathlib import Path

from shell_invocations import invocations

# Secure Cloud options observed near or below $0.30/h with at least 16 GB VRAM.
# This is a hardware policy, not a quote or a forecast of workload throughput.
ALLOWED_GPUS = (
    "NVIDIA RTX 2000 Ada Generation",
    "NVIDIA RTX 4000 Ada Generation",
    "NVIDIA RTX A4000",
    "NVIDIA RTX A4500",
    "NVIDIA RTX A5000",
)
_LAUNCH_OPTIONS = frozenset({"--gpu-id", "--gpu-count", "--cloud-type", "--compute-type", "--template-id"})
_COMMAND_PREFIXES = frozenset({"!", "{", "if", "elif", "then", "else", "while", "until", "do", "command", "exec", "time"})


def _skip_output(argv: list[str]) -> list[str]:
    """Cobra accepts the persistent output flag before the group or verb."""
    while argv:
        flag = argv[0]
        if flag in {"--output", "-o"}:
            argv = argv[2:]
        elif flag.startswith(("--output=", "-o")):
            argv = argv[1:]
        else:
            break
    return argv


def _creation_problem(args: list[str]) -> str | None:
    options = {}
    for index, token in enumerate(args):
        flag, equals, value = token.partition("=")
        if flag not in _LAUNCH_OPTIONS:
            continue
        if flag == "--template-id":
            return "Templates can override launch settings; use an explicit --image."
        if flag in options:
            return f"Specify {flag} only once."
        options[flag] = value if equals else (args[index + 1] if index + 1 < len(args) else "")

    if options.get("--gpu-id") not in ALLOWED_GPUS:
        return "Use a literal approved --gpu-id, not an omitted, variable or unapproved model."
    if (
        options.get("--gpu-count", "1") != "1"
        or options.get("--cloud-type", "SECURE").upper() != "SECURE"
        or options.get("--compute-type", "GPU").upper() != "GPU"
    ):
        return "Launch one GPU on Secure Cloud."
    return None


def block_reason(command: str) -> str | None:
    for argv in invocations(command):
        while argv and argv[0] in _COMMAND_PREFIXES:
            argv = argv[1:]
        if not argv or Path(argv[0]).name != "runpodctl":
            continue
        words = _skip_output(argv[1:])
        if not words:
            continue
        group, *tail = words
        args = _skip_output(tail)
        verb, problem = group, None
        if group in {"pod", "pods"} and args:
            verb, *options = args
            if _skip_output(options) in (["--help"], ["-h"]):
                continue
            if verb == "create":
                problem = _creation_problem(options)
            elif verb in {"start", "restart"}:
                problem = "Resuming an existing Pod does not verify its hardware; create an approved Pod instead."
        elif group in {"create", "start"} and args and args[0] in {"pod", "pods"}:
            problem = "Use the current `runpodctl pod create` command instead of legacy launch verbs."
        if problem:
            return (
                f"Blocked Runpod Pod {verb}: {problem} Approved GPUs: {', '.join(ALLOWED_GPUS)}. "
                "Check `runpodctl gpu list` for a suitable low-cost offer on that list. "
                "If none fits, use Colab or Kaggle, or choose another affordable host from docs/remote-compute.md. "
                "Do not substitute an unapproved Runpod GPU."
            )
    return None


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--command":
        raise SystemExit("Usage: runpod-command-guard.py --command SHELL_COMMAND")
    if reason := block_reason(sys.argv[2]):
        print(reason)
