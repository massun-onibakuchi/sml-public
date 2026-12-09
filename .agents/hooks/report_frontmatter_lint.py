#!/usr/bin/env python3
"""Validate changed report frontmatter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from report_metadata import CatalogError, changed_report_paths, validate_reports


def _message(exc: CatalogError) -> str:
    return f"Report frontmatter lint failed:\n{exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="check",
        choices=("check", "hook"),
        help="use hook mode for Codex Stop-hook JSON output",
    )
    parser.add_argument(
        "--path",
        action="append",
        type=Path,
        help="lint these reports instead of every report changed from main",
    )
    args = parser.parse_args()

    if args.mode == "hook":
        try:
            payload = json.load(sys.stdin)
        except (json.JSONDecodeError, ValueError):
            payload = {}
        if payload.get("stop_hook_active") is True:
            return 0

    try:
        validate_reports(args.path or changed_report_paths())
    except CatalogError as exc:
        message = _message(exc)
        if args.mode == "hook":
            json.dump({"decision": "block", "reason": message}, sys.stdout)
            return 0
        print(message)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
