#!/usr/bin/env python3
"""Lint changed report frontmatter against the report metadata contract."""

from __future__ import annotations

import argparse
import json
import sys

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
    args = parser.parse_args()

    if args.mode == "hook":
        try:
            payload = json.load(sys.stdin)
        except (json.JSONDecodeError, ValueError):
            payload = {}
        if payload.get("stop_hook_active") is True:
            return 0

    try:
        validate_reports(changed_report_paths())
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
