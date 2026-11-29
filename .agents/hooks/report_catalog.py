#!/usr/bin/env python3
"""Print a derived catalog of active experiment reports."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from report_metadata import load_catalog, render_contract


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, list):
        value = ", ".join(value)
    return " ".join(str(value).split()).replace("|", "\\|")


def print_table(records: list[dict[str, Any]]) -> None:
    columns = [
        ("Date", "date"),
        ("Report", "file"),
        ("Status", "status"),
        ("Outcome", "outcome"),
        ("Relevance", "relevance"),
        ("Question", "question"),
        ("Conclusion", "conclusion"),
        ("Scope", "scope"),
    ]
    print("| " + " | ".join(label for label, _ in columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for record in records:
        print("| " + " | ".join(_cell(record[key]) for _, key in columns) + " |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="catalog",
        choices=("catalog", "contract"),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit full machine-readable metadata instead of the compact Markdown table",
    )
    args = parser.parse_args()

    if args.command == "contract":
        if args.json:
            parser.error("--json is only valid for catalog output")
        print(render_contract())
        return 0

    records, errors = load_catalog()
    for error in errors:
        print(f"report catalog: skipped invalid report: {error}", file=sys.stderr)

    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2))
    else:
        print_table(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
