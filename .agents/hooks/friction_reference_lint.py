#!/usr/bin/env python3
"""Reject references to individual friction records in changed files."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from research_report_link_lint import _added_lines, _base_ref, _changed, _git

# Construct the directory name separately so this checker does not match itself.
FRICTION_DIR = ".agents/" + "friction-log/"
REFERENCE = re.compile(re.escape(FRICTION_DIR) + r"[^/\s`'\"<>]+/friction\.md\b")


def scan(root: Path) -> list[str]:
    base = _base_ref(root)
    if base is None:
        return []
    changed = _changed(root, base)
    for path in (_git(root, "ls-files", "--others", "--exclude-standard") or "").splitlines():
        changed.setdefault(path, "")
    findings = []
    for path, origin in changed.items():
        if path.startswith(FRICTION_DIR):
            continue
        added = None if not origin else _added_lines(root, base, path, origin)
        if added is not None and not added:
            continue
        try:
            lines = (root / path).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(lines, 1):
            if (added is None or number in added) and REFERENCE.search(line):
                findings.append(f"- {path}:{number} {line.strip()}")
    return sorted(findings)


def main() -> int:
    root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel") or Path.cwd())
    findings = scan(root)
    if not findings:
        return 0
    print("Do not reference individual friction records from code or documentation. "
          "Describe the issue inline instead.\n\n" + "\n".join(findings))
    return 1


if __name__ == "__main__":
    sys.exit(main())
