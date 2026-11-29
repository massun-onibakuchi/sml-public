# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py==4.2.0"]
# ///
"""Check portable Splendor skill links and backlinks, including unchanged callers."""

import argparse
import json
import os
import subprocess
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

SKILL = Path(".agents/skills/splendor-domain-knowledge")
MARKDOWN = MarkdownIt().enable("table")
# Inspect even file: links that a renderer would suppress.
MARKDOWN.validateLink = lambda _: True


class HTMLLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.targets: list[str] = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"href", "src"} and value:
                self.targets.append(value)


def links(text: str) -> Iterator[tuple[str, str]]:
    for block in MARKDOWN.parse(text):
        location = ""
        if block.map:
            start, end = block.map
            location = f":{start + 1}" if start + 1 == end else f":{start + 1}-{end}"
        for token in block.children or [block]:
            if token.type in {"link_open", "image"}:
                yield location, token.attrs["href" if token.type == "link_open" else "src"]
            elif token.type in {"html_inline", "html_block"}:
                html = HTMLLinks()
                html.feed(token.content)
                for target in html.targets:
                    yield location, target


def problem(root: Path, source: Path, href: str) -> str | None:
    outgoing = source.is_relative_to(SKILL)
    url = urlsplit(href)
    path = unquote(url.path)
    if url.scheme in {"http", "https"} or url.netloc and not url.scheme:
        # A web permalink to the implementation is no more portable than a local path.
        if outgoing and url.hostname in {"github.com", "raw.githubusercontent.com"}:
            parts = path.lower().strip("/").split("/")
            if len(parts) >= 2 and parts[1] in {"sml-public", "splendor-game"}:
                return "cite domain knowledge, not the implementation repository"
        return None
    if url.scheme:
        return "use a relative skill link or a published HTTP(S) source" if outgoing else None
    if not path:  # fragment in the same file
        return None

    relative = Path(path)
    base = root if relative.is_absolute() else root / source.parent
    target = (base / path.lstrip("/")).resolve()
    if outgoing:
        if relative.is_absolute() or not target.is_relative_to(root / SKILL) or target.suffix != ".md":
            return "link to a relative Markdown file inside the skill, not the implementation"
    elif SKILL.name not in relative.parts and not target.is_relative_to(root / SKILL):
        return None
    if not target.is_file():
        return "missing skill link target; update the referring document"
    return None


def findings(root: Path) -> Iterator[str]:
    # A deletion can break a backlink in a document absent from the diff. Let Git
    # narrow the backlink scan without reading ignored build trees or submodules.
    candidates = subprocess.run(
        ["git", "grep", "--untracked", "-zlF", SKILL.name, "--", "*.md"],
        cwd=root, capture_output=True,
    )
    if candidates.returncode not in (0, 1):
        candidates.check_returncode()
    sources = {Path(os.fsdecode(p)) for p in candidates.stdout.split(b"\0") if p}
    sources.update(p.relative_to(root) for p in (root / SKILL).rglob("*.md"))
    if not (root / SKILL / "SKILL.md").is_file():
        yield f"{SKILL}/SKILL.md: missing skill entry point"
    for source in sorted(sources):
        for location, href in links((root / source).read_text(encoding="utf-8")):
            if message := problem(root, source, href):
                yield f"{source}{location}: {message}: {href}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("check", "hook"), default="check")
    args = parser.parse_args()
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    reason = "\n".join(findings(root))
    if not reason:
        return 0
    if args.mode == "hook":
        print(json.dumps({"decision": "block", "reason": reason}))
        return 0
    print(reason)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
