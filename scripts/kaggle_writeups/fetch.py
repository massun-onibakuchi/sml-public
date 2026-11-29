#!/usr/bin/env python3
"""Mirror Kaggle competition write-ups (text, images, attachments) to a local tree.

The write-up page is a JavaScript shell, so HTML scraping would need a browser and
yield rendered markup. `discussions.WriteUpsService/GetWriteUpBySlug` is public — no
cookie, no API token — and returns the authored Markdown.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

WRITEUP_ENDPOINT = (
    "https://www.kaggle.com/api/i/discussions.WriteUpsService/GetWriteUpBySlug"
)
USER_AGENT = "Mozilla/5.0 (compatible; kaggle-writeup-mirror/1.0)"
WRITEUP_URL_RE = re.compile(
    r"/competitions/(?P<competition>[^/?#]+)/writeups/(?P<slug>[^/?#]+)",
)
# Kaggle stores unescaped destinations such as `.../arch_diagram%20(2).png?...`, so
# parentheses are balanced by hand instead of matched by regex.
MARKDOWN_IMAGE_OPEN_RE = re.compile(r"!\[[^\]]*\]\(")
HTML_IMAGE_RE = re.compile(
    r"<img\b[^>]*?\bsrc\s*=\s*[\"'](?P<url>[^\"']+)[\"']", re.IGNORECASE
)
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class FetchError(RuntimeError):
    """A write-up or asset could not be retrieved."""


@dataclass(frozen=True)
class WriteUpRef:
    competition: str
    slug: str

    @property
    def page_url(self) -> str:
        return f"https://www.kaggle.com/competitions/{self.competition}/writeups/{self.slug}"


def parse_writeup_url(raw: str) -> WriteUpRef:
    text = raw.strip()
    if not text:
        raise ValueError("empty write-up reference")
    match = WRITEUP_URL_RE.search(text)
    if match is not None:
        return WriteUpRef(match["competition"], match["slug"])
    parts = [part for part in text.split("/") if part]
    if len(parts) == 2 and "." not in parts[0]:
        return WriteUpRef(parts[0], parts[1])
    raise ValueError(
        f"not a Kaggle write-up reference: {raw!r} "
        "(expected .../competitions/<competition>/writeups/<slug>)"
    )


def iter_references(
    urls: Sequence[str], url_files: Sequence[Path]
) -> Iterator[WriteUpRef]:
    seen: set[WriteUpRef] = set()
    for raw in _iter_raw_references(urls, url_files):
        ref = parse_writeup_url(raw)
        if ref in seen:
            continue
        seen.add(ref)
        yield ref


def _iter_raw_references(
    urls: Sequence[str], url_files: Sequence[Path]
) -> Iterator[str]:
    yield from urls
    for path in url_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                yield stripped


def _request(
    url: str,
    *,
    data: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    retries: int,
    timeout: float,
) -> tuple[bytes, str]:
    request_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, data=data, headers=request_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), response.headers.get_content_type()
        except urllib.error.HTTPError as error:
            if error.code not in (408, 425, 429) and error.code < 500:
                raise FetchError(f"{url}: HTTP {error.code} {error.reason}") from error
            last_error = error
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = error
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    raise FetchError(f"{url}: {last_error}")


def fetch_writeup(ref: WriteUpRef, *, retries: int, timeout: float) -> dict[str, Any]:
    payload = json.dumps(
        {"slug": ref.slug, "competitionName": ref.competition}
    ).encode()
    body, _ = _request(
        WRITEUP_ENDPOINT,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Kaggle's endpoint only checks that the anti-CSRF header is present.
            "x-xsrf-token": "kaggle-writeup-mirror",
        },
        retries=retries,
        timeout=timeout,
    )
    document = json.loads(body)
    if not isinstance(document, dict) or "message" not in document:
        raise FetchError(f"{ref.page_url}: unexpected response {body[:200]!r}")
    return document


def markdown_of(document: Mapping[str, Any]) -> str:
    message = document.get("message") or {}
    for key in ("rawMarkdown", "content"):
        text = message.get(key)
        if isinstance(text, str) and text.strip():
            return text
    raise FetchError("write-up has no body")


def _markdown_destination(markdown: str, open_end: int) -> tuple[int, int] | None:
    """Destination span of the `![alt](…)` whose `(` ends at `open_end`."""
    depth = 1
    index = open_end
    while index < len(markdown):
        char = markdown[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                break
        elif char == "\n":
            return None  # Destinations never span lines.
        index += 1
    else:
        return None
    start, end = open_end, index
    # CommonMark also allows `<url>` and a trailing "title".
    inner = markdown[start:end]
    stripped = inner.strip()
    if stripped.startswith("<") and ">" in stripped:
        offset = inner.index("<") + 1
        return start + offset, start + inner.index(">", offset)
    for quote in ('"', "'"):
        marker = stripped.find(f" {quote}")
        if marker != -1:
            stripped = stripped[:marker].strip()
    if not stripped:
        return None
    offset = inner.index(stripped)
    return start + offset, start + offset + len(stripped)


def iter_image_spans(text: str) -> Iterator[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for match in MARKDOWN_IMAGE_OPEN_RE.finditer(text):
        span = _markdown_destination(text, match.end())
        if span is not None:
            spans.append((span[0], span[1], text[span[0] : span[1]]))
    for match in HTML_IMAGE_RE.finditer(text):
        start, end = match.span("url")
        spans.append((start, end, match["url"].strip()))
    spans.sort()
    yield from spans


def iter_image_urls(markdown: str) -> Iterator[str]:
    seen: set[str] = set()
    for _, _, url in iter_image_spans(markdown):
        if url and url not in seen:
            seen.add(url)
            yield url


def absolute_url(url: str) -> str | None:
    if url.startswith("//"):
        return f"https:{url}"
    if url.startswith("/"):
        return f"https://www.kaggle.com{url}"
    scheme = urllib.parse.urlsplit(url).scheme
    if scheme in ("http", "https"):
        return url
    return None  # `data:` and other inline payloads have nothing to download.


def asset_filename(
    url: str, *, index: int, content_type: str | None, taken: set[str]
) -> str:
    raw_name = Path(urllib.parse.unquote(urllib.parse.urlsplit(url).path)).name
    name = SAFE_NAME_RE.sub("_", raw_name).strip("._-")
    stem, _, suffix = name.rpartition(".")
    if not stem:
        stem, suffix = name or "image", ""
    if not suffix and content_type:
        suffix = (mimetypes.guess_extension(content_type) or "").lstrip(".")
    candidate = f"{index:02d}-{stem}" + (f".{suffix}" if suffix else "")
    while candidate in taken:
        index += 1
        candidate = f"{index:02d}-{stem}" + (f".{suffix}" if suffix else "")
    taken.add(candidate)
    return candidate


def download_assets(
    urls: Iterable[str],
    directory: Path,
    *,
    retries: int,
    timeout: float,
) -> tuple[dict[str, str], list[str]]:
    mapping: dict[str, str] = {}
    failures: list[str] = []
    taken: set[str] = set()
    for index, url in enumerate(urls, start=1):
        target = absolute_url(url)
        if target is None:
            continue
        try:
            body, content_type = _request(target, retries=retries, timeout=timeout)
        except FetchError as error:
            failures.append(str(error))
            continue
        directory.mkdir(parents=True, exist_ok=True)
        filename = asset_filename(
            target, index=index, content_type=content_type, taken=taken
        )
        (directory / filename).write_bytes(body)
        mapping[url] = f"{directory.name}/{filename}"
    return mapping, failures


def rewrite_references(markdown: str, mapping: Mapping[str, str]) -> str:
    if not mapping:
        return markdown
    pieces: list[str] = []
    cursor = 0
    for start, end, url in iter_image_spans(markdown):
        local = mapping.get(url)
        if local is None:
            continue
        pieces.append(markdown[cursor:start])
        pieces.append(local)
        cursor = end
    pieces.append(markdown[cursor:])
    return "".join(pieces)


def _yaml_scalar(value: Any) -> str:
    text = str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{text}"'


def front_matter(document: Mapping[str, Any], ref: WriteUpRef) -> str:
    message = document.get("message") or {}
    author = message.get("author") or {}
    license_info = document.get("license") or {}
    collaborators = [
        person.get("displayName")
        for person in document.get("collaborators") or []
        if isinstance(person, Mapping) and person.get("displayName")
    ]
    fields: list[tuple[str, Any]] = [
        ("title", document.get("title")),
        ("subtitle", document.get("subtitle")),
        ("competition", ref.competition),
        ("slug", ref.slug),
        ("source_url", ref.page_url),
        ("authors", document.get("authors") or author.get("displayName")),
        ("post_date", message.get("postDate")),
        ("publish_time", document.get("publishTime")),
        ("update_time", document.get("updateTime")),
        ("license", license_info.get("name")),
        ("upvotes", (message.get("votes") or {}).get("totalUpvotes")),
    ]
    lines = ["---"]
    for key, value in fields:
        if value not in (None, ""):
            lines.append(f"{key}: {_yaml_scalar(value)}")
    if collaborators:
        lines.append(
            "collaborators: [" + ", ".join(_yaml_scalar(c) for c in collaborators) + "]"
        )
    links = [
        link.get("url")
        for link in document.get("writeUpLinks") or []
        if isinstance(link, Mapping) and link.get("url")
    ]
    if links:
        lines.append("links: [" + ", ".join(_yaml_scalar(url) for url in links) + "]")
    lines.append("---")
    return "\n".join(lines)


def store_writeup(
    ref: WriteUpRef,
    document: Mapping[str, Any],
    directory: Path,
    *,
    attachments: bool,
    retries: int,
    timeout: float,
) -> tuple[int, list[str]]:
    markdown = markdown_of(document)
    directory.mkdir(parents=True, exist_ok=True)
    images, failures = download_assets(
        iter_image_urls(markdown),
        directory / "images",
        retries=retries,
        timeout=timeout,
    )
    if attachments:
        urls = [
            item["url"]
            for item in (document.get("message") or {}).get("attachments") or []
            if isinstance(item, Mapping) and item.get("url")
        ]
        _, attachment_failures = download_assets(
            urls, directory / "files", retries=retries, timeout=timeout
        )
        failures.extend(attachment_failures)
    body = rewrite_references(markdown, images)
    (directory / "writeup.md").write_text(
        f"{front_matter(document, ref)}\n\n# {document.get('title') or ref.slug}\n\n{body.strip()}\n",
        encoding="utf-8",
    )
    (directory / "metadata.json").write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return len(images), failures


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mirror Kaggle competition write-ups (text + images) locally.",
    )
    parser.add_argument(
        "urls",
        nargs="*",
        metavar="URL",
        help="write-up URL (or `competition/slug`); repeat for a batch",
    )
    parser.add_argument(
        "--url-file",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="file with one write-up URL per line ('#' comments ignored); repeatable",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/kaggle-writeups"),
        help="output root (default: %(default)s)",
    )
    parser.add_argument(
        "--attachments",
        action="store_true",
        help="also download forum attachments (spreadsheets, archives, ...)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="refetch write-ups already present in the output root",
    )
    parser.add_argument(
        "--retries", type=int, default=3, help="retries per request (default: 3)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="per-request timeout in seconds (default: 30)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.urls and not args.url_file:
        print("no write-up URLs given; pass URLs or --url-file", file=sys.stderr)
        return 2

    try:
        refs = list(iter_references(args.urls, args.url_file))
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    failed = 0
    for ref in refs:
        directory = args.out / ref.competition / ref.slug
        if (directory / "writeup.md").exists() and not args.overwrite:
            print(f"skip   {ref.competition}/{ref.slug} (already mirrored)")
            continue
        try:
            document = fetch_writeup(ref, retries=args.retries, timeout=args.timeout)
            images, failures = store_writeup(
                ref,
                document,
                directory,
                attachments=args.attachments,
                retries=args.retries,
                timeout=args.timeout,
            )
        except (FetchError, OSError) as error:
            failed += 1
            print(f"FAIL   {ref.competition}/{ref.slug}: {error}", file=sys.stderr)
            continue
        print(f"stored {directory} ({images} images)")
        for failure in failures:
            failed += 1
            print(f"  asset failed: {failure}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
