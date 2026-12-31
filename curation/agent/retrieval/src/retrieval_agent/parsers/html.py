"""Minimal HTML link extraction (stdlib ``html.parser``).

Used opportunistically to pull candidate supplementary/data links out of a landing page when
one has been fetched. It is intentionally conservative: it returns hrefs whose text or target
looks like supplementary material or a data file, leaving classification to the caller.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import urljoin

_SUPP_HINT_RE = re.compile(
    r"(supp|supplement|source[\s_-]?data|dataset|\.(xlsx?|csv|tsv|zip|pdf|tar|gz))",
    re.IGNORECASE,
)


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []  # (href, text)
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self._href = v
                    self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.links.append((self._href, "".join(self._text).strip()))
            self._href = None
            self._text = []


def extract_supplement_links(html: str, base_url: str | None = None) -> list[dict[str, str]]:
    """Return ``[{"url", "text"}]`` for links that look like supplements or data files."""
    parser = _LinkParser()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001 - malformed HTML should not crash the pipeline
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for href, text in parser.links:
        if not (_SUPP_HINT_RE.search(href) or _SUPP_HINT_RE.search(text)):
            continue
        url = urljoin(base_url, href) if base_url else href
        if url in seen:
            continue
        seen.add(url)
        out.append({"url": url, "text": text})
    return out
