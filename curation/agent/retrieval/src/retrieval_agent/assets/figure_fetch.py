"""Fetch main-text figure images + captions from the publisher's (open) article page.

Publishers (Nature/Springer here) serve the figure images and their full captions openly even when
the article text is paywalled. For a non-OA paper there is no JATS, so the agent otherwise falls
back to Docling-from-PDF, which yields imperfect captions and page-crop images. This resolver parses
the already-captured landing HTML for each ``<figure>`` — its label ("Fig. 1"), full caption text,
and full-resolution image URL — downloads the images, and returns a caption map the agent document
uses to complete its figure captions.
"""

from __future__ import annotations

import html as _html
import re
from pathlib import Path
from typing import Optional

from ..checksums import sha1_hex
from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url
from .validation import validate_file

# Springer/Nature figure image (any resolution variant, protocol-relative or absolute), keyed by
# figure number. The high-res "lw1200" lives in a JSON blob and the "lw685" inside <figure>; both
# match here. We pick the largest variant per number.
_FIG_URL_RE = re.compile(
    r"(?P<url>(?:https?:)?//media\.springernature\.com/(?P<res>[a-z0-9]+)/"
    r"[^\"'\\ )>]*?_Fig(?P<num>\d+)_HTML[^\"'\\ )>]*?\.(?:png|jpe?g|webp))", re.IGNORECASE)
# Caption title: <b id="Fig1" ... data-test="figure-caption-text">Fig. 1: Title.</b>
_TITLE_RE = re.compile(
    r'<b[^>]*\bid="Fig(?P<num>\d+)"[^>]*figure-caption-text[^>]*>(?P<t>.*?)</b>', re.I | re.S)
# Full caption body: <div ... id="figure-1-desc" ...><p>…</p></div>
_DESC_RE = re.compile(r'id="figure-(?P<num>\d+)-desc"[^>]*>(?P<d>.*?)</div>', re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def _strip(s: str) -> str:
    return re.sub(r"\s+", " ", _html.unescape(_TAG_RE.sub(" ", s or ""))).strip()


def _res_rank(res: str) -> int:
    m = re.search(r"(\d+)", res or "")
    return int(m.group(1)) if m else 0


def extract_figures(html: str, doi: Optional[str]) -> list[dict]:
    """Return [{num, label, caption, url}] for the article's main figures from its landing HTML.

    Images are filtered to this article (its DOI appears url-encoded in the media path) so related-
    article thumbnails are excluded; the largest resolution variant per figure is kept. The full
    caption is the title (`<b id="FigN">`) plus the description div (`id="figure-N-desc"`).
    """
    doi_key = (doi or "").replace("/", "%2F").lower() or None
    imgs: dict[int, tuple] = {}
    for m in _FIG_URL_RE.finditer(html or ""):
        url = m.group("url")
        if url.startswith("//"):
            url = "https:" + url
        if doi_key and doi_key not in url.lower():
            continue
        num, rank = int(m.group("num")), _res_rank(m.group("res"))
        if num not in imgs or rank > imgs[num][0]:
            imgs[num] = (rank, url)
    titles = {int(m.group("num")): _strip(m.group("t")) for m in _TITLE_RE.finditer(html or "")}
    descs = {int(m.group("num")): _strip(m.group("d")) for m in _DESC_RE.finditer(html or "")}
    out: list[dict] = []
    for num in sorted(set(imgs) | set(titles)):
        caption = " ".join(x for x in (titles.get(num, ""), descs.get(num, "")) if x).strip()
        out.append({"num": num, "label": f"Figure {num}", "caption": caption,
                    "url": imgs.get(num, (0, None))[1]})
    return out


class FigureFetcher:
    def __init__(self, cfg, http, log, raw_root: Path) -> None:
        opts = ((getattr(cfg, "extraction", {}) or {}).get("assets", {}) or {}).get(
            "figure_fetch", {}) or {}
        self.enabled = bool(opts.get("enabled", True))
        self.max_figures = int(opts.get("max_figures", 30))
        self.http = http
        self.log = log
        self.raw_root = Path(raw_root)
        self.captions: dict[str, str] = {}     # "Figure N" -> caption (consumed by agent_document)

    def fetch(self, study_id, article_id, landing_html: Optional[str],
              doi: Optional[str] = None) -> list[ResearchAsset]:
        if not (self.enabled and landing_html):
            return []
        try:
            figs = extract_figures(landing_html, doi)
        except Exception as exc:  # noqa: BLE001
            self._log("figure_parse_error", error=str(exc))
            return []
        out: list[ResearchAsset] = []
        for fig in figs[: self.max_figures]:
            if fig["caption"]:
                self.captions[fig["label"]] = fig["caption"]
            if not fig["url"]:                       # caption-only (no openly-hosted image)
                continue
            asset = self._fetch_one(study_id, article_id, fig)
            if asset is not None:
                out.append(asset)
        if out or self.captions:
            self._log("figures_fetched", n_images=len(out), n_captions=len(self.captions))
        return out

    def _fetch_one(self, study_id, article_id, fig) -> Optional[ResearchAsset]:
        url, label = fig["url"], fig["label"]
        name = url.rsplit("/", 1)[-1].split("?")[0]
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else "png"
        cu = canonical_url(url)
        asset = ResearchAsset(
            asset_id=asset_id_for(article_id, "figure", cu or url),
            parent_article_id=article_id, label=label, title=fig.get("caption") or None,
            asset_type="figure", url=url, source="publisher_figure", file_type=ext,
            access_status="open", confidence=0.8, canonical_url=cu,
            evidence=[AssetEvidence(source="publisher_figure", detail=f"{label} (article page)",
                                    locator="landing:figure", url=url, confidence=0.8)])
        dest = self.raw_root / study_id / f"figure_{sha1_hex(url)[:8]}__{name}"
        if dest.exists() and dest.stat().st_size > 0:
            self._finalize(asset, dest)
            return asset
        result = self.http.download(url, dest)
        if not result.get("ok"):
            asset.validated = False
            asset.failure_reason = result.get("failure_reason")
            return asset
        self._finalize(asset, Path(result["local_path"]), sha=result.get("sha256"),
                       size=result.get("file_size"))
        return asset

    @staticmethod
    def _finalize(asset, path: Path, sha=None, size=None) -> None:
        asset.local_path = str(path)
        res = validate_file(path, declared_type=asset.file_type)
        asset.validated = res.validated
        asset.checksum = res.checksum or sha
        asset.size_bytes = res.size_bytes if res.size_bytes is not None else size
        if res.detected_type:
            asset.file_type = res.detected_type
        if not res.validated:
            asset.failure_reason = res.failure_reason

    def _log(self, event: str, **fields) -> None:
        try:
            self.log.log(event=event, **fields)
        except Exception:  # noqa: BLE001
            pass
