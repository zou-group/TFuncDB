"""Resolve a fetched file's source filename to the human label the journal shows.

The asset layer stores files under the journal/repository filename (e.g.
``41586_2023_6733_Fig8_ESM.jpg``); a human reading the paper's webpage sees "Extended Data Fig. 8".
The :class:`Describer` maps the former to the latter, cheapest-first:

1. the asset's own ``title``/``label`` when already descriptive,
2. deterministic filename-pattern rules (figures, extended data, GEO/GSM, full text),
3. captions harvested from the landing-page HTML (download-link text),
4. an optional one-shot LLM pass that reads the supplementary-information section and labels the
   files it couldn't place (gated; graceful no-op without a key/SDK).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from .harvest import _PageParser

_PREFIX_RE = re.compile(r"^(?:artifact_[0-9a-f]+|planner_[0-9a-f]+)__", re.IGNORECASE)
_FIG_ESM = re.compile(r"Fig(?:ure)?[ _]?(\d+)[ _]?ESM", re.IGNORECASE)
_FIG_HTML = re.compile(r"Fig(?:ure)?[ _]?(\d+)[ _]?HTML", re.IGNORECASE)
_MOESM = re.compile(r"MOESM(\d+)", re.IGNORECASE)
_GSE_RAW = re.compile(r"(GSE\d+)[_ ]RAW", re.IGNORECASE)
_GSM = re.compile(r"(GSM\d+)[_-](.+)$", re.IGNORECASE)
_DESCRIPTIVE_RE = re.compile(
    r"supplementary|extended data|source data|reporting summary|peer review|table|fig|"
    r"data ?set|movie|video|appendix|protocol", re.IGNORECASE)
_FILENAME_RE = re.compile(r"^[\w.\-]+\.\w{1,6}$")
_WS = re.compile(r"\s+")
# Download-button UI text that landing-page anchors append, e.g. "Reporting Summary (download PDF )".
_DL_CRUFT = re.compile(r"\s*\(?\s*download\b.*$", re.IGNORECASE)


def strip_artifact_prefix(name: Optional[str]) -> str:
    """Drop the opaque ``artifact_<id>__`` / ``planner_<hash>__`` storage prefix."""
    return _PREFIX_RE.sub("", name or "")


def _clean(text: str) -> str:
    t = _WS.sub(" ", (text or "").strip())
    t = _DL_CRUFT.sub("", t).strip()
    return t.rstrip(" .:")


def _looks_descriptive(text: Optional[str]) -> bool:
    if not text:
        return False
    t = text.strip()
    if len(t) < 4 or _FILENAME_RE.match(t):   # a bare filename is not a description
        return False
    return bool(_DESCRIPTIVE_RE.search(t))


def pattern_label(name: str) -> Optional[str]:
    """Deterministic label from common publisher/repository filename conventions."""
    if not name:
        return None
    if "fulltextxml" in name.lower():
        return "Full text (JATS XML)"
    m = _FIG_ESM.search(name)
    if m:
        return f"Extended Data Fig {int(m.group(1))}"
    m = _FIG_HTML.search(name)
    if m:
        return f"Figure {int(m.group(1))}"
    m = _GSE_RAW.search(name)
    if m:
        return f"GEO {m.group(1).upper()} raw archive"
    m = _GSM.search(name)
    if m:
        desc = m.group(2).rsplit(".", 1)[0].replace("_", " ")
        return _clean(f"{m.group(1).upper()} {desc}")
    m = _MOESM.search(name)
    if m:
        return f"Supplementary file {int(m.group(1))}"
    return None


class _DescItem(BaseModel):
    filename: str
    label: str


class _DescList(BaseModel):
    items: list[_DescItem] = []


class Describer:
    def __init__(self, *, landing_html: Optional[str] = None, jats_xml: Optional[str] = None,
                 assets=None, llm=None, study=None, use_llm: bool = False) -> None:
        self.llm = llm
        self.study = study
        self.use_llm = use_llm
        self._landing_html = landing_html
        self._map: dict[str, str] = {}          # filename(lower) -> webpage label (high-confidence)
        # JATS supplementary-material captions are the authoritative journal SI names; add first
        # so they win the setdefault over landing text / asset labels / filename patterns.
        if jats_xml:
            self._from_jats_supplements(jats_xml)
        if landing_html:
            self._from_landing(landing_html)
        if assets:
            self._from_assets(assets)

    # -- sources -------------------------------------------------------------------
    def _put(self, filename: Optional[str], label: Optional[str]) -> None:
        if filename and label:
            self._map.setdefault(filename.lower(), _clean(label))

    def _from_landing(self, html: str) -> None:
        try:
            parser = _PageParser()
            parser.feed(html)
        except Exception:  # noqa: BLE001 - parsing is best-effort
            return
        for href, text in getattr(parser, "anchors", []):
            fn = Path((href or "").split("?")[0]).name
            if fn and _looks_descriptive(text):
                self._put(fn, text)

    def _from_jats_supplements(self, xml_text: str) -> None:
        """Map each supplement href -> the journal's SI name from JATS label/caption.

        JATS `<supplementary-material href="…MOESM4_ESM.xlsx"><caption>Source Data Fig. 2</caption>`
        is exactly how Nature presents the file — far better than the generic filename pattern.
        """
        import xml.etree.ElementTree as ET

        def _loc(t):
            return t.rsplit("}", 1)[-1]
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return
        for el in root.iter():
            if _loc(el.tag) not in ("supplementary-material", "media"):
                continue
            href = next((v for k, v in el.attrib.items() if _loc(k).lower() == "href" and v), None)
            if not href:
                continue
            fn = Path(href.split("?")[0]).name
            label = next((" ".join(c.itertext()).strip() for c in el if _loc(c.tag) == "label"), "")
            caption = next((" ".join(c.itertext()).strip() for c in el if _loc(c.tag) == "caption"), "")
            # Prefer a concise label; fall back to the caption (often the real name, e.g.
            # "Reporting Summary", "Source Data Fig. 2"). Cap caption length.
            name = label if _looks_descriptive(label) else (caption[:80] if caption else label)
            if name:
                self._put(fn, name)

    def _from_assets(self, assets) -> None:
        for a in assets:
            lp = getattr(a, "local_path", None)
            if not lp:
                continue
            fn = strip_artifact_prefix(Path(lp).name)
            for cand in (getattr(a, "title", None), getattr(a, "label", None)):
                if _looks_descriptive(cand):
                    self._put(fn, cand)
                    break

    # -- lookup --------------------------------------------------------------------
    def describe(self, source_filename: str) -> Optional[str]:
        """Best human label for a file, or None (caller falls back to the filename)."""
        hit = self._map.get(source_filename.lower())
        if hit:
            return hit
        return pattern_label(source_filename)

    def is_generic(self, label: Optional[str]) -> bool:
        """A label we'd happily let the LLM improve (generic 'Supplementary file N' or unknown)."""
        return not label or label.lower().startswith("supplementary file")

    def fill_missing(self, filenames: list, snippet_dir=None) -> None:
        """One-shot LLM pass to webpage-label the files the deterministic path left generic.

        No-op unless ``use_llm`` and the client is available; failures degrade silently.
        """
        if not (self.use_llm and self.llm and getattr(self.llm, "available", False)):
            return
        todo = [f for f in filenames if self.is_generic(self.describe(f))]
        if not todo or not self._landing_html:
            return
        si_text = _strip_html(self._landing_html)[:12000]
        system = ("You label supplementary files exactly as the journal's webpage presents them "
                  "(e.g. 'Supplementary Table 4', 'Extended Data Fig 8', 'Reporting Summary', "
                  "'Source Data Fig 1'). Use ONLY the provided page text; if a file isn't described "
                  "there, omit it. Return one item per file you can confidently label.")
        user = ("Supplementary-information section text:\n" + si_text
                + "\n\nFiles to label (use the journal's exact wording):\n"
                + "\n".join(f"- {f}" for f in todo))
        try:
            import hashlib
            ctx_hash = hashlib.sha1((si_text + "|".join(todo)).encode()).hexdigest()[:16]
            result = self.llm.complete_structured(
                stage="describe", prompt_version="describe-v1", context_version="1",
                context_hash=ctx_hash, system=system, user=user, schema=_DescList,
                study_id=getattr(self.study, "study_id", "study"), snippet_dir=snippet_dir)
        except Exception:  # noqa: BLE001
            return
        if not result:
            return
        for item in result.items:
            if item.filename and item.label:
                self._map[item.filename.lower()] = _clean(item.label)


_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)


def _strip_html(html: str) -> str:
    t = _SCRIPT_RE.sub(" ", html or "")
    return _WS.sub(" ", _TAG_RE.sub(" ", t)).strip()
