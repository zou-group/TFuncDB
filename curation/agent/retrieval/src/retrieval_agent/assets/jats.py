"""JATS / article-XML parsing as an explicit resolver.

``JATSAssetParser`` parses PMC / Europe PMC / publisher article XML and extracts assets
from ``<supplementary-material>``, ``<media>``, ``<ext-link>``, ``<related-object>``,
``<app-group>``, ``<table-wrap>``, and ``<custom-meta>`` elements, plus structured
sections (Data/Code Availability, Key Resources Table, STAR Methods). Every asset and
section carries an evidence locator that is the element's path in the tree.

It is namespace-agnostic: JATS XML sometimes declares the JATS/xlink namespaces and
sometimes does not, so we match on local tag names and ``*href`` attributes.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Iterator, Optional
from urllib.parse import urljoin

from .accession_miner import AccessionRepositoryMiner
from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url, filename_from_url

# Section-title keywords -> canonical section name. A title like "Data and Code
# Availability" matches both data_availability and code_availability (we store all matches).
_SECTION_KEYWORDS = (
    ("data_availability", re.compile(r"data\b[\w\s]{0,20}availab", re.IGNORECASE)),
    ("code_availability", re.compile(r"code\b[\w\s]{0,20}availab", re.IGNORECASE)),
    ("key_resources", re.compile(r"key\s+resources?\s+table", re.IGNORECASE)),
    ("star_methods", re.compile(r"\bstar\s*\W?\s*methods\b", re.IGNORECASE)),
    ("resource_availability", re.compile(r"resource\b[\w\s]{0,20}availab", re.IGNORECASE)),
)

# File-extension -> coarse file_type for supplement hrefs.
_EXT_RE = re.compile(r"\.([a-z0-9]{1,5})(?:$|\?)", re.IGNORECASE)


@dataclass
class JATSResult:
    assets: list[ResearchAsset] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)  # canonical name -> plain text
    supplement_labels: list[str] = field(default_factory=list)  # labels seen on supp material
    element_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class JATSDocument:
    """A reading-oriented view of an article's JATS XML (for agent-native full text)."""

    title: str = ""
    abstract: str = ""
    sections: list = field(default_factory=list)   # [{"heading","level","text"}]
    figures: list = field(default_factory=list)     # [{"label","caption"}]
    tables: list = field(default_factory=list)       # [{"label","caption"}]
    methods: str = ""
    data_availability: str = ""
    code_availability: str = ""


_METHODS_RE = re.compile(r"\b(star\W*)?methods\b|materials and methods", re.IGNORECASE)


def _children_local(el: ET.Element, name: str) -> list:
    return [c for c in list(el) if _local(c.tag) == name]


def _first_local(root: ET.Element, name: str) -> Optional[ET.Element]:
    for e in root.iter():
        if _local(e.tag) == name:
            return e
    return None


def _walk_secs(parent: ET.Element, level: int, out: list) -> None:
    """Flatten nested <sec> into an ordered [{heading, level, text}] list (depth = level)."""
    for sec in _children_local(parent, "sec"):
        title_el = next((c for c in list(sec) if _local(c.tag) == "title"), None)
        heading = _text(title_el) if title_el is not None else ""
        paras = [_text(p) for p in list(sec) if _local(p.tag) in ("p", "list", "statement")]
        text = "\n\n".join(t for t in paras if t)
        out.append({"heading": heading, "level": level, "text": text})
        _walk_secs(sec, level + 1, out)


def parse_document(xml_text: str) -> Optional[JATSDocument]:
    """Parse article JATS XML into a structured, reading-oriented document. None if unparseable.

    Reuses the namespace-agnostic ``_local``/``_text`` helpers. Captures title + abstract from
    ``<front>``, the ordered ``<body>`` section tree (with nesting depth), figure/table captions,
    a methods section, and data/code availability (via ``_SECTION_KEYWORDS``).
    """
    if not xml_text or not xml_text.strip():
        return None
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    doc = JATSDocument()
    title_el = _first_local(root, "article-title")
    if title_el is not None:
        doc.title = _text(title_el)
    abstract_el = _first_local(root, "abstract")
    if abstract_el is not None:
        doc.abstract = _text(abstract_el)

    body = _first_local(root, "body")
    if body is not None:
        _walk_secs(body, 1, doc.sections)

    for fig in (e for e in root.iter() if _local(e.tag) == "fig"):
        label = next((_text(c) for c in list(fig) if _local(c.tag) == "label"), "")
        cap = next((_text(c) for c in list(fig) if _local(c.tag) == "caption"), "")
        doc.figures.append({"label": label, "caption": cap})
    for tw in (e for e in root.iter() if _local(e.tag) == "table-wrap"):
        label = next((_text(c) for c in list(tw) if _local(c.tag) == "label"), "")
        cap = next((_text(c) for c in list(tw) if _local(c.tag) == "caption"), "")
        doc.tables.append({"label": label, "caption": cap})

    # Methods + availability: scan <sec> and <notes> (publishers like Nature put data/code
    # availability in <notes notes-type="data-availability">, not a titled <sec>). Match on the
    # element's heading text AND its sec-type/notes-type attribute.
    for el in (e for e in root.iter() if _local(e.tag) in ("sec", "notes")):
        title_el = next((c for c in list(el) if _local(c.tag) == "title"), None)
        heading = _text(title_el) if title_el is not None else ""
        attr_type = " ".join(v for k, v in el.attrib.items()
                             if _local(k).lower() in ("sec-type", "notes-type"))
        probe = f"{heading} {attr_type}"
        if not probe.strip():
            continue
        if not doc.methods and _METHODS_RE.search(probe):
            doc.methods = _text(el)
        for canon, rx in _SECTION_KEYWORDS:
            if rx.search(probe) and canon in ("data_availability", "code_availability"):
                if not getattr(doc, canon, None):
                    setattr(doc, canon, _text(el))
    return doc


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _href(el: ET.Element) -> Optional[str]:
    for k, v in el.attrib.items():
        if _local(k).lower() == "href" and v:
            return v.strip()
    return None


def _text(el: ET.Element) -> str:
    return " ".join(t.strip() for t in el.itertext() if t and t.strip())


def _file_type_from_href(href: Optional[str]) -> Optional[str]:
    if not href:
        return None
    m = _EXT_RE.search(href.split("/")[-1])
    return m.group(1).lower() if m else None


class JATSAssetParser:
    def __init__(self, miner: Optional[AccessionRepositoryMiner] = None) -> None:
        self.miner = miner or AccessionRepositoryMiner()

    def parse(self, xml_text: str, article_id: str, base_url: Optional[str] = None) -> JATSResult:
        result = JATSResult()
        if not xml_text or not xml_text.strip():
            return result
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return result

        seen_keys: set[str] = set()
        for el, path in self._walk(root):
            tag = _local(el.tag)
            result.element_counts[tag] = result.element_counts.get(tag, 0) + 1

            if tag in ("supplementary-material", "inline-supplementary-material"):
                self._handle_supplement(el, path, article_id, base_url, result, seen_keys)
            elif tag == "media" and self._is_standalone_media(el):
                self._handle_media(el, path, article_id, base_url, result, seen_keys)
            elif tag in ("ext-link", "related-object", "uri"):
                self._handle_link(el, path, article_id, base_url, result, seen_keys)
            elif tag == "custom-meta":
                self._handle_custom_meta(el, path, article_id, base_url, result, seen_keys)
            elif tag == "sec":
                self._handle_section(el, path, result)
        return result

    # -- element handlers ----------------------------------------------------------
    def _handle_supplement(self, el, path, article_id, base_url, result, seen_keys) -> None:
        label = self._label(el)
        if label:
            result.supplement_labels.append(label)
        href = _href(el)
        if href is None:
            media = self._find_child(el, "media")
            href = _href(media) if media is not None else None
        title = self._caption(el) or label
        asset_type = _classify_supplement_type(f"{label or ''} {title or ''} {href or ''}")
        self._emit_file(article_id, href, base_url, label, title, asset_type, path,
                        "supplementary-material", result, seen_keys)

    def _handle_media(self, el, path, article_id, base_url, result, seen_keys) -> None:
        href = _href(el)
        label = self._label(el)
        title = self._caption(el) or label
        self._emit_file(article_id, href, base_url, label, title, "supplement", path,
                        "media", result, seen_keys)

    def _handle_link(self, el, path, article_id, base_url, result, seen_keys) -> None:
        href = _href(el) or (_text(el) if _local(el.tag) == "uri" else None)
        if not href:
            return
        # Classify via the accession/repository registry (github/zenodo/geo/... URLs).
        hits = self.miner.mine_text(href, "jats")
        if hits:
            hit = hits[0]
            key = f"{hit['family']}:{hit['accession']}"
            if key in seen_keys:
                return
            seen_keys.add(key)
            ev = AssetEvidence(source="jats", detail=f"<{_local(el.tag)}> {hit['spec']}",
                               locator=path, url=href, confidence=0.85)
            result.assets.append(ResearchAsset(
                asset_id=asset_id_for(article_id, hit["asset_type"], key),
                parent_article_id=article_id, label=hit["accession"], title=self._label(el),
                asset_type=hit["asset_type"], url=hit["url"], source="jats",
                file_type=hit["file_type"], accession=hit["accession"],
                access_status=hit["access_status"], confidence=0.85, evidence=[ev],
                canonical_url=canonical_url(hit["url"]),
            ))

    def _handle_custom_meta(self, el, path, article_id, base_url, result, seen_keys) -> None:
        # custom-meta sometimes carries a data/code availability URL as meta-value.
        value = None
        for child in el:
            if _local(child.tag) == "meta-value":
                value = _href(child) or _text(child)
        if value and value.startswith("http"):
            self._handle_link_value(value, path, article_id, result, seen_keys)

    def _handle_link_value(self, href, path, article_id, result, seen_keys) -> None:
        hits = self.miner.mine_text(href, "jats")
        if not hits:
            return
        hit = hits[0]
        key = f"{hit['family']}:{hit['accession']}"
        if key in seen_keys:
            return
        seen_keys.add(key)
        ev = AssetEvidence(source="jats", detail=f"<custom-meta> {hit['spec']}",
                           locator=path, url=href, confidence=0.7)
        result.assets.append(ResearchAsset(
            asset_id=asset_id_for(article_id, hit["asset_type"], key),
            parent_article_id=article_id, label=hit["accession"], asset_type=hit["asset_type"],
            url=hit["url"], source="jats", file_type=hit["file_type"], accession=hit["accession"],
            access_status=hit["access_status"], confidence=0.7, evidence=[ev],
            canonical_url=canonical_url(hit["url"]),
        ))

    def _handle_section(self, el, path, result) -> None:
        title_el = self._find_child(el, "title")
        if title_el is None:
            return
        title = _text(title_el)
        matches = [name for name, rx in _SECTION_KEYWORDS if rx.search(title)]
        if not matches:
            return
        # Store the section's body text (everything except the title element) under every
        # matching name — "Data and Code Availability" populates both sections.
        body = " ".join(
            _text(child) for child in el if _local(child.tag) != "title"
        ).strip()
        for name in matches:
            result.sections.setdefault(name, body or _text(el))

    # -- helpers -------------------------------------------------------------------
    def _emit_file(self, article_id, href, base_url, label, title, asset_type, path,
                   element, result, seen_keys) -> None:
        if not href:
            return
        url = urljoin(base_url, href) if base_url and not href.startswith("http") else href
        key = f"jats_file:{canonical_url(url) or url}"
        if key in seen_keys:
            return
        seen_keys.add(key)
        ev = AssetEvidence(source="jats", detail=f"<{element}>", locator=path, url=url,
                           confidence=0.95)
        result.assets.append(ResearchAsset(
            asset_id=asset_id_for(article_id, asset_type, canonical_url(url) or url),
            parent_article_id=article_id, label=label, title=title, asset_type=asset_type,
            url=url, source="jats", file_type=_file_type_from_href(href),
            access_status="open", confidence=0.95, evidence=[ev],
            normalized_filename=filename_from_url(url), canonical_url=canonical_url(url),
        ))

    @staticmethod
    def _label(el: ET.Element) -> Optional[str]:
        for child in el:
            if _local(child.tag) == "label":
                t = _text(child)
                if t:
                    return t
        return None

    @staticmethod
    def _caption(el: ET.Element) -> Optional[str]:
        for child in el:
            if _local(child.tag) in ("caption", "title"):
                t = _text(child)
                if t:
                    return t
        return None

    @staticmethod
    def _find_child(el: ET.Element, local_name: str) -> Optional[ET.Element]:
        for child in el:
            if _local(child.tag) == local_name:
                return child
        return None

    @staticmethod
    def _is_standalone_media(el: ET.Element) -> bool:
        """A media element worth surfacing on its own (has an href, supplementary mimetype)."""
        href = _href(el)
        if not href:
            return False
        mimetype = el.attrib.get("mimetype", "") or el.attrib.get("mime-subtype", "")
        # Skip inline figure graphics (image/*) unless they are clearly downloadable data.
        return not mimetype.startswith("image")

    @staticmethod
    def _walk(root: ET.Element) -> Iterator[tuple[ET.Element, str]]:
        """Yield (element, path) with 1-based positional indices per local tag name."""
        def rec(el: ET.Element, prefix: str) -> Iterator[tuple[ET.Element, str]]:
            counts: dict[str, int] = {}
            for child in el:
                lt = _local(child.tag)
                counts[lt] = counts.get(lt, 0) + 1
                path = f"{prefix}/{lt}[{counts[lt]}]"
                yield child, path
                yield from rec(child, path)

        yield root, "/" + _local(root.tag)
        yield from rec(root, "/" + _local(root.tag))


def _classify_supplement_type(text: str) -> str:
    t = text.lower()
    if "source data" in t:
        return "source_data"
    if "extended data" in t:
        return "extended_data"
    if "key resource" in t:
        return "key_resources"
    return "supplement"
