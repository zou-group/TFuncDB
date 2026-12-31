"""Data / Code / Resource Availability statement parser.

Turns the free-text availability statements (from JATS sections, the PDF, or HTML) into a
structured, evidence-backed :class:`DataAvailability` record: which repositories hold raw vs
processed data, code repositories, custom databases, accession ids, and whether access is
conditional (embargo, controlled access, on-request, contact-author-required).

Rules + regex today; an LLM extraction layer can be layered on later behind the same output
contract. The accession/repository classification is delegated to the shared
:class:`AccessionRepositoryMiner` so the two stay consistent.
"""

from __future__ import annotations

import re
from typing import Optional

from .accession_miner import AccessionRepositoryMiner
from .models import AssetEvidence, DataAvailability

_URL_RE = re.compile(r"https?://[^\s\"'<>)]+", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"[^.;\n]+[.;\n]?")

# Map miner asset_type -> DataAvailability list field.
_TYPE_TO_FIELD = {
    "raw_data_accession": "raw_data_repository",
    "processed_data_accession": "processed_data_repository",
    "processed_data_repo": "processed_data_repository",
    "code_repository": "code_repository",
    "protocol_repository": "custom_database_url",
    "screen_library": "custom_database_url",
}

_CONTACT_RE = re.compile(
    r"(available|provided|obtained|shared|made available)[^.;\n]{0,60}?"
    r"(upon|on)\s+(reasonable\s+)?request"
    r"|from\s+the\s+(corresponding|lead)\s+(author|contact)",
    re.IGNORECASE,
)
_EMBARGO_RE = re.compile(
    r"(embargo|after\s+publication|will\s+be\s+(made\s+)?(publicly\s+)?available|"
    r"controlled[\s-]access|restricted[\s-]access|data\s+(use|access)\s+agreement|"
    r"upon\s+approval|institutional\s+review)",
    re.IGNORECASE,
)
_CONDITION_HINT_RE = re.compile(
    r"(request|agreement|approval|restricted|controlled|embargo|consent|"
    r"not\s+publicly|subject\s+to|permission)",
    re.IGNORECASE,
)


class DataAvailabilityParser:
    def __init__(self, miner: Optional[AccessionRepositoryMiner] = None) -> None:
        self.miner = miner or AccessionRepositoryMiner()

    def parse(self, text: str, evidence_source: str = "data_availability") -> DataAvailability:
        out = DataAvailability()
        if not text or not text.strip():
            return out

        # 1. Accessions + repository links (classified by the shared miner).
        accs_seen: set[str] = set()
        for hit in self.miner.mine_text(text, evidence_source):
            field = _TYPE_TO_FIELD.get(hit["asset_type"], "custom_database_url")
            target = hit["url"] or hit["accession"]
            getattr(out, field).append(target)
            if hit["accession"] not in accs_seen:
                accs_seen.add(hit["accession"])
                out.accession_ids.append(hit["accession"])
            out.evidence.append(AssetEvidence(
                source="data_availability", detail=f"{hit['spec']} -> {field}",
                locator=evidence_source, snippet=hit["snippet"], confidence=hit["confidence"],
            ))

        # 2. Bare URLs not already captured -> custom database / website.
        classified_urls = {u for f in ("raw_data_repository", "processed_data_repository",
                                       "code_repository", "custom_database_url")
                           for u in getattr(out, f)}
        for m in _URL_RE.finditer(text):
            url = m.group(0).rstrip(".,);")
            if url not in classified_urls and not self.miner.mine_text(url, evidence_source):
                out.custom_database_url.append(url)
                classified_urls.add(url)

        # 3. Conditional-access signals.
        if _CONTACT_RE.search(text):
            out.contact_author_required = True
            out.availability_conditions.append("data available on request from the authors")
        embargo = _EMBARGO_RE.search(text)
        if embargo:
            out.embargo_or_restriction = self._sentence_around(text, embargo.start())
        for sent in _SENTENCE_RE.findall(text):
            s = sent.strip()
            if s and _CONDITION_HINT_RE.search(s) and len(s) < 300:
                cond = s.rstrip(".;")
                if cond not in out.availability_conditions:
                    out.availability_conditions.append(cond)

        # De-duplicate list fields while preserving order.
        for field in ("raw_data_repository", "processed_data_repository", "code_repository",
                      "custom_database_url", "accession_ids"):
            setattr(out, field, _dedup(getattr(out, field)))
        return out

    @staticmethod
    def _sentence_around(text: str, pos: int) -> str:
        start = text.rfind(".", 0, pos) + 1
        end = text.find(".", pos)
        if end == -1:
            end = len(text)
        return text[start:end].strip()


def _dedup(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for it in items:
        seen.setdefault(it, None)
    return list(seen.keys())
