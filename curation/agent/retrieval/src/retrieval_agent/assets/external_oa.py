"""Unpaywall + OpenAlex open-access resolvers (cheap metadata resolvers in the waterfall).

Both are best-effort: they enrich the candidate set with open-access PDF/landing locations and
license signals for a DOI. Failures (no email, network error, no record) return ``[]`` so the
waterfall degrades gracefully. They are placed *after* PMC OA / Crossref in the waterfall.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url


def _http_get_json(http, url: str, params: Optional[dict], namespace: str):
    try:
        data, _ = http.get_json(url, params=params, namespace=namespace)
        return data
    except Exception:  # noqa: BLE001 - resolver must never abort the waterfall
        return None


def resolve_unpaywall(http, article_id: str, doi: str,
                      email: Optional[str] = None) -> list[ResearchAsset]:
    """Query Unpaywall for OA locations. Needs an email (Unpaywall API requirement)."""
    if not doi:
        return []
    email = email or os.environ.get("RETRIEVAL_AGENT_EMAIL")
    if not email:
        return []
    data = _http_get_json(http, f"https://api.unpaywall.org/v2/{doi}",
                          {"email": email}, "unpaywall")
    if not isinstance(data, dict):
        return []
    license_name = data.get("best_oa_location", {}).get("license") if data.get("best_oa_location") else None
    assets: list[ResearchAsset] = []
    locations = list(data.get("oa_locations") or [])
    if data.get("best_oa_location"):
        locations = [data["best_oa_location"]] + locations
    for loc in locations:
        url = loc.get("url_for_pdf") or loc.get("url")
        if not url:
            continue
        assets.append(_oa_asset(article_id, url, "unpaywall", license_name or loc.get("license")))
    return _dedup_assets(assets)


def resolve_openalex(http, article_id: str, doi: str) -> list[ResearchAsset]:
    """Query OpenAlex for the work's OA locations + license."""
    if not doi:
        return []
    data = _http_get_json(http, f"https://api.openalex.org/works/doi:{doi}", None, "openalex")
    if not isinstance(data, dict):
        return []
    assets: list[ResearchAsset] = []
    for loc in _openalex_locations(data):
        url = loc.get("pdf_url") or loc.get("landing_page_url")
        if not url:
            continue
        assets.append(_oa_asset(article_id, url, "openalex", loc.get("license")))
    return _dedup_assets(assets)


def _openalex_locations(data: dict[str, Any]) -> list[dict]:
    locs = []
    for key in ("best_oa_location", "primary_location"):
        if data.get(key):
            locs.append(data[key])
    locs.extend(data.get("locations") or [])
    return locs


def _oa_asset(article_id: str, url: str, source: str, license_name: Optional[str]) -> ResearchAsset:
    is_pdf = url.lower().endswith(".pdf") or "pdf" in url.lower()
    cu = canonical_url(url)
    return ResearchAsset(
        asset_id=asset_id_for(article_id, "article", cu or url),
        parent_article_id=article_id, label="Open-access full text",
        asset_type="article", url=url, source=source,
        file_type="pdf" if is_pdf else "html", access_status="open", license=license_name,
        confidence=0.65, canonical_url=cu,
        evidence=[AssetEvidence(source=source, detail="OA location", url=url, confidence=0.65)],
    )


def _dedup_assets(assets: list[ResearchAsset]) -> list[ResearchAsset]:
    seen: set[str] = set()
    out = []
    for a in assets:
        k = a.canonical_url or a.url or a.asset_id
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out
