"""The retrieval planner: a gap-triggered agentic loop over agent-native fetch tools.

This is the "LLM-as-brain, deterministic-as-tools" layer. It runs *only* when the deterministic
waterfall leaves a fetch gap (e.g. the manuscript full text was never retrieved). The model
decides which tool to call given the study, the gaps, and the candidate URLs; each tool runs
deterministically and validates its bytes, so the planner can adapt across publishers without
per-site code, while the validator keeps it honest.

The loop is budgeted (via ``LLMClient`` ceilings + ``max_iters``) and writes a full trajectory to
``outputs/snippets/{study_id}/llm_planner.json`` for auditability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ..models import ResearchAsset
from . import prompts
from .tools import FetchTools, persist_recovered, tool_result_block, tool_schemas


def run_planner(
    client,
    study,
    assets: list[ResearchAsset],
    gaps: list,
    http,
    raw_root: Path,
    *,
    harvester=None,
    snippet_dir: Optional[Path] = None,
    log=None,
    max_iters: int = 8,
    max_llm_errors: int = 2,
    reasons: Optional[list] = None,
    miner=None,
    cfg=None,
) -> list[ResearchAsset]:
    """Run the planner loop. Returns newly fetched + validated assets (possibly empty).

    The loop is resilient to a transient LLM/API failure: ``tool_turn`` retries with backoff
    internally, and if it still returns an *error* ``None`` the loop tolerates up to
    ``max_llm_errors`` such failures before giving up — a rate-limit blip mid-plan no longer
    abandons a recovery that was making progress. A ``None`` for a hard reason (budget exhausted /
    client unavailable) stops immediately; there is nothing to retry.
    """
    if not client or not getattr(client, "available", False) or "planner" not in client.stages:
        return []

    tools = tool_schemas(allow_code_exec=getattr(client, "allow_code_exec", False))
    ft = FetchTools(http, study, raw_root, harvester=harvester, log=log, miner=miner, cfg=cfg,
                    allow_code_exec=getattr(client, "allow_code_exec", False))
    user = prompts.build_planner_user(
        facts=_facts(study), gaps=_gaps_text(gaps), candidates=_candidates(study, assets),
        reasons=reasons or [])
    messages: list = [{"role": "user", "content": user}]

    n_iters = 0
    llm_errors = 0
    for _ in range(max_iters):
        resp = client.tool_turn(prompts.PLANNER_SYSTEM, messages, tools)
        if resp is None:
            status = getattr(client, "last_turn_status", "error")
            if status == "error" and llm_errors < max_llm_errors:
                llm_errors += 1
                if log is not None:
                    try:
                        log.log(event="planner_llm_error_retry", study_id=study.study_id,
                                attempt=llm_errors, max_llm_errors=max_llm_errors)
                    except Exception:  # noqa: BLE001
                        pass
                continue          # transient failure (already backed off) — keep reasoning
            break                 # budget/unavailable, or transient retries exhausted
        n_iters += 1
        messages.append({"role": "assistant", "content": resp.content})
        tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if getattr(resp, "stop_reason", None) != "tool_use" or not tool_uses:
            break
        results = [tool_result_block(b.id, ft.dispatch(b.name, dict(b.input))) for b in tool_uses]
        messages.append({"role": "user", "content": results})

    _write_provenance(snippet_dir, study, ft, gaps, n_iters)
    # Record what was recovered so a later run re-adopts these files deterministically (the planner
    # itself is uncached, so this is what keeps replays from re-spending on the LLM).
    persist_recovered(raw_root, study.study_id, ft.collected)
    if log is not None:
        try:
            log.log(event="planner_done", study_id=study.study_id, iterations=n_iters,
                    n_tool_calls=len(ft.calls), n_recovered=len(ft.collected))
        except Exception:  # noqa: BLE001
            pass
    return ft.collected


# -- prompt context ----------------------------------------------------------------
def _facts(study) -> str:
    rows = [("study_id", study.study_id), ("doi", study.doi), ("pmid", study.pmid),
            ("pmcid", study.pmcid), ("title", study.title),
            ("landing_page_url", study.landing_page_url)]
    return "\n".join(f"- {k}: {v}" for k, v in rows if v)


def _gaps_text(gaps: list) -> str:
    out = []
    for g in gaps:
        what = g.missing_label or g.missing_asset_type or "?"
        out.append(f"- [{g.severity}] {what}: {g.detail}")
    return "\n".join(out) or "- (none)"


def _candidates(study, assets: list[ResearchAsset]) -> str:
    """Known full-text/landing URLs to seed the planner (it can also discover more)."""
    seen: dict[str, str] = {}

    def add(url, label):
        if url and url not in seen:
            seen[url] = label

    for a in assets:
        if a.url and (a.asset_type in ("article", "landing_page") or (a.file_type or "") == "pdf"):
            add(a.url, f"{a.asset_type}: {a.label or ''}".strip())
    add(study.landing_page_url, "study landing page")
    add(getattr(study, "publisher_url", None), "publisher url")
    add(getattr(study, "pdf_url", None), "resolved pdf")
    if study.pmcid:
        add(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{study.pmcid}/fullTextXML",
            "Europe PMC fullTextXML (usually open)")
        add(f"https://pmc.ncbi.nlm.nih.gov/articles/{study.pmcid}/", "PMC article page")
    return "\n".join(f"- {url}  ({label})" for url, label in seen.items()) or "- (none known)"


def _write_provenance(snippet_dir, study, ft: FetchTools, gaps, n_iters) -> None:
    if not snippet_dir:
        return
    artifact = {
        "stage": "planner",
        "prompt_version": prompts.PLANNER_PROMPT_VERSION,
        "study_id": study.study_id,
        "iterations": n_iters,
        "gaps_in": [{"what": g.missing_label or g.missing_asset_type, "detail": g.detail}
                    for g in gaps],
        "trajectory": ft.calls,
        "recovered": [{"asset_type": a.asset_type, "file_type": a.file_type, "url": a.url,
                       "size_bytes": a.size_bytes, "local_path": a.local_path}
                      for a in ft.collected],
    }
    try:
        d = Path(snippet_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "llm_planner.json").write_text(json.dumps(artifact, indent=2, default=str),
                                            encoding="utf-8")
    except OSError:
        pass
