"""Stage D (audit) — curation completeness reconciliation over the human-facing curated tree.

After ``curate.build_curated_tree`` lays files into category folders, the deterministic gap list
(from ``completeness.compute_gaps``) is noisy: it over-counts figure sub-panels ("Extended Data
Fig 10a..k") and items bundled inside a file we already have ("Supplementary Tables" workbook;
per-figure "Source Data"). This module reconciles each gap against what is *actually present in
curated/*, classifying it as:

  - present   — we have it (a sub-panel of, or bundled in, a file we have)  -> drop the false gap
  - misnamed  — present but the curated name should match the journal label -> rename
  - misplaced — present but in the wrong category folder                    -> move
  - missing   — genuinely not fetched                                       -> keep as a real gap

A deterministic object-key pass runs first (figure/table number + extended-data flag, ignoring
panel letters and source-data-vs-figure distinctions, plus bundle awareness), which collapses the
bulk of the noise offline. An optional, budgeted LLM pass adjudicates whatever remains and proposes
journal-consistent names. The LLM is advisory and grounded: a rename/move is applied only to a file
that already exists in the curated tree. The human's entry point is the curated folder, so fixes are
applied there and summarized in INDEX.md + AUDIT.md.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from . import prompts
from .context import ContextBundle
from .schemas import CurationAuditResult

_ALNUM = re.compile(r"[^a-z0-9]+")
_NUM = re.compile(r"\d+")
_VALID_CATEGORIES = {"1_full_text", "2_supplemental_materials", "3_data", "4_figures",
                     "5_tables", "6_additional_data"}


def _obj_key(text: Optional[str]):
    """Map a label/filename to a coarse object key (extended?, 'fig'|'table', number).

    Panel letters and the source-data-vs-figure distinction are intentionally dropped: any
    deliverable about "Extended Data Fig 10" (the image OR its source data) covers a mention of
    "Extended Data Fig 10a". Returns ``(key, bundle)`` where bundle is 'table' for a plural
    "Supplementary Tables" workbook (which covers any single table mention).
    """
    t = _ALNUM.sub(" ", (text or "").lower()).strip()
    if not t:
        return None, None
    extended = any(k in t for k in ("extended data", "ext data", "extdata", "extdatafig"))
    is_table = "tab" in t
    is_fig = "fig" in t
    kind = "table" if is_table else ("fig" if is_fig else None)
    if kind is None:
        return None, None
    nums = _NUM.findall(t)
    num = int(nums[-1]) if nums else None
    bundle = "table" if (kind == "table" and "tables" in t and num is None) else None
    return (extended, kind, num), bundle


def _coverage(entries: list[dict]):
    """What objects the curated files cover: a set of object keys + present bundles."""
    objs: set = set()
    bundles: set = set()
    for e in entries:
        for src in (e.get("label"), e.get("file")):
            key, bundle = _obj_key(src)
            if key and key[2] is not None:
                objs.add(key)
            if bundle:
                bundles.add(bundle)
    return objs, bundles


def reconcile_deterministic(gaps: list, entries: list[dict]):
    """Split gaps into (present, residual) by object-key coverage of the curated files.

    ``present`` = false positives a curated file already covers; ``residual`` = everything the
    deterministic pass can't vouch for (handed to the LLM, or reported as real gaps).
    """
    objs, bundles = _coverage(entries)
    present: list = []
    residual: list = []
    for g in gaps:
        label = getattr(g, "missing_label", None)
        if not label:                       # asset-type gaps (e.g. missing article) aren't panel noise
            residual.append(g)
            continue
        key, _ = _obj_key(label)
        covered = bool(key and key[2] is not None and key in objs)
        if not covered and key and key[1] == "table" and "table" in bundles:
            covered = True                  # a Supplementary Tables workbook covers a table mention
        (present if covered else residual).append(g)
    return present, residual


# --------------------------------------------------------------------------------------
# Optional LLM adjudication of the residual gaps
# --------------------------------------------------------------------------------------
def _entry_line(e: dict) -> str:
    return (f"{e.get('category', '')} | {e.get('curated_name', '')} | "
            f"{e.get('file', '')} | {e.get('label', '')}")


def run_llm_audit(client, study, residual_gaps: list, entries: list[dict],
                  snippet_dir: Optional[Path] = None) -> Optional[CurationAuditResult]:
    """One budgeted, cached structured call adjudicating the residual gaps. ``None`` on skip."""
    if not client or not getattr(client, "available", False) or "audit" not in client.stages:
        return None
    if not residual_gaps:
        return None
    gap_labels = [getattr(g, "missing_label", None) or getattr(g, "missing_asset_type", None) or "?"
                  for g in residual_gaps]
    curated = "\n".join(_entry_line(e) for e in entries) or "(none)"
    facts = (f"study_id={getattr(study, 'study_id', '?')} "
             f"doi={getattr(study, 'doi', None) or '—'} "
             f"title={getattr(study, 'title', None) or '—'}")
    gaps_text = "\n".join(f"- {g}" for g in gap_labels)
    bundle = ContextBundle(stage="audit", payload={
        "model": client.model, "gaps": gap_labels, "curated": [_entry_line(e) for e in entries]})
    user = prompts.build_audit_user(facts, gaps_text, curated)
    return client.complete_structured(
        stage="audit", prompt_version=prompts.AUDIT_PROMPT_VERSION,
        context_version=bundle.context_version, context_hash=bundle.context_hash,
        system=prompts.AUDIT_SYSTEM, user=user, schema=CurationAuditResult,
        study_id=getattr(study, "study_id", "study"), snippet_dir=snippet_dir)


# --------------------------------------------------------------------------------------
# Apply fixes to the curated tree
# --------------------------------------------------------------------------------------
def _entries_from_rows(rows: dict, root: Path) -> list[dict]:
    out: list[dict] = []
    for cat, items in rows.items():
        for r in items:
            out.append({"category": cat, "curated_name": r.get("curated_name"),
                        "file": r.get("file"), "label": r.get("label"),
                        "asset_type": r.get("asset_type"), "_row": r})
    return out


def _find_entry(entries: list[dict], matched: str) -> Optional[dict]:
    if not matched:
        return None
    m = matched.strip().lower()
    for e in entries:
        if (e.get("curated_name") or "").lower() == m or (e.get("file") or "").lower() == m:
            return e
    return None


def _unique_name(name: str, used: set) -> str:
    stem, ext = os.path.splitext(name)
    out, i = name, 2
    while out.lower() in used:
        out, i = f"{stem} ({i}){ext}", i + 1
    used.add(out.lower())
    return out


def apply_audit(result: CurationAuditResult, entries: list[dict], rows: dict, root: Path):
    """Apply LLM verdicts to the curated tree. Returns (present_labels, renamed, moved, missing)."""
    from ..curate import compose_curated_name  # lazy import to avoid a cycle

    present: list = []
    renamed: list = []
    moved: list = []
    missing_labels: set = set()
    used = {cat: {(r.get("curated_name") or "").lower() for r in items}
            for cat, items in rows.items()}

    for item in (result.items if result else []):
        verdict = (item.verdict or "").strip().lower()
        if verdict == "missing":
            missing_labels.add(item.gap_label)
            continue
        entry = _find_entry(entries, item.matched_file)
        if entry is None:                              # ungrounded -> treat as still-missing
            missing_labels.add(item.gap_label)
            continue
        if verdict == "present":
            present.append((item.gap_label, entry.get("curated_name")))
        elif verdict == "misnamed" and item.correct_label:
            cat = entry["category"]
            new_name = compose_curated_name(item.correct_label, entry["file"])
            new_name = _unique_name(new_name, used[cat])
            old_name = entry["curated_name"]
            if new_name != old_name:
                try:
                    os.rename(root / cat / old_name, root / cat / new_name)
                except OSError:
                    continue
                entry["_row"]["curated_name"] = new_name
                entry["_row"]["label"] = item.correct_label
                entry["curated_name"] = new_name
                renamed.append((old_name, new_name))
            present.append((item.gap_label, new_name))
        elif verdict == "misplaced" and item.correct_category in _VALID_CATEGORIES:
            old_cat = entry["category"]
            new_cat = item.correct_category
            if new_cat != old_cat:
                name = entry["curated_name"]
                name = _unique_name(name, used.setdefault(new_cat, set()))
                (root / new_cat).mkdir(parents=True, exist_ok=True)
                try:
                    os.rename(root / old_cat / entry["curated_name"], root / new_cat / name)
                except OSError:
                    continue
                rows[old_cat].remove(entry["_row"])
                entry["_row"]["curated_name"] = name
                rows.setdefault(new_cat, []).append(entry["_row"])
                entry["category"] = new_cat
                entry["curated_name"] = name
                moved.append((entry["file"], old_cat, new_cat))
            present.append((item.gap_label, entry["curated_name"]))
    return present, renamed, moved, missing_labels


def audit_curation(*, describer, study, gaps: list, rows: dict, root: Path,
                   snippet_dir: Optional[Path] = None, log=None) -> dict:
    """Reconcile gaps against the curated tree (deterministic + optional LLM); apply fixes.

    Returns a summary dict: ``false_gaps`` collapsed deterministically, LLM ``renamed``/``moved``/
    ``present``, and ``real_gaps`` — the AssetGaps that genuinely remain (for INDEX/AUDIT + escalation).
    """
    entries = _entries_from_rows(rows, root)
    det_present, residual = reconcile_deterministic(gaps, entries)

    client = getattr(describer, "llm", None)
    use_llm = bool(getattr(describer, "use_llm", False))
    result = run_llm_audit(client, study, residual, entries, snippet_dir) if use_llm else None

    llm_present, renamed, moved, missing_labels = apply_audit(result, entries, rows, root)
    llm_present_labels = {p[0] for p in llm_present}

    real_gaps = [g for g in residual
                 if (getattr(g, "missing_label", None) or getattr(g, "missing_asset_type", None))
                 not in llm_present_labels
                 and (not result or (getattr(g, "missing_label", None) in missing_labels
                                     or getattr(g, "missing_asset_type", None) in missing_labels))]
    # When the LLM didn't run, residual gaps that weren't collapsed deterministically remain real.
    if not result:
        real_gaps = residual

    summary = {
        "n_input_gaps": len(gaps),
        "false_gaps_deterministic": len(det_present),
        "llm_present": [{"gap": g, "file": f} for g, f in llm_present],
        "renamed": [{"from": a, "to": b} for a, b in renamed],
        "moved": [{"file": f, "from": a, "to": b} for f, a, b in moved],
        "real_gaps": real_gaps,
        "n_real_gaps": len(real_gaps),
        "llm_used": result is not None,
    }
    if log is not None:
        try:
            log.log(event="curation_audited", study_id=getattr(study, "study_id", "?"),
                    n_input=len(gaps), collapsed_deterministic=len(det_present),
                    renamed=len(renamed), moved=len(moved), real_gaps=len(real_gaps),
                    llm_used=result is not None)
        except Exception:  # noqa: BLE001
            pass
    return summary


def render_audit_md(study, summary: dict) -> str:
    """A standalone AUDIT.md documenting the reconciliation for the human reader."""
    out = [f"# Curation audit — {getattr(study, 'study_id', '?')}", "",
           f"- Input gaps (deterministic detector): **{summary['n_input_gaps']}**",
           f"- Collapsed as false positives (sub-panels / bundled / present): "
           f"**{summary['false_gaps_deterministic'] + len(summary['llm_present'])}**",
           f"- Genuinely missing after audit: **{summary['n_real_gaps']}**",
           f"- LLM adjudication used: {summary['llm_used']}", ""]
    if summary["renamed"]:
        out += ["## Renamed to match journal labels", ""]
        out += [f"- `{r['from']}` → `{r['to']}`" for r in summary["renamed"]] + [""]
    if summary["moved"]:
        out += ["## Moved to the correct category", ""]
        out += [f"- `{m['file']}`: {m['from']} → {m['to']}" for m in summary["moved"]] + [""]
    if summary["llm_present"]:
        out += ["## Confirmed already present (no fetch needed)", ""]
        out += [f"- {p['gap']} — covered by `{p['file']}`" for p in summary["llm_present"][:100]] + [""]
    real = summary["real_gaps"]
    out += [f"## Genuinely missing ({len(real)})", ""]
    if not real:
        out.append("_none — every detected gap is accounted for._")
    else:
        for g in real[:100]:
            what = (getattr(g, "missing_label", None) or getattr(g, "missing_asset_type", None)
                    or "?")
            out.append(f"- [{getattr(g, 'severity', '?')}] {what} — {getattr(g, 'detail', '')}")
    out.append("")
    return "\n".join(out)
