#!/usr/bin/env python3
"""Build a *stratified, disjoint* gold set + ICL exemplar set from the screens spreadsheet.

Both sets are balanced across screen *type* (CRISPR-KO / CRISPRa-i / RNAi / knock-in /
ORF-cDNA / genetics-sequencing / other) so the in-context-learning exemplars represent the
same distribution as the evaluation gold set — a fair test, with no overlap (no leakage).

- GOLD (default 30): drawn id-first (DOI/PMID present) so recall matching is robust.
- ICL  (default 50): the remaining studies; titles are enough, so it is padded with clean
  T-cell screen titles from the later (unlinked) rows to reach the target.

Outputs:
    gold_balanced.json                 (for --gold)
    config/exemplar_studies.yaml       (in-context exemplars; overwrites)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
import yaml

_PMID = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", re.IGNORECASE)
_PMCID = re.compile(r"(PMC\d+)", re.IGNORECASE)
_DOI = re.compile(r"10\.\d{4,9}/[^\s?#\"<>]+", re.IGNORECASE)
_YEAR_PREFIX = re.compile(r'^\s*\d{4}\s*-\s*"?')  # strip '2023- "' style prefixes
_TCELL = re.compile(r"\b(t[- ]?cell|cd4|cd8|treg|tcr|car[- ]?t|jurkat|t-?all|lymphoma|tfh|th17|thymocyte)",
                    re.IGNORECASE)


def ids_from_url(url: str) -> dict:
    out: dict = {}
    if not url:
        return out
    if (m := _PMID.search(url)):
        out["pmid"] = m.group(1)
    if (m := _PMCID.search(url)):
        out["pmcid"] = m.group(1)
    if (m := _DOI.search(url)):
        out["doi"] = m.group(0).rstrip(").")
    return out


def categorize(manip: str, editing: str, title: str) -> str:
    text = f"{manip} {editing} {title}".lower()
    if any(k in text for k in ("shrna", "rna interference", "rnai", "knockdown", "mirna")):
        return "rnai"
    if "crispri" in text or "crispra" in text or "activation and interference" in text:
        return "crispr_activation"
    if any(k in text for k in ("knock-in", "knockin", "pooked ki", "pooled ki", "sleeping beauty",
                               "synthetic gene", "knock in", "car signalling", "car signaling")):
        return "knockin_synthetic"
    if any(k in text for k in ("somatic mutation", "germline", "sequencing", "mutational spectrum",
                               "genetic alterations", "fusion genes", "genomic analyses", "mutation analysis")):
        return "genetics_sequencing"
    if any(k in text for k in ("cdna", "overexpression", "orf", "retroviral", "lentiviral")):
        return "orf_cdna"
    if "crispr" in text or "cas9" in text or "cas12" in text or "knockout" in text:
        return "crispr_ko"
    return "other"


def collect(ws, start, end, require_link):
    out, seen = [], set()
    for r in range(start, end + 1):
        ref = ws.cell(r, 3).value
        if not (ref and str(ref).strip()):
            continue
        title = _YEAR_PREFIX.sub("", str(ref).strip()).strip().strip('"').strip()
        if len(title) < 12 or title.lower() in seen:
            continue
        cell = ws.cell(r, 4)
        url = cell.hyperlink.target if cell.hyperlink else (str(cell.value) if cell.value else "")
        if require_link and not (url and url.startswith("http")):
            continue
        if not require_link and not _TCELL.search(title):
            continue  # padding rows must be clearly T-cell
        seen.add(title.lower())
        ids = ids_from_url(url or "")
        out.append({
            "title": title, **ids, "link": url,
            "_has_id": bool(ids),
            "_cat": categorize(str(ws.cell(r, 10).value or ""), str(ws.cell(r, 11).value or ""), title),
        })
    return out, seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx")
    ap.add_argument("--sheet", default="T Cells")
    ap.add_argument("--gold-n", type=int, default=30)
    ap.add_argument("--icl-n", type=int, default=50)
    ap.add_argument("--curated-rows", default="3-88", help="row range with links (gold pool).")
    ap.add_argument("--pad-rows", default="89-130", help="extra rows (title-only) to pad ICL.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gold-out", type=Path, default=Path("gold_balanced.json"))
    ap.add_argument("--icl-out", type=Path, default=Path("config/exemplar_studies.yaml"))
    a = ap.parse_args(argv)

    ws = openpyxl.load_workbook(a.xlsx)[a.sheet]
    cs, ce = (int(x) for x in a.curated_rows.split("-"))
    ps, pe = (int(x) for x in a.pad_rows.split("-"))
    curated, seen = collect(ws, cs, ce, require_link=True)
    pad, _ = collect(ws, ps, pe, require_link=False)
    pad = [p for p in pad if p["title"].lower() not in seen]

    rng = random.Random(a.seed)

    # Stratified split of the curated pool: id-bearing first into gold, proportional per category.
    by_cat = defaultdict(list)
    for s in curated:
        by_cat[s["_cat"]].append(s)
    total = len(curated)
    gold, icl = [], []
    for cat, members in by_cat.items():
        rng.shuffle(members)
        members.sort(key=lambda s: not s["_has_id"])  # id-bearing first (stable after shuffle)
        g = round(len(members) * a.gold_n / total)
        gold.extend(members[:g])
        icl.extend(members[g:])

    # Exact totals: trim/extend gold to gold_n (prefer id-bearing), rest to ICL.
    gold.sort(key=lambda s: not s["_has_id"])
    while len(gold) > a.gold_n:
        icl.append(gold.pop())
    while len(gold) < a.gold_n and icl:
        # move an id-bearing back to gold if possible
        idx = next((i for i, s in enumerate(icl) if s["_has_id"]), 0)
        gold.append(icl.pop(idx))

    # Pad ICL up to icl_n with clean title-only T-cell rows.
    rng.shuffle(pad)
    for s in pad:
        if len(icl) >= a.icl_n:
            break
        icl.append(s)
    icl = icl[:a.icl_n]

    # Write gold (ids + title) and ICL (title + link).
    def clean(s):
        return {k: s[k] for k in ("title", "doi", "pmid", "pmcid", "link") if s.get(k)}
    a.gold_out.write_text(json.dumps([clean(s) for s in gold], indent=2), encoding="utf-8")
    a.icl_out.write_text(
        yaml.safe_dump({"exemplar_studies": [{"title": s["title"], "link": s.get("link", "")}
                                             for s in icl]}, sort_keys=False, allow_unicode=True),
        encoding="utf-8")

    print(f"GOLD: {len(gold)} ({sum(s['_has_id'] for s in gold)} with id) -> {a.gold_out}")
    print(f"ICL:  {len(icl)} ({sum(s.get('_has_id', False) for s in icl)} with id) -> {a.icl_out}")
    print("\nType balance (gold | icl):")
    gc, ic = Counter(s["_cat"] for s in gold), Counter(s.get("_cat", "other") for s in icl)
    for cat in sorted(set(gc) | set(ic)):
        print(f"  {cat:22s} {gc.get(cat,0):2d} | {ic.get(cat,0):2d}")
    overlap = {s["title"].lower() for s in gold} & {s["title"].lower() for s in icl}
    print(f"\noverlap (must be 0): {len(overlap)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
