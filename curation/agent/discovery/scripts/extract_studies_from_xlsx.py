#!/usr/bin/env python3
"""Extract studies from the 'T Cell Screens Database' spreadsheet.

Used to build two disjoint study sets from the same sheet:
  * a GOLD set (for `--gold`, evaluation), as JSON with mined ids + title, and
  * an EXEMPLAR set (in-context-learning examples for the LLM), as a YAML
    `exemplar_studies:` block to paste into config/llm_query_expansion.yaml.

Each data row -> one study: Reference column = title, the Link column's *embedded hyperlink*
= a PubMed/PMC/DOI/publisher URL we mine for an identifier. Rows whose link carries no
resolvable id keep only the title (still matchable by normalized title).

Examples:
    # gold = first 50 rows
    python scripts/extract_studies_from_xlsx.py "DB.xlsx" --end-row 52 --format json --out gold.json
    # exemplars = rows 54-88
    python scripts/extract_studies_from_xlsx.py "DB.xlsx" --start-row 54 --end-row 88 \
        --format yaml --out config/exemplar_studies_block.yaml
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import openpyxl
import yaml

_PMID = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", re.IGNORECASE)
_PMCID = re.compile(r"(PMC\d+)", re.IGNORECASE)
_DOI = re.compile(r"10\.\d{4,9}/[^\s?#\"<>]+", re.IGNORECASE)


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx")
    ap.add_argument("--sheet", default="T Cells")
    ap.add_argument("--header-row", type=int, default=2, help="1-based header row.")
    ap.add_argument("--start-row", type=int, default=None, help="1-based first data row.")
    ap.add_argument("--end-row", type=int, default=None, help="1-based last data row (inclusive).")
    ap.add_argument("--limit", type=int, default=None, help="Max studies (after --start-row).")
    ap.add_argument("--ref-col", type=int, default=3, help="1-based Reference (title) column.")
    ap.add_argument("--link-col", type=int, default=4, help="1-based Link column.")
    ap.add_argument("--format", choices=["json", "yaml"], default="json")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    ws = openpyxl.load_workbook(a.xlsx)[a.sheet]
    start = a.start_row or (a.header_row + 1)
    end = a.end_row or ws.max_row

    studies, seen = [], set()
    row = start
    while row <= end and (a.limit is None or len(studies) < a.limit):
        ref = ws.cell(row, a.ref_col).value
        if ref and str(ref).strip():
            title = str(ref).strip()
            if title.lower() not in seen:        # de-dupe same-paper rows
                seen.add(title.lower())
                cell = ws.cell(row, a.link_col)
                url = cell.hyperlink.target if cell.hyperlink else (
                    str(cell.value) if cell.value else "")
                studies.append({"title": title, **ids_from_url(url or ""), "link": url})
        row += 1

    if a.format == "json":
        a.out.write_text(json.dumps(studies, indent=2), encoding="utf-8")
    else:
        block = {"exemplar_studies": [{"title": s["title"], "link": s.get("link", "")}
                                      for s in studies]}
        a.out.write_text(yaml.safe_dump(block, sort_keys=False, allow_unicode=True), encoding="utf-8")

    n_id = sum(1 for s in studies if {"pmid", "pmcid", "doi"} & set(s))
    print(f"Wrote {len(studies)} studies to {a.out} ({a.format}); "
          f"{n_id} with a resolvable id, {len(studies) - n_id} title-only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
