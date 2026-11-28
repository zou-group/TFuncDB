"""Source traceability: does a reported effect value actually appear in a source file?

This is the judge-free metric that detects the failure mode the curator exists to prevent: an
earlier pipeline computed 21,748 gene-level effect sizes from raw per-guide counts that the paper
never published, and wrote them into the database with no sign they were derived. A value that
appears nowhere in any source file was computed, not curated, whatever else is true about it.

The index is built once per set of source files and cached (CURATOR_TRACE_CACHE, default
benchmark/runs/trace_cache), because the source spreadsheets are large (Carnevale's is 124 MB).
The cache key includes every source file's name, size and modification time, so changing a
study's sources rebuilds the index instead of reusing a stale one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from pathlib import Path

import pandas as pd

import common as C

CACHE = Path(os.environ.get("CURATOR_TRACE_CACHE", C.BENCH / "runs" / "trace_cache")).expanduser()


def _source_files(study: str, cfg: dict) -> list[Path]:
    out: list[Path] = []
    for src in cfg["studies"][study]["sources"]:
        p = Path(src)
        out += sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p]
    return out


def _signature(files: list[Path]) -> str:
    h = hashlib.sha1()
    for f in files:
        st = f.stat()
        h.update(f"{f.name}|{st.st_size}|{int(st.st_mtime)}\n".encode())
    return h.hexdigest()[:12]


def _keys(x) -> set[str]:
    """A numeric value gets several string forms so that formatting differences (2 vs 2.0,
    1.23e-4 vs 0.000123) do not read as fabrication."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        s = str(x).strip()
        return {s.lower()} if s and len(s) < 64 else set()
    if math.isnan(v) or math.isinf(v):
        return set()
    out = {f"{v:.4g}", f"{v:.6g}"}
    if abs(v) < 1e-4 and v != 0:
        out.add(f"{v:.3e}")
    return out


def build_index(study: str, cfg: dict, *, force: bool = False) -> set[str]:
    files = _source_files(study, cfg)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / f"{study}.{_signature(files)}.json"
    if cache_file.exists() and not force:
        return set(json.loads(cache_file.read_text()))

    idx: set[str] = set()
    for f in files:
        idx |= _index_file(f)
    cache_file.write_text(json.dumps(sorted(idx)))
    return idx


def _read_text_table(path: Path):
    """Delimiter and width are both SNIFFED; neither is assumed from the extension.

    Two traps this exists to avoid, both live in this corpus:
      * Henriksson's `out_screen_*.csv` are SPACE separated with quoted headers despite the
        `.csv` suffix. Read as comma-separated, every row collapses into one long string and
        the file indexes zero values.
      * They are also R `write.table` output: the header has 5 names but each data row has 6
        fields (an unnamed rowname column). With a header-derived width, `on_bad_lines="skip"`
        silently drops EVERY data row.
    Either failure makes a perfectly faithful run look like it fabricated all of its data, so
    the column count is taken as the MAXIMUM seen over a sample of lines, not from the header.
    """
    import csv
    import itertools

    try:
        with open(path, errors="replace") as fh:
            head = [ln.rstrip("\n") for ln in itertools.islice(fh, 200) if ln.strip()]
    except Exception:                                            # noqa: BLE001
        return []
    if not head:
        return []

    def width(sep: str) -> int:
        if sep == "WS":
            return max((len(ln.split()) for ln in head), default=0)
        try:
            return max((len(next(csv.reader([ln], delimiter=sep))) for ln in head), default=0)
        except Exception:                                        # noqa: BLE001
            return 0

    best_sep, best_w = None, 1
    for sep in (",", "\t", ";", "|", "WS"):
        w = width(sep)
        if w > best_w:
            best_sep, best_w = sep, w
    if best_sep is None:
        return []

    try:
        df = pd.read_csv(path, sep=(r"\s+" if best_sep == "WS" else best_sep),
                         header=None, names=list(range(best_w)), dtype=object,
                         engine="python", on_bad_lines="skip")
    except Exception:                                            # noqa: BLE001
        return []
    return [df]


def _index_file(path: Path) -> set[str]:
    out: set[str] = set()
    try:
        if path.suffix.lower() in (".xlsx", ".xls"):
            sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
            frames = list(sheets.values())
        elif path.suffix.lower() in (".csv", ".tsv", ".txt"):
            frames = _read_text_table(path)
        else:
            return out
    except Exception:                                            # noqa: BLE001
        return out
    for df in frames:
        for col in df.columns:
            for v in df[col].dropna().unique():
                out |= _keys(v)
    return out


def traceability(effects: pd.DataFrame, index: set[str], *, n: int = 40,
                 seed: int = 0) -> dict[str, float]:
    """Per screen: the fraction of sampled published effect values found in a source file."""
    out: dict[str, float] = {}
    if effects is None or not len(effects):
        return out
    rng = random.Random(seed)
    for key, grp in effects.groupby(effects["screen_key"].astype(str)):
        cand = grp[grp["effect_logfc"].astype(str).str.strip().ne("")]
        if cand.empty:
            out[key] = 0.0
            continue
        rows = cand.sample(n=min(n, len(cand)), random_state=rng.randint(0, 10**6))
        hit = sum(1 for v in rows["effect_logfc"] if _keys(v) & index)
        out[key] = round(hit / len(rows), 4)
    return out
