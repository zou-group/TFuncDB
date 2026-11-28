"""File and table I/O. No inference of any kind.

Deliberately absent: column-name regexes, gene-vs-guide classification, header-row
scoring, sheet triage, ontology lookup, symbol repair. Those are judgements, and in
this package judgements belong to the model. Everything here either reads bytes off
disk or counts things that are literally there.

The header row is the one place that stance needed a correction. Choosing an offset is
still the model's judgement -- nothing here scores candidate header rows -- but the model
now has an instrument to act with (`set_header`, exposed as the `set_table_header` tool)
and a flag telling it when to look (`header_shift_warning`). Before both existed a
title row in row 1 was undetectable and uncorrectable: columns arrived as `Unnamed: N`,
a declaration could only name them positionally, and Battistello 2023 silently stored a
wrong-direction p-value for 51.8% of its rows across three consecutive runs.

The one non-trivial function is `table_view`, which decides between sending a table
verbatim and sending its complete structure. It decides by MEASURING (real token
count, not a chars/4 guess) and it always reports which mode it returned, so a caller
can never mistake a structure view for the whole table.
"""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

TABLE_EXTS = (".xlsx", ".xls", ".csv", ".tsv")
TEXT_EXTS = (".md", ".txt")

#: A column with more distinct values than this is a measurement or an identifier,
#: not an experimental axis, so its values are summarised rather than enumerated.
#: The count and the examples are still exact; nothing is hidden, and the model can
#: always page through the real rows with `read_rows`.
MAX_ENUMERATED_DISTINCT = 200

#: Cap on rows in the cross-tabulation. Not a truncation of information — the axis
#: columns are chosen to be low-cardinality, so the product is small in practice; this
#: only guards against a pathological table. When it fires, the caller is told.
MAX_COMBINATIONS = 2000

#: A column is an experimental AXIS (cross-tabulated) only with at most this many distinct
#: values. Columns between this and MAX_ENUMERATED_DISTINCT are still enumerated in full,
#: just not crossed with each other: crossing several 150-value columns is what turned one
#: 100 kB design sheet (Roth 2020, Table S1) into a 370k-token "structure".
MAX_AXIS_DISTINCT = 50

#: Long cell values (DNA sequences, free-text notes) are cut to this many characters in
#: the structure view, with a marker; exact values stay available through query_table.
MAX_VALUE_CHARS = 120

#: Numeric columns with more distinct values than this are summarised (min/max/count),
#: never enumerated — see table_structure.
MAX_NUMERIC_ENUMERATED = 20

#: Cap on combinations listed. The total is always reported; query_table gives the rest
#: exactly. Screen arms number in the tens, so this never hides a real axis.
MAX_COMBINATIONS_LISTED = 300


def _cut(v) -> str:
    s = str(v)
    return s if len(s) <= MAX_VALUE_CHARS else s[:MAX_VALUE_CHARS] + f"…[+{len(s) - MAX_VALUE_CHARS} chars]"


# --------------------------------------------------------------------------------
# listing
# --------------------------------------------------------------------------------
def list_files(root: str | Path) -> list[dict]:
    """Every file under `root`, recursively, with its size. No filtering."""
    root = Path(root)
    if root.is_file():
        return [{"path": str(root), "name": root.name, "bytes": root.stat().st_size}]
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out.append({"path": str(p), "name": str(p.relative_to(root)),
                        "bytes": p.stat().st_size,
                        "is_table": p.suffix.lower() in TABLE_EXTS})
    return out


def sheet_names(path: str | Path) -> list[str]:
    p = str(path).lower()
    if p.endswith((".csv", ".tsv")):
        return ["<flat>"]
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def sheet_index(path: str | Path) -> list[dict]:
    """Per sheet: name, dimensions, and the first row exactly as stored.

    No header detection — the first row is reported as the first row. If a sheet
    opens with a prose title instead of column names, the model sees that and says so.
    """
    # A supplement that failed to download is often saved with its intended extension:
    # 17 of one study's 41 `.xlsx` files were HTML error pages. `sheet_names` raises
    # BadZipFile on those, which killed triage for the whole study before it had looked
    # at the tables that WERE fine. An unreadable file is a fact to report, not a fatal.
    try:
        names = sheet_names(path)
    except Exception as exc:                                  # noqa: BLE001
        head = b""
        try:
            with open(path, "rb") as fh:
                head = fh.read(16)
        except OSError:
            pass
        looks_like = ("HTML (the download returned a web page, not a spreadsheet)"
                      if head[:9].lower().startswith(b"<!doctype") or head[:5].lower() == b"<html"
                      else f"first bytes {head[:8]!r}")
        return [{"sheet": None, "error": f"{type(exc).__name__}: {exc}",
                 "unreadable": True, "looks_like": looks_like}]

    out = []
    for s in names:
        try:
            df = _read(path, s, nrows=1)
            full = _read(path, s)
            item = {"sheet": s, "n_rows": int(len(full)), "n_cols": int(full.shape[1]),
                    "first_row_as_stored": [str(c) for c in df.columns]}
            n_bad = skipped_rows(path, s)
            if n_bad:
                item["malformed_rows_skipped"] = n_bad
                item["warning"] = _skipped_note(n_bad)
            out.append(item)
        except Exception as exc:                              # unreadable sheet is a fact
            out.append({"sheet": s, "error": f"{type(exc).__name__}: {exc}"})
    return out


#: Whole-sheet frames, keyed by (path, sheet). A 124 MB workbook takes a minute to parse
#: and the brain, the sub-agent prefix builder and `query_table` all read the same sheets.
_FRAMES: dict = {}

#: Declared header offsets, keyed the same way. Default 0: row 1 holds the column names.
#:
#: Publishers routinely put the table's TITLE in row 1, which pushes the real header into
#: the first data row. Until this existed there was no way to say so -- the module's own
#: docstring said "No header detection" and meant it, so the columns arrived as
#: `Unnamed: N` and a declaration could only name them positionally. Battistello 2023
#: reproduced the same corruption on three consecutive runs for that reason: the model was
#: warned that the header looked shifted, four times, and had no instrument to act on it.
#:
#: This is a registry rather than a parameter on each call because EVERY reader resolves
#: through `_read` -- the brain's `read_table`, `read_rows` and `query_table`, the
#: sub-agent prefix builder, and `mappings.Frames`, which is what the build itself reads.
#: Recording the offset once means the frame the model inspected and the frame the build
#: maps are the same object. A parameter threaded through some call sites and not others
#: would let those two diverge silently, which is a worse failure than the one it fixes.
_HEADERS: dict = {}
_HEADER_LOCK = threading.Lock()

#: Rows of a delimited file that had more fields than its header and were left out when the
#: file was read in full, keyed like `_FRAMES`. See `_read_uncached` and `skipped_rows`.
_SKIPPED: dict = {}


def skipped_rows(path: str | Path, sheet: Optional[str] = None) -> int:
    """How many malformed rows were left out of this table (0 for a clean file or a
    workbook). Reads the table if it has not been read yet."""
    key = _key(path, sheet)
    if key not in _SKIPPED and str(path).lower().endswith((".csv", ".tsv", ".txt")):
        try:
            _read(path, sheet)
        except Exception:                                         # noqa: BLE001
            return 0
    with _HEADER_LOCK:
        return int(_SKIPPED.get(key, 0))


def _skipped_note(n: int) -> str:
    return (f"{n:,} row(s) of this file have more fields than its header and were left out "
            f"of the table. Its row count is therefore {n:,} short of the file; say so if "
            f"the screen is curated from it.")


def _key(path: str | Path, sheet: Optional[str] = None) -> tuple:
    """Frames and header offsets are keyed on the resolved path, so that two spellings
    of the same file cannot end up with two different headers."""
    try:
        return (os.path.realpath(str(path)), sheet)
    except OSError:
        return (str(path), sheet)


def set_header(path: str | Path, sheet: Optional[str], header: int) -> dict:
    """Declare which 0-based row holds the column names for one sheet.

    Invalidates any cached frame for that sheet, so every later read -- including the
    build's -- sees the corrected columns.
    """
    header = int(header)
    if header < 0:
        raise ValueError(f"header must be 0 or greater, not {header}")
    k = _key(path, sheet)
    with _HEADER_LOCK:
        _HEADERS[k] = header
        for cached in [c for c in _FRAMES if c == k]:
            del _FRAMES[cached]
    df = _read(path, sheet)
    return {"file": Path(str(path)).name, "sheet": sheet or "<flat>", "header": header,
            "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
            "column_names": [str(c) for c in df.columns],
            "header_warning": header_shift_warning(df)}


def header_of(path: str | Path, sheet: Optional[str] = None) -> int:
    with _HEADER_LOCK:
        return int(_HEADERS.get(_key(path, sheet), 0))


def declared_headers() -> list[dict]:
    """Every non-default offset, for the run record. A repair nobody can see in the
    provenance is not better than the defect."""
    with _HEADER_LOCK:
        return [{"file": Path(p).name, "path": p, "sheet": s or "<flat>", "header": h}
                for (p, s), h in sorted(_HEADERS.items(), key=lambda kv: str(kv[0]))
                if h]


def _read(path: str | Path, sheet: Optional[str] = None, nrows: Optional[int] = None
          ) -> pd.DataFrame:
    if nrows is None:
        key = _key(path, sheet)
        if key not in _FRAMES:
            _FRAMES[key] = _read_uncached(path, sheet, None)
        return _FRAMES[key]
    return _read_uncached(path, sheet, nrows)


def _read_uncached(path: str | Path, sheet: Optional[str] = None,
                   nrows: Optional[int] = None) -> pd.DataFrame:
    hdr = header_of(path, sheet)
    p = str(path).lower()
    if p.endswith((".csv", ".tsv", ".txt")):
        # The extension is a claim, not a fact. Henriksson ships `out_screen_fc.csv`
        # written by R's `write.table`, which is space-delimited: read as CSV it raises
        # "No columns to parse", and the brain reasonably concluded the effect tables
        # were unreadable and curated the screen as identified-not-curated. Try the
        # extension's delimiter, then let pandas sniff. Sniffing only ever runs when the
        # declared delimiter yielded nothing usable, so a real CSV is never re-guessed.
        first = "\t" if p.endswith(".tsv") else ","
        for sep in (first, None):
            # A row with more fields than the header cannot be placed in the table, so it is
            # left out -- but never silently: every such row is counted, and the count is
            # reported wherever the table is described (`sheet_index`, `table_structure`) and
            # in the build's problems. Dropping rows without saying so would make a short
            # table look complete.
            bad: list[int] = []

            def _note(fields: list, _bad=bad):
                _bad.append(len(fields))
                return None

            try:
                df = pd.read_csv(path, sep=sep, dtype=object, nrows=nrows,
                                 header=hdr, engine="python", on_bad_lines=_note)
            except Exception:                                     # noqa: BLE001
                continue
            if len(df.columns) > 1 or sep is None:
                if nrows is None:
                    with _HEADER_LOCK:
                        _SKIPPED[_key(path, sheet)] = len(bad)
                # R writes a header one field shorter than its rows, so pandas takes the
                # row labels as the index. Those labels are the gene names — the one
                # column the curation most needs to address by name. Put them back.
                if not isinstance(df.index, pd.RangeIndex):
                    df = df.reset_index()
                    if df.columns[0] == "index":
                        df = df.rename(columns={"index": "row_label"})
                return df
        raise ValueError(f"{Path(path).name}: could not be parsed as delimited text "
                         f"with ',', '\\t', or a sniffed delimiter")
    # `TABLE_EXTS` advertises `.xls`, but openpyxl reads only the OOXML `.xlsx` family, so
    # a hardcoded engine made every legacy workbook unreadable -- all 15 of Pretto 2025's
    # supplements, which are `.xls` and nothing else, plus Zhou 2014's. The study would
    # have come back with its tables "unreadable" and been curated as metadata-only, for
    # a reason that has nothing to do with what the authors published.
    engine = "xlrd" if p.endswith(".xls") else "openpyxl"
    return pd.read_excel(path, sheet_name=(sheet if sheet not in (None, "<flat>") else 0),
                         dtype=object, nrows=nrows, header=hdr, engine=engine)


def header_shift_warning(df: pd.DataFrame) -> str:
    """A sentence naming a header offset the sheet appears to need, or "".

    Publishers routinely put a table's *title* in row 1, which pushes the real header
    into the first data row. Battistello 2023 is the case this was written for: both
    MAGeCK result sheets are titled, so `read_excel` took the title as the header and the
    real header (`id`, `num`, `neg|score`, ...) became row 0 of the data. Two separate
    defects followed, neither of which failed anything -- `id` was resolved to a real
    mouse gene, and the direction column was non-numeric, so the per-direction p-value
    selection the schema sanctions was rejected and every gene got the depletion tail.
    The fix was already written down in the project's extraction notes and still happened,
    because nothing in the reader said so at the moment the sheet was read.

    Two independent signals, either sufficient:

    * most column names are `Unnamed: N` -- openpyxl's name for an empty header cell, so
      the header row held one value (the title) and nothing else;
    * the first data row is non-numeric in columns that are otherwise numeric -- the shape
      of a header sitting in the data.
    """
    if df.empty or df.shape[1] < 2:
        return ""
    cols = [str(c) for c in df.columns]
    n_unnamed = sum(1 for c in cols if c.startswith("Unnamed:"))
    reasons = []
    if n_unnamed >= max(2, int(0.5 * len(cols))):
        reasons.append(f"{n_unnamed} of {len(cols)} column names are 'Unnamed:', "
                       f"so the header row was almost empty")

    first, rest = df.iloc[0], df.iloc[1:]
    if len(rest):
        shifted = 0
        numeric_cols = 0
        for c in df.columns:
            below = pd.to_numeric(rest[c], errors="coerce")
            if below.notna().mean() < 0.9 or below.notna().sum() < 5:
                continue
            numeric_cols += 1
            if pd.isna(pd.to_numeric(pd.Series([first[c]]), errors="coerce").iloc[0]):
                shifted += 1
        if numeric_cols >= 2 and shifted >= max(2, int(0.8 * numeric_cols)):
            reasons.append(f"the first data row is non-numeric in {shifted} of "
                           f"{numeric_cols} otherwise-numeric columns")
    if not reasons:
        return ""
    head = ", and ".join(reasons)
    return (f"HEADER OFFSET LIKELY WRONG: {head}. This sheet probably carries a title "
            f"row, so the real header is sitting in the data. Call "
            f"set_table_header(file, sheet, header=1) — or whatever offset the sheet "
            f"needs — and re-read it BEFORE declaring any mapping. A header read as data "
            f"yields a fake gene target and leaves every column named 'Unnamed: N', so a "
            f"mapping can only name columns positionally and loses the one thing that "
            f"says what each one means.")


# --------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------
def table_full(path: str | Path, sheet: Optional[str] = None) -> str:
    """The entire sheet as CSV text. Every row, every column."""
    return _read(path, sheet).to_csv(index=False)


def read_rows(path: str | Path, sheet: Optional[str], offset: int = 0,
              limit: Optional[int] = None) -> dict:
    """An arbitrary window of real rows. `limit=None` means to the end — no cap."""
    df = _read(path, sheet)
    total = len(df)
    window = df.iloc[offset:] if limit is None else df.iloc[offset: offset + limit]
    return {"sheet": sheet or "<flat>", "n_rows_total": int(total),
            "row_offset": int(offset), "rows_returned": int(len(window)),
            "reached_end": bool(offset + len(window) >= total),
            "columns": [str(c) for c in df.columns],
            "csv": window.to_csv(index=False)}


def table_structure(path: str | Path, sheet: Optional[str] = None) -> dict:
    """A complete description of the table whose size is O(columns), not O(rows).

    Every column is described. For a column with at most MAX_ENUMERATED_DISTINCT
    distinct values, EVERY distinct value is listed with its exact row count — so the
    experimental axes of a screen table (mode, cell type, readout, version) arrive in
    full, which is what deciding a screen count actually depends on. Wider columns get
    an exact distinct-count, exact min/max where numeric, and example values.

    The cross-tabulation of the enumerated columns is then given with an exact row
    count per combination. For a stacked screen table that table IS the screen
    inventory.
    """
    df = _read(path, sheet)
    n = len(df)

    columns, axis_cols = [], []
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        nuniq = int(nn.nunique())
        info: dict = {"name": str(c), "n_nonnull": int(len(nn)), "n_null": int(n - len(nn)),
                      "n_distinct": nuniq}
        num = pd.to_numeric(nn, errors="coerce").dropna()
        numeric = len(num) > 0 and len(num) >= 0.9 * max(len(nn), 1)
        info["dtype"] = "numeric" if numeric else "text"
        if numeric:
            info["min"], info["max"] = float(num.min()), float(num.max())
        # A numeric column is a measurement (a fold change, a count, a p-value), not an
        # experimental axis: listing its distinct values adds nothing to the screen
        # decision and, on a wide sheet with hundreds of measurement columns (Blaeschke
        # 2023, Table S2), turned the "structure" into ~1M tokens re-read by every
        # sub-agent call. Numeric columns are enumerated only when they have so few values
        # that they plausibly ARE an axis (a dose, a day, a replicate number).
        if numeric and nuniq > MAX_NUMERIC_ENUMERATED:
            info["example_values"] = [_cut(v) for v in nn.astype(str).unique()[:5]]
        elif 0 < nuniq <= MAX_ENUMERATED_DISTINCT:
            vc = nn.astype(str).value_counts()
            info["all_distinct_values"] = [{"value": _cut(v), "n_rows": int(k)}
                                           for v, k in vc.items()]
            if not numeric and nuniq <= MAX_AXIS_DISTINCT:
                axis_cols.append(c)
        else:
            info["example_values"] = [_cut(v) for v in nn.astype(str).unique()[:10]]
        columns.append(info)

    combos: list[dict] = []
    combos_note = ""
    if axis_cols:
        g = (df[axis_cols].astype(str).value_counts(dropna=False)
             .reset_index(name="n_rows"))
        if len(g) > MAX_COMBINATIONS_LISTED:
            combos_note = (f"{len(g):,} distinct combinations of the axis columns exist; "
                           f"the {MAX_COMBINATIONS_LISTED} largest by row count are listed. "
                           f"query_table gives any other count exactly.")
            g = g.nlargest(MAX_COMBINATIONS_LISTED, "n_rows")
        combos = [{k: (_cut(v) if k != "n_rows" else v) for k, v in r.items()}
                  for r in g.to_dict("records")]

    n_bad = skipped_rows(path, sheet)
    return {
        "sheet": sheet or "<flat>",
        "n_rows": int(n),
        "n_cols": int(df.shape[1]),
        **({"malformed_rows_skipped": n_bad, "malformed_rows_warning": _skipped_note(n_bad)}
           if n_bad else {}),
        "header_warning": header_shift_warning(df),
        "column_names": [str(c) for c in df.columns],
        "columns": columns,
        "axis_columns": [str(c) for c in axis_cols],
        "axis_combinations": combos,
        "axis_combinations_note": combos_note,
        # A sample of literal rows. On a wide sheet (a column per sample or per condition)
        # 20 rows of 137 columns was half the view; the columns are already described one
        # by one above, so wide sheets get fewer sample rows. read_rows shows any others.
        "head": df.head(20 if df.shape[1] <= 30 else 5)
                  .map(lambda v: _cut(v) if isinstance(v, str) else v).to_csv(index=False),
        "tail": df.tail(5 if df.shape[1] <= 30 else 2)
                  .map(lambda v: _cut(v) if isinstance(v, str) else v).to_csv(index=False),
    }


@dataclass
class TableView:
    mode: str                       # "full" | "structure"
    payload: dict
    measured_tokens: int
    budget_tokens: int

    def note(self) -> str:
        # A header warning goes at the TOP of the note, before the mode description:
        # it changes which columns the next declaration may name, so it has to be read
        # before the table is, not after.
        warn = (self.payload.get("header_warning") or "").strip()
        lead = f"*** {warn}\n\n" if warn else ""
        if self.mode == "full":
            return lead + (
                    f"MODE=full — every one of the {self.payload['n_rows']:,} rows is "
                    f"included verbatim below ({self.measured_tokens:,} tokens, within "
                    f"the {self.budget_tokens:,} budget). Nothing was omitted.")
        return lead + (
            f"MODE=structure — the full table measured {self.measured_tokens:,} tokens, "
            f"over the {self.budget_tokens:,} budget, so literal rows are NOT all included. "
            f"What IS complete and exact below: every column, every distinct value of every "
            f"low-cardinality column with its row count, and every combination of those "
            f"columns with its row count — computed over all {self.payload['n_rows']:,} rows. "
            f"Call read_rows(offset, limit) for any literal rows you need; it has no cap.")


def table_view(path: str | Path, sheet: Optional[str], budget_tokens: int,
               count_tokens: Callable[[str], int]) -> TableView:
    """Full verbatim if it fits the budget, complete structure if it does not.

    The decision is made by measuring with the real tokenizer. Estimating from
    character counts is not good enough here: dense screen CSV tokenizes at roughly
    1.4 characters per token, not the ~4 that prose does, so a chars/4 rule
    underestimates a MAGeCK sheet by about 3x.
    """
    csv = table_full(path, sheet)
    measured = count_tokens(csv)
    if measured <= budget_tokens:
        df_rows = csv.count("\n") - 1
        # The header check has to run in BOTH modes. It was first added only to the
        # structure payload, which meant it never fired on the sheet it was written
        # for: Battistello's 313x14 result tables fit the budget, so they render in
        # full mode, and a re-run read the title row as the header all over again.
        return TableView("full", {"sheet": sheet or "<flat>", "n_rows": df_rows,
                                  "header_warning": header_shift_warning(_read(path, sheet)),
                                  "csv": csv}, measured, budget_tokens)
    return TableView("structure", table_structure(path, sheet), measured, budget_tokens)


# --------------------------------------------------------------------------------
# manuscript
# --------------------------------------------------------------------------------
def manuscript_text(path: str | Path) -> str:
    """The whole manuscript. No section splitting, no clipping, no conversion tiers."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in TEXT_EXTS or suffix in (".html", ".htm"):
        text = p.read_text(encoding="utf-8", errors="replace")
        if suffix in (".html", ".htm"):
            import re
            # `<script>` and `<style>` bodies are not markup, so stripping tags alone
            # leaves their CONTENTS in the prose. Patterson 2024's PMC page opens with an
            # embedded stylesheet and a base64 watermark; the manuscript handed over began
            # "@media screen and (min-width: 64em)" and carried tens of thousands of
            # characters of CSS the model would have had to read past to reach the Methods.
            text = re.sub(r"<(script|style|noscript)\b[^>]*>.*?</\1\s*>", " ", text,
                          flags=re.S | re.I)
            text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
            text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))
        return text
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------------
# exact queries over a whole sheet
# --------------------------------------------------------------------------------
#: Rows a query may return. Not a sampling cap on the DATA — the query itself runs over
#: every row — only on the size of the answer; when it fires the reply says so and gives
#: the true result size, so a truncated answer can never be mistaken for a complete one.
MAX_QUERY_ROWS = 200


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that are >=90% numeric become numeric, so SUM/AVG/comparisons work; the
    rest stay text. Purely a type decision — no value is altered."""
    out = {}
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        num = pd.to_numeric(nn, errors="coerce")
        if len(nn) and num.notna().sum() >= 0.9 * len(nn):
            out[str(c)] = pd.to_numeric(s, errors="coerce")
        else:
            out[str(c)] = s.astype(object).where(s.notna(), None).map(
                lambda v: None if v is None else str(v))
    return pd.DataFrame(out)


def query_table(path: str | Path, sheet: Optional[str], sql: str,
                max_rows: int = MAX_QUERY_ROWS) -> dict:
    """Run a read-only SQL query against ONE sheet, registered as the table `t`.

    The query sees every row of the sheet. Use it to count, group, filter and verify —
    e.g. how many distinct targets each arm has — rather than reading rows and counting by
    eye. Only SELECT / WITH statements are accepted.
    """
    import duckdb
    q = sql.strip().rstrip(";")
    head = q.lstrip("( \n\t").split(None, 1)[0].lower() if q else ""
    if head not in ("select", "with"):
        return {"error": "only a single SELECT or WITH query is allowed"}
    if ";" in q:
        return {"error": "one statement only"}
    df = _typed(_read(path, sheet))
    con = duckdb.connect()
    try:
        con.register("t", df)
        # The SQL is written by the model, which has read untrusted text (the paper). A leading
        # SELECT is not a sandbox: `read_text`, `read_csv_auto` and a quoted path all read
        # arbitrary local files. With external access off the query can reach `t` and nothing
        # else, and DuckDB does not let the setting be turned back on for the connection.
        con.execute("SET enable_external_access = false")
        try:
            res = con.execute(f"SELECT * FROM ({q}) AS _q LIMIT {int(max_rows) + 1}").fetchdf()
            total = None
            if len(res) > max_rows:
                total = int(con.execute(f"SELECT count(*) FROM ({q}) AS _q").fetchone()[0])
        except Exception as exc:                                  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}",
                    "hint": "the sheet is table `t`; quote column names with double quotes, "
                            "e.g. \"neg|lfc\"",
                    "columns": list(df.columns)}
    finally:
        con.close()
    truncated = total is not None
    res = res.head(max_rows)
    return {"sheet": sheet or "<flat>", "sheet_rows": int(len(df)),
            "result_rows": total if truncated else int(len(res)),
            "truncated": truncated,
            "note": (f"result has {total:,} rows; showing the first {max_rows}. Aggregate "
                     f"or filter to see the rest." if truncated else "complete result"),
            "columns": [str(c) for c in res.columns],
            "csv": res.to_csv(index=False)}
