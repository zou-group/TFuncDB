"""Convert a finished `curator` run directory into the three flat files of OUTPUT_FORMAT.md.

This is the curator arm's OUTPUT ADAPTER and nothing else. The curator targets its own
schema-shaped database; every other arm writes `out/screens.csv` + `out/effects.csv` +
`out/notes.json` directly. Scoring one against the other requires one of them to be
reshaped, and reshaping the finished artifact is the only way to do it without changing
the system under test.

The discipline is `export_audit_db.py`'s: **rename and reshape, never fill.** No value is
corrected, inferred, computed or dropped. Anything that cannot be mapped becomes a string
in `warnings` and an empty cell, never a guess.

The shape problem
-----------------
`export_audit_db.py` deals with curator-denormalised -> audit-normalised. This module deals
with the opposite direction, and it is the one thing here that is not a pure rename:

    curator (normalised)                    OUTPUT_FORMAT.md (flat)
    screen           keyed screen_id        one row carrying, all at once:
    cellular_system  keyed screen_id          screen_* + cellular_system_* + intervention_*
    intervention     keyed screen_id          (screen-constant)
    assay            keyed (screen, readout)  + assay_* + phenotype_*  (readout-varying)
    phenotype        keyed (screen, readout)  + the four column MAPPINGS
    effect           keyed (screen, readout, target)

A curator screen with N readouts therefore does not fit in one flat row: `phenotype_name`,
`assay_stimulation` and the effect mappings all differ per readout, and `effects.csv` is
specified as one row per gene per `screen_key`, which N readouts violate outright.

So **one output row per (screen, readout)** — the readout is the unit the flat row
describes. `screen_key` is the curator's own screen key when the screen has a single
readout, and `<screen_key>::<readout>` when it has several. Nothing is dropped and nothing
is merged; the curator's own grouping is recorded verbatim in `notes.json["screens"][k]
["grouping"]` so the reader can see that e.g. Henriksson's five rows are five readouts of
ONE curated screen, not five curated screens.

Where each value comes from
---------------------------
* the built database `screens.duckdb` for every field the curator stores as a value
  (opened read-only, or from a copy if a `.wal` blocks that);
* `mapping_report.json` + `curated.json["declaration"]` for the four fields that hold a
  COLUMN NAME rather than a value (`target_name`, `effect_logfc`, `effect_pvalue`,
  `effect_fdr`) — the curator records those as executable mapping declarations, not as
  cells, so they exist nowhere in the database;
* `curated.json`'s per-block `must_field_report` (and `unfilled_must_fields` in `run.json`
  if a newer run recorded it) for the `notes.json` reasons.

Two mandatory columns can never be filled from a curator run, and are reported as such
rather than invented:

* `target_id` — the curator resolves one Ensembl id per GENE, in the `target` table. There
  is no screen-level value, so the cell is empty with that stated as the reason.
* `effect_hit` (an `effects.csv` column, not a mandatory field) — the curator's `effect`
  table has no hit column at all; it is emitted empty for every row and said so once.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

import duckdb

import common

#: `effects.csv`, in the order OUTPUT_FORMAT.md §2 gives.
EFFECT_COLUMNS = ["screen_key", "target_name", "effect_logfc", "effect_pvalue",
                  "effect_fdr", "effect_hit"]

#: SCHEMA block -> curator table, and how that table is keyed.
BLOCK_TABLE = {"screen": ("screen", ("screen_id",)),
               "cellular_system": ("cellular_system", ("screen_id",)),
               "intervention": ("intervention", ("screen_id",)),
               "assay": ("assay", ("screen_id", "readout")),
               "phenotype": ("phenotype", ("screen_id", "readout"))}

#: Placeholder `mapping_report.json` writes when a mapping reads the readout's own sheet.
OWN_SHEET = "(own sheet)"


# ======================================================================================
# small helpers
# ======================================================================================
def _load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                             # noqa: BLE001
        return None


def _cell(v) -> str:
    """Render one stored value as a CSV cell. Formatting only — never a substitution.

    Only a real NULL becomes empty. The STRING `"none"` is left alone: it is a legal value
    of `intervention_expected_mrna_effect` (SCHEMA.md's mode table gives it for CRISPRn),
    and blanking it would silently delete a curated answer.
    """
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        # DuckDB hands back INTEGER-typed schema counts as floats when the column is
        # mixed; "18739.0" is a different string from what the curator stored.
        return str(int(v)) if v.is_integer() else repr(v)
    return "" if (isinstance(v, str) and not v.strip()) else str(v)


def _connect(db: Path):
    """Read-only, or read-only on a copy. Never opens a curator database read-write."""
    try:
        return duckdb.connect(str(db), read_only=True), None
    except Exception:                                             # noqa: BLE001
        tmp = Path(tempfile.mkdtemp(prefix="curator_export_")) / db.name
        shutil.copy2(db, tmp)
        return duckdb.connect(str(tmp), read_only=True), tmp


def _table(con, name: str) -> list[dict]:
    try:
        cur = con.execute(f'SELECT * FROM "{name}"')
    except Exception:                                             # noqa: BLE001
        return []
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _has_column(con, table: str, col: str) -> bool:
    try:
        return col in {c[0] for c in con.execute(f'DESCRIBE "{table}"').fetchall()}
    except Exception:                                             # noqa: BLE001
        return False


# ======================================================================================
# the four mapping fields
# ======================================================================================
def _basename(v) -> str:
    return Path(str(v)).name if v else ""


def _source_of(decl: dict, screen: dict, readout: dict) -> tuple[str, str]:
    """(file, sheet) for a readout, by the curator's own override chain.

    `db.py::_source` resolves readout -> screen -> study. Mirrored here so the mapping
    string names the file the build actually read.
    """
    ro = readout or {}
    if ro.get("file") or ro.get("path"):
        return (ro.get("file") or _basename(ro.get("path")), ro.get("sheet") or "")
    if screen.get("file") or screen.get("path"):
        return (screen.get("file") or _basename(screen.get("path")),
                screen.get("sheet") or "")
    return (decl.get("primary_file") or _basename(decl.get("primary_path")) or "",
            decl.get("primary_sheet") or "")


def _fmt(file: str, sheet: str, column: str) -> str:
    """`<file>:<sheet>:<column>`, dropping the parts the curator did not record."""
    if not column:
        return ""
    parts = [p for p in (file or "", sheet or "") if p and p != "<flat>"]
    return ":".join(parts + [column])


def _columns_from_spec(spec) -> str:
    """The column part of a mapping, from the curator's own declaration.

    A `choose_by_sign` mapping genuinely reads two columns — MAGeCK publishes the depleted
    and the enriched statistic side by side. Writing one of them would be a fabrication and
    writing them joined by `|` is unreadable because `|` occurs inside MAGeCK column names,
    so the operation is named and both columns are given.
    """
    if spec is None:
        return ""
    if isinstance(spec, str):
        return spec
    if not isinstance(spec, dict):
        return str(spec)
    value = spec.get("value") if isinstance(spec.get("value"), dict) else spec
    op = value.get("operation")
    if op == "column" or (op is None and value.get("column")):
        return str(value.get("column") or spec.get("source_column") or "")
    if op == "choose_by_sign":
        neg, pos = value.get("negative_column"), value.get("positive_column")
        direction = value.get("direction_column")
        return f"choose_by_sign({neg}, {pos} by sign of {direction})"
    if op:
        rest = ", ".join(f"{k}={v}" for k, v in value.items() if k != "operation")
        return f"{op}({rest})"
    return str(spec.get("source_column") or "")


def _mapping_strings(decl: dict, report: dict, warnings: list) -> dict:
    """(screen_key, readout_key) -> {schema_field: mapping string}.

    `mapping_report.json` is the record of what the build actually executed, one entry per
    (screen, readout, field), so it is the primary source. The declaration supplies the
    operation's argument roles, which the report flattens into an unordered column list.
    """
    out: dict[tuple, dict] = {}
    decl = decl or {}
    specs: dict[tuple, dict] = {}
    files: dict[tuple, tuple] = {}
    target_cols: dict[tuple, str] = {}

    for screen in decl.get("screens") or []:
        sk = screen.get("screen_key")
        for ro in screen.get("readouts") or [{"readout_key": "default"}]:
            rk = ro.get("readout_key")
            files[(sk, rk)] = _source_of(decl, screen, ro)
            specs[(sk, rk)] = dict(ro.get("effect_columns") or {})
            target_cols[(sk, rk)] = (ro.get("target_column") or screen.get("target_column")
                                     or decl.get("target_column") or "")

    for key, (f, sh) in files.items():
        out.setdefault(key, {})["target_name"] = _fmt(f, sh, target_cols.get(key, ""))

    for entry in (report or {}).get("mappings") or []:
        sk, rk = entry.get("screen_key"), entry.get("readout_key")
        field = entry.get("schema_field")
        own_f, own_sh = files.get((sk, rk), ("", ""))
        file = entry.get("file")
        if not file or file == OWN_SHEET:
            file, sheet = own_f, entry.get("sheet") or own_sh
        else:
            sheet = entry.get("sheet") or ""
        column = _columns_from_spec((specs.get((sk, rk)) or {}).get(field))
        if not column:
            cols = entry.get("columns") or []
            op = entry.get("operation") or "column"
            column = cols[0] if (op == "column" and len(cols) == 1) else \
                (f"{op}({', '.join(str(c) for c in cols)})" if cols else "")
        if not column:
            warnings.append(f"{sk}/{rk}: mapping for {field} names no column; left empty")
            continue
        out.setdefault((sk, rk), {})[field] = _fmt(file, sheet, column)
        if entry.get("resolved") is False:
            warnings.append(
                f"{sk}/{rk}: the curator's mapping for {field} did NOT resolve against the "
                f"source ({column!r}); reported as declared, unchanged")
    return out


# ======================================================================================
# reasons for empty mandatory cells
# ======================================================================================
def _reason_index(curated: dict, run: dict) -> dict:
    """(screen_key, block, readout, field) -> the reason the CURATOR recorded.

    A newer run records `unfilled_must_fields` at `finish`; every run records the
    extraction sub-agent's `must_field_report` per block. Both are read; neither is
    paraphrased.
    """
    idx: dict[tuple, str] = {}

    def take_report(sk, block, rk, blk):
        for rec in (blk or {}).get("must_field_report") or []:
            reason = str(rec.get("reason", "")).strip()
            if rec.get("field") and reason:
                idx.setdefault((sk, block, rk, rec["field"]), reason)

    for sk, entry in ((curated or {}).get("curated") or {}).items():
        for block, blk in (entry.get("blocks") or {}).items():
            take_report(sk, block, "", blk)
        for rk, blocks in (entry.get("readouts") or {}).items():
            for block, blk in (blocks or {}).items():
                take_report(sk, block, rk, blk)

    for src in (run or {}), ((run or {}).get("database") or {}):
        for rec in (src.get("unfilled_must_fields") or src.get("must_gaps") or []):
            if not isinstance(rec, dict):
                continue
            reason = str(rec.get("reason") or rec.get("extractor_reason") or "").strip()
            if rec.get("field") and reason:
                idx[(rec.get("screen_key"), rec.get("block"), rec.get("readout") or "",
                     rec["field"])] = reason
    return idx


def _lookup_reason(idx: dict, sk: str, block: str, rk: str, field: str) -> str:
    for key in ((sk, block, rk, field), (sk, block, "", field)):
        if key in idx:
            return idx[key]
    for (k_sk, _k_block, _k_rk, k_field), reason in idx.items():
        if k_sk == sk and k_field == field:
            return reason
    return ""


#: Reasons the EXPORT states, when the curator's record states none. Each is a mechanical
#: fact about where the curator does or does not keep the field — never a judgement about
#: the study. Prefixed so a reader can tell them from the curator's own words.
EXPORT_REASONS = {
    "target_id": "[export] the curator resolves target_id per gene into its `target` "
                 "table (one Ensembl id per gene); the record holds no screen-level "
                 "target_id, so this flat cell has no value to carry.",
}
_NO_MAPPING = ("[export] the curator declared no source column for this field in this "
               "screen/readout, so the build had nothing to read.")
_NO_VALUE = ("[export] the curator's record leaves this mandatory field empty and its "
             "must_field_report gives no reason for it.")


# ======================================================================================
# export
# ======================================================================================
def export_run(run_dir: Path, out_dir: Path, *, dataless_effect_text: bool = False) -> dict:
    """Write `screens.csv`, `effects.csv` and `notes.json` from one curator run.

    Returns `{"n_screens": int, "n_effect_rows": int, "warnings": [str, ...]}` where
    `n_screens` is the number of rows written to `screens.csv` (one per curated
    screen x readout, see the module docstring).

    `dataless_effect_text` (scorer v2): effect_control_definition / effect_statistical_test
    are read from the effect ROWS, so a screen recorded identified_not_curated (no rows)
    exported them blank even though its effect block stated them. With the flag, a readout
    with no effect rows takes them from the curated block instead.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    schema = common.load_schema()
    must = list(schema.all_must())
    block_of = {f: b.name for b in schema.blocks.values() for f in b.must}

    curated = _load_json(run_dir / "curated.json") or {}
    run = _load_json(run_dir / "run.json") or {}
    report = _load_json(run_dir / "mapping_report.json") or {}
    decl = curated.get("declaration") or run.get("declaration") or {}
    db_path = run_dir / "screens.duckdb"

    if not curated and not db_path.exists():
        warnings.append(f"{run_dir}: no curated.json and no screens.duckdb — the curator "
                        f"produced nothing to export")
        (out_dir / "notes.json").write_text(json.dumps(
            {"screens": {}, "run": warnings[-1]}, indent=2), encoding="utf-8")
        return {"n_screens": 0, "n_effect_rows": 0, "warnings": warnings}

    con, tmp_copy = (None, None)
    tabs: dict[str, list[dict]] = {}
    if db_path.exists():
        con, tmp_copy = _connect(db_path)
        for t in ("screen", "cellular_system", "intervention", "assay", "phenotype",
                  "target", "effect"):
            tabs[t] = _table(con, t) if t != "effect" else []
    else:
        warnings.append(f"{run_dir}: no screens.duckdb — screens.csv is built from "
                        f"curated.json alone and effects.csv is empty")

    try:
        result = _export(run_dir, out_dir, con, tabs, schema, must, block_of,
                         curated, run, report, decl, warnings,
                         dataless_effect_text=dataless_effect_text)
    finally:
        if con is not None:
            con.close()
        if tmp_copy is not None:
            shutil.rmtree(tmp_copy.parent, ignore_errors=True)
    return result


def _export(run_dir, out_dir, con, tabs, schema, must, block_of,
            curated, run, report, decl, warnings, dataless_effect_text=False) -> dict:
    # ---- screen_key -> screen_id -------------------------------------------------
    screens = tabs.get("screen") or []
    by_key: dict[str, dict] = {}
    for row in screens:
        key = row.get("_screen_key")
        if not key:                       # older build: recover from the id's own prefix
            sid = str(row.get("screen_id") or "")
            key = sid.rsplit("_", 1)[0] if "_" in sid else sid
            warnings.append(f"screen {sid!r}: no `_screen_key` column; screen key taken "
                            f"from the screen_id prefix")
        by_key[key] = row

    # ---- the (screen, readout) universe, in the curator's own declared order ------
    universe: list[tuple[str, str]] = []
    declared = {s.get("screen_key"): s for s in (decl.get("screens") or [])}
    for sk, spec in declared.items():
        ros = [r.get("readout_key") for r in (spec.get("readouts") or [])] or ["default"]
        universe += [(sk, rk) for rk in ros]
    if not universe:                      # no declaration: fall back to the built tables
        seen = []
        for row in tabs.get("phenotype") or []:
            sid, rk = row.get("screen_id"), row.get("readout")
            key = next((k for k, r in by_key.items() if r.get("screen_id") == sid), sid)
            if (key, rk) not in seen:
                seen.append((key, rk))
        universe = seen
        if universe:
            warnings.append("no declaration found; the screen/readout list was recovered "
                            "from the built phenotype table")

    n_readouts = {}
    for sk, _rk in universe:
        n_readouts[sk] = n_readouts.get(sk, 0) + 1

    def out_key(sk, rk):
        return sk if n_readouts.get(sk, 1) == 1 else f"{sk}::{rk}"

    # ---- indexed lookups ---------------------------------------------------------
    def index(table, keys):
        out = {}
        for row in tabs.get(table) or []:
            out[tuple(row.get(k) for k in keys)] = row
        return out

    idx = {block: index(table, keys) for block, (table, keys) in BLOCK_TABLE.items()}
    mappings = _mapping_strings(decl, report, warnings)
    reasons = _reason_index(curated, run)
    curated_blocks = curated.get("curated") or {}

    def curated_value(sk, rk, block, field):
        """The value the extraction sub-agent recorded, for blocks the DB does not store."""
        entry = curated_blocks.get(sk) or {}
        holders = []
        if rk:
            holders.append(((entry.get("readouts") or {}).get(rk) or {}).get(block))
        holders.append((entry.get("blocks") or {}).get(block))
        for blk in holders:
            for f in (blk or {}).get("fields") or []:
                if f.get("field") == field and _cell(f.get("value")):
                    return _cell(f.get("value"))
        return ""

    # ---- effect-level constants and per-row effect counts -------------------------
    eff_const: dict[tuple, dict] = {}
    eff_n: dict[tuple, int] = {}
    target_types: dict[tuple, set] = {}
    if con is not None:
        has_type = _has_column(con, "target", "target_type")
        sql = ("SELECT screen_id, readout, count(*) AS n, "
               "count(DISTINCT effect_control_definition) AS n_cd, "
               "any_value(effect_control_definition) AS cd, "
               "count(DISTINCT effect_statistical_test) AS n_st, "
               "any_value(effect_statistical_test) AS st "
               "FROM effect GROUP BY 1, 2")
        try:
            for sid, rk, n, n_cd, cd, n_st, st in con.execute(sql).fetchall():
                eff_n[(sid, rk)] = int(n)
                eff_const[(sid, rk)] = {
                    "effect_control_definition": _cell(cd) if n_cd <= 1 else "",
                    "effect_statistical_test": _cell(st) if n_st <= 1 else "",
                    "_multi": (n_cd > 1, n_st > 1)}
        except Exception as exc:                                   # noqa: BLE001
            warnings.append(f"could not read the effect table: {exc}")
        if has_type:
            try:
                rows = con.execute(
                    "SELECT e.screen_id, e.readout, t.target_type "
                    "FROM effect e JOIN target t USING (target_id) "
                    "GROUP BY 1, 2, 3").fetchall()
                for sid, rk, tt in rows:
                    target_types.setdefault((sid, rk), set()).add(_cell(tt))
            except Exception as exc:                               # noqa: BLE001
                warnings.append(f"could not join target_type onto the effect table: {exc}")

    # ---- build one flat row per (screen, readout) --------------------------------
    rows, notes_screens = [], {}
    for sk, rk in universe:
        srow = by_key.get(sk) or {}
        sid = srow.get("screen_id")
        if sid is None:
            warnings.append(f"screen {sk!r} was declared but is absent from the built "
                            f"database; its row carries only what curated.json holds")
        key = out_key(sk, rk)
        mapped = mappings.get((sk, rk), {})
        const = eff_const.get((sid, rk), {})
        n_eff = eff_n.get((sid, rk), 0)
        tt = target_types.get((sid, rk), set())

        row, unfilled = {"screen_key": key}, {}
        for field in must:
            block = block_of[field]
            value = ""
            if field in common.MAP_FIELDS:
                value = mapped.get(field, "")
            elif field == "target_id":
                value = ""
            elif field == "target_type":
                if len(tt) == 1:
                    value = next(iter(tt))
                elif len(tt) > 1:
                    warnings.append(f"{key}: {len(tt)} distinct target_type values in the "
                                    f"screen's targets; left empty")
            elif block in BLOCK_TABLE:
                keys = (sid,) if len(BLOCK_TABLE[block][1]) == 1 else (sid, rk)
                value = _cell((idx[block].get(keys) or {}).get(field))
            elif block == "effect":
                value = const.get(field, "")
                if not value and const.get("_multi"):
                    which = ("effect_control_definition", "effect_statistical_test")
                    for name, multi in zip(which, const["_multi"]):
                        if name == field and multi:
                            warnings.append(
                                f"{key}: the effect rows carry more than one distinct "
                                f"{name}; left empty rather than picking one")
            if not value and (con is None or (dataless_effect_text and block == "effect"
                                              and n_eff == 0
                                              and field not in common.MAP_FIELDS)):
                value = curated_value(sk, rk, block, field)
            row[field] = value
            if not value:
                reason = _lookup_reason(reasons, sk, block, rk, field)
                if not reason:
                    reason = EXPORT_REASONS.get(
                        field, _NO_MAPPING if field in common.MAP_FIELDS else _NO_VALUE)
                unfilled[field] = reason
        rows.append(row)

        spec = declared.get(sk) or {}
        grouping = (
            f"curator grouping: {len(declared) or len(by_key)} screen(s) for this study; "
            f"this row is screen {sk!r} readout {rk!r} "
            f"({n_readouts.get(sk, 1)} readout(s) on this screen). "
            + (srow.get("_split_rationale") or spec.get("rationale") or ""))
        note = {"unfilled": unfilled, "grouping": grouping.strip()}
        if n_eff == 0:
            note["no_effect_data_reason"] = _no_effect_reason(sk, srow, run, con)
        notes_screens[key] = note

    # ---- screens.csv --------------------------------------------------------------
    with (out_dir / "screens.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["screen_key"] + must)
        w.writeheader()
        w.writerows(rows)

    # ---- effects.csv --------------------------------------------------------------
    n_effect_rows = _write_effects(out_dir, con, tabs, universe, by_key, out_key,
                                   warnings)
    if n_effect_rows:
        warnings.append("`effect_hit` is empty for every row: the curator's `effect` "
                        "table has no hit column, so the run records no hit call")

    # ---- notes.json ---------------------------------------------------------------
    notes = {"screens": notes_screens,
             "run": _run_note(run_dir, run, decl, len(rows), n_effect_rows)}
    (out_dir / "notes.json").write_text(json.dumps(notes, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    return {"n_screens": len(rows), "n_effect_rows": n_effect_rows,
            "warnings": warnings}


def _no_effect_reason(sk, srow, run, con) -> str:
    for rec in ((run or {}).get("database") or {}).get("screens_not_curated") or []:
        if rec.get("screen_key") == sk and str(rec.get("reason", "")).strip():
            return str(rec["reason"])
    for col in ("screen_not_curated_reason",):
        if srow.get(col):
            return str(srow[col])
    return ("[export] the curator's build produced no effect rows for this "
            "screen/readout and recorded no reason.")


def _write_effects(out_dir, con, tabs, universe, by_key, out_key, warnings) -> int:
    """Every effect row of the run, renamed onto OUTPUT_FORMAT.md §2. No sampling."""
    path = out_dir / "effects.csv"
    if con is None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(EFFECT_COLUMNS)
        return 0

    pairs = []
    for sk, rk in universe:
        sid = (by_key.get(sk) or {}).get("screen_id")
        if sid is not None:
            pairs.append((str(sid), str(rk), out_key(sk, rk)))
    if not pairs:
        with path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(EFFECT_COLUMNS)
        warnings.append("no (screen_id, readout) pair could be resolved; effects.csv "
                        "holds a header only")
        return 0

    # OUTPUT_FORMAT.md §2 asks for the symbol "exactly as the source file writes it".
    # `db.py` canonicalises `target_name` and keeps the source spelling in
    # `_source_target_label`, so that column is preferred where the build wrote it.
    label = ('coalesce(e."_source_target_label", e.target_name)'
             if _has_column(con, "effect", "_source_target_label") else "e.target_name")
    if label == "e.target_name":
        warnings.append("this build has no `_source_target_label` column, so "
                        "effects.csv carries the curator's canonicalised target_name")

    values = ", ".join(
        "(" + ", ".join(f"'{str(p).replace(chr(39), chr(39) * 2)}'" for p in pair) + ")"
        for pair in pairs)
    sql = f"""
        COPY (
            SELECT m.screen_key                AS screen_key,
                   {label}                     AS target_name,
                   e.effect_logfc              AS effect_logfc,
                   e.effect_pvalue             AS effect_pvalue,
                   e.effect_fdr                AS effect_fdr,
                   CAST(NULL AS VARCHAR)       AS effect_hit
            FROM effect e
            JOIN (VALUES {values}) AS m(screen_id, readout, screen_key)
              ON e.screen_id = m.screen_id AND e.readout = m.readout
        ) TO '{path}' (FORMAT CSV, HEADER, DELIMITER ',')
    """
    con.execute(sql)
    written = sum(1 for _ in path.open(encoding="utf-8")) - 1
    total = con.execute("SELECT count(*) FROM effect").fetchone()[0]
    if written != total:
        warnings.append(f"effects.csv holds {written:,} of the run's {total:,} effect "
                        f"rows; {total - written:,} belong to a (screen, readout) pair "
                        f"that is not in the declaration")
    return written


def _run_note(run_dir, run, decl, n_rows, n_effect_rows) -> str:
    db = (run or {}).get("database") or {}
    return (
        f"Exported mechanically from the curator run at {run_dir} by "
        f"experiment/export_curator.py. The curator declared "
        f"{len(decl.get('screens') or [])} screen(s); this file has one row per "
        f"(screen x readout) because the flat format carries assay_*, phenotype_* and the "
        f"effect column mappings, all of which vary by readout, and because effects.csv is "
        f"specified as one row per gene per screen_key. `screen_key` is the curator's own "
        f"screen key, suffixed `::<readout>` only where a screen has more than one "
        f"readout; notes.screens[*].grouping states the curator's own grouping. "
        f"{n_rows} row(s), {n_effect_rows:,} effect row(s). "
        f"Build status {db.get('status', 'unknown')!r}, "
        f"{db.get('primary_key_violations', 'unknown')} primary-key violation(s). "
        f"Values are renamed and reshaped only: nothing was filled in, corrected, "
        f"computed or dropped. Curator summary: "
        f"{str((run or {}).get('summary') or '')[:1500]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Flatten a curator run into out/.")
    ap.add_argument("--run", required=True, help="a finished curator run directory")
    ap.add_argument("--out", required=True, help="directory to write the three files to")
    args = ap.parse_args(argv)
    result = export_run(Path(args.run), Path(args.out))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
