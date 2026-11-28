"""Deterministic database build. Applies what was declared; decides nothing.

Every judgement was already made upstream: the brain declared which rows belong to which
screen and readout, the extraction sub-agents declared which column carries which effect
field, and the resolver decided what each target label is. This module reads those
statements, applies them, computes the derived fields **last**, and writes the result.

It contains no fallback that guesses a column, no synonym table, and no repair of a value
it thinks looks wrong. If a declaration does not fit the data the build reports it — a
silent repair here would be a decision taken in the one place with the least information.

Output mirrors the schema's own blocks, keyed as SCHEMA.md §unit-of-curation requires:
the primary key of curated effect data is (screen_id, target_id, readout).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from . import derived, mappings, sources
from .genes import COMBINATION_TYPE, COMPONENT_SEP, components, is_accession


def _values(block: Optional[dict]) -> dict[str, str]:
    """field -> value for a curated block, dropping empties."""
    if not block:
        return {}
    return {f["field"]: f["value"] for f in block.get("fields", [])
            if str(f.get("value", "")).strip()}


def source_of(declaration: dict, screen: dict, readout: Optional[dict] = None) -> dict:
    """Where one readout's numbers live: path, sheet, target column, row filter.

    Studies say this at three different depths and mean the same thing. Schmidt puts
    every screen in one sheet and separates them by column values, so the statement is
    study-level. Shifrut puts each screen in its own workbook, so it is screen-level.
    A wide table with one column per cytokine puts a readout's effect column on the
    readout. One override chain answers all three: readout, then screen, then study.

    A readout that names its own file does NOT inherit the screen's row filter — that
    filter describes the screen's own sheet, and columns do not carry across files.
    """
    ro = readout or {}
    # The screen's own (path, sheet). A `sheet` named WITHOUT a `file` means "this sheet of
    # the inherited file" — it used to be silently ignored unless `file` was repeated, and
    # Schmidt and Goodman each spent a re-declaration discovering that.
    if screen.get("path"):
        s_path, s_sheet = screen["path"], screen.get("sheet")
    else:
        s_path = declaration["primary_path"]
        s_sheet = screen.get("sheet") or declaration.get("primary_sheet")
    if ro.get("path"):
        path, sheet = ro["path"], ro.get("sheet")
    else:
        path, sheet = s_path, (ro.get("sheet") or s_sheet)
    # A readout reading a different file OR sheet does not inherit the screen's row
    # filter — that filter describes the screen's own sheet; columns do not carry over.
    own_source = (path, sheet) != (s_path, s_sheet)

    row_filter = dict(ro.get("row_filter") or {})
    if not own_source:
        row_filter = {**(screen.get("row_filter") or {}), **row_filter}

    return {"path": path, "sheet": sheet,
            "target_column": (ro.get("target_column") or screen.get("target_column")
                              or declaration["target_column"]),
            "row_filter": row_filter,
            "row_grain": (ro.get("row_grain") or screen.get("row_grain")
                          or "one_row_per_target"),
            "effect_columns": dict(ro.get("effect_columns") or {})}


def is_data_less(screen: dict) -> bool:
    """A screen declared from the manuscript with no curatable per-target table."""
    return str(screen.get("data", "")).strip().lower() in ("none", "not_published",
                                                            "unreadable", "no")


def readouts_of(screen: dict) -> list[dict]:
    return screen.get("readouts") or [{"readout_key": "default", "row_filter": {}}]


def mask(df: pd.DataFrame, row_filter: dict, target_column: Optional[str] = None
         ) -> pd.Series:
    """Rows selected by `row_filter`. With `target_column`, rows whose target label is
    blank are excluded: a row with no target is never a target. Shifrut's vehicle sheet
    carries ~57k blank padding rows below its 19,114 genes; counted as targets they broke
    the join (non-unique blank keys) and collided on the primary key, and the run spent
    four declarations working around them before dropping the readout.

    The reject list below includes the literal string `NA`, and that is load-bearing.
    Battistello 2023's non-targeting control row carries `NA` as its symbol. Today
    `sources.read` lets pandas coerce that to NaN, so the row is dropped here by accident
    rather than on purpose -- which means the obvious hardening (`keep_default_na=False`,
    needed so that a real `NA` elsewhere survives as text) would, on its own, start
    curating a control row as a gene called NA. No HGNC, MGI or RGD symbol is `NA`, so
    rejecting it costs nothing and makes the two changes safe in either order."""
    m = pd.Series(True, index=df.index)
    for col, val in (row_filter or {}).items():
        if col not in df.columns:
            raise KeyError(f"row_filter names column {col!r}, which is not in the table "
                           f"(columns: {list(df.columns)})")
        m &= df[col].astype(str).str.strip() == str(val).strip()
    if target_column and target_column in df.columns:
        lab = df[target_column]
        m &= lab.notna() & ~lab.astype(str).str.strip().str.lower().isin(
            ["", "nan", "none", "null", "na", "n/a", "#n/a", "<na>"])
    return m


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _one_tail_signature(effect: pd.DataFrame) -> list[str]:
    """Readouts whose stored significance looks like one tail of a two-tailed source.

    This checks the VALUES, not the column names, and that is the whole point. The
    name-based check in `mappings.py` refuses a mapping that names `neg|p-value` while
    `pos|p-value` exists -- but it is blind in exactly the case that produces the bug.
    When a sheet is read with the title row as its header, the columns arrive as
    `Unnamed: 3`, `Unnamed: 4`, `Unnamed: 7`; the mapping names those, the tail is
    invisible, and the guard never fires. Battistello 2023 reproduced the defect on a
    re-run for precisely this reason.

    The signature is the ASYMMETRY, measured on Battistello's own numbers rather than
    guessed: on the side the stored tail ignores, 0% of targets reach p < 0.05 and the
    median p is 0.82-0.85, while 16-28% of the targets going the other way are
    significant. An earlier version of this check looked for a wall of p > 0.9 and
    missed the defect entirely -- only 37% of the ignored side sits that high.

    A two-tailed source does not trip it, because its enriched targets include some
    genuinely significant ones. A source that only ever published one tail will trip it,
    and that is wanted: nothing can be mapped differently, but a corpus consumer calling
    hits on FDR needs to know the enrichment direction was never tested.
    """
    needed = {"effect_logfc", "effect_pvalue"}
    if effect is None or not len(effect) or not needed <= set(effect.columns):
        return []
    out = []
    keys = ["screen_id"] + (["readout"] if "readout" in effect.columns else [])
    for key, g in effect.groupby(keys, dropna=False):
        lfc, p = _num(g["effect_logfc"]), _num(g["effect_pvalue"])
        up, down = (lfc > 0) & p.notna(), (lfc < 0) & p.notna()
        if up.sum() < 20 or down.sum() < 20:
            continue
        for side, other, lo, hi in (("positive", "negative", up, down),
                                    ("negative", "positive", down, up)):
            dead = float((p[lo] < 0.05).mean())
            live = float((p[hi] < 0.05).mean())
            med = float(p[lo].median())
            if dead <= 0.02 and live >= 0.08 and med > 0.5:
                name = key if isinstance(key, str) else "/".join(str(k) for k in key)
                out.append(
                    f"{name}: of the {int(lo.sum())} targets with a {side} "
                    f"effect_logfc, {dead:.0%} reach p < 0.05 and the median "
                    f"effect_pvalue is {med:.2f}, while "
                    f"{live:.0%} of the {int(hi.sum())} {other}-going targets are "
                    f"significant at 0.05. That is the shape of ONE tail of a "
                    f"two-tailed source (a MAGeCK neg|/pos| gene_summary, typically) "
                    f"stored for every target regardless of its own direction. Check "
                    f"the sheet's header offset -- if the columns are named "
                    f"'Unnamed: N' the real header is sitting in the data -- then map "
                    f"effect_pvalue/effect_fdr with operation 'choose_by_sign'.")
                break
    return out


def build(*, schema, declaration: dict, curated: dict, out_dir: str | Path,
          resolutions: Optional[dict] = None) -> dict:
    """Materialise the database.

    `resolutions[screen_key]` carries the target resolution for that screen:
    `target_id` (label -> Ensembl id), `canonical` (label -> canonical symbol),
    `release`, `verdict` and `reason`. Absent means no resolution ran, and the build
    says so rather than passing bare symbols off as identifiers.
    """
    out_dir = Path(out_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    resolutions = resolutions or {}

    frames = mappings.Frames()
    rows: dict[str, list] = {b: [] for b in schema.blocks}
    problems: list[str] = []
    short_tables: set = set()          # delimited files reported as missing malformed rows
    mapping_reports: list[mappings.Report] = []
    derivation_notes: list[str] = []
    skipped: list[dict] = []
    #: screen_key -> {rows_resolved, rows_unresolved_kept, rows_excluded{kind: n}}
    target_resolution: dict[str, dict] = {}

    for spec in declaration.get("screens", []):
        key = spec["screen_key"]
        entry = curated.get(key)
        if not entry:
            problems.append(f"screen {key!r} was declared but never curated; skipped")
            continue

        blocks = entry.get("blocks", {})
        res = resolutions.get(key) or {}
        tid_map = res.get("target_id") or {}
        canon_map = res.get("canonical") or {}
        # Labels the resolution sub-agent classified as controls / non-gene units. Runs
        # made before this map was recorded have none, so their controls are kept as
        # unresolved rows rather than silently dropped.
        excluded_labels = (res.get("adjudication") or {}).get("excluded_labels") or {}
        curatable = res.get("verdict", "curatable") != "not_a_gene_screen"
        # A screen declared from the paper whose per-target results are not published, or
        # are published only in a form the schema cannot hold (e.g. per-donor values with no
        # per-target summary), is recorded as identified_not_curated with that reason. It
        # carries metadata and no effect rows; nothing is computed to fill it.
        data_less = is_data_less(spec)
        if data_less:
            curatable = False
        if not resolutions and not data_less:
            problems.append(f"screen {key!r}: no target resolution ran; target_id would "
                            f"be a bare symbol, which SCHEMA.md forbids")

        target_map = mappings.collect(blocks.get("target"))
        effect_map = mappings.collect(blocks.get("effect"))
        # Which mandatory effect fields did extraction report the sources cannot supply?
        # A screen whose table publishes only a rank metric has no effect size to map, and
        # the sub-agent says exactly that. Distinguishing "not published" from "not mapped"
        # is the difference between an honest identified_not_curated and a defect.
        unavailable = {m.get("field") for m in
                       (blocks.get("effect") or {}).get("must_field_report", [])
                       if str(m.get("status", "")).startswith("unavailable")}
        effect_vals = _values(blocks.get("effect"))
        readouts = readouts_of(spec)

        screen_effects: list[pd.DataFrame] = []
        readout_rows: list[tuple[str, dict, dict]] = []
        no_effect_reason = (str(spec.get("not_curated_reason") or "per-target results are "
                                "not published in a curatable form") if data_less else "")

        for r in readouts:
            rk = r["readout_key"]
            slot = entry.get("readouts", {}).get(rk, {})
            readout_rows.append((rk, _values(slot.get("assay")),
                                 _values(slot.get("phenotype"))))
            if not curatable:
                continue

            src = source_of(declaration, spec, r)
            df = frames.get(src["path"], src["sheet"])
            n_bad = sources.skipped_rows(src["path"], src["sheet"])
            if n_bad and (src["path"], src["sheet"]) not in short_tables:
                short_tables.add((src["path"], src["sheet"]))
                problems.append(
                    f"{Path(src['path']).name}: {n_bad:,} row(s) have more fields than the "
                    f"header and were left out when the file was read; effect rows built "
                    f"from it cannot include them")
            target_col = src["target_column"]
            if target_col not in df.columns:
                problems.append(
                    f"screen {key!r} readout {rk!r}: declared target_column "
                    f"{target_col!r} is not in {Path(src['path']).name}"
                    f"/{src['sheet']} (columns: {list(df.columns)})")
                continue
            sel = df[mask(df, src["row_filter"], target_col)]
            if sel.empty:
                problems.append(f"screen {key!r} readout {rk!r}: filter "
                                f"{src['row_filter']} matched 0 rows of "
                                f"{Path(src['path']).name}/{src['sheet']}")
                continue

            # A wide table carries one effect column per readout, so the readout's own
            # declaration wins over the screen-level one wherever it says anything.
            over = {}
            for f, c in src["effect_columns"].items():
                one = mappings.normalise(c, schema_field=f)
                if one:
                    over[f] = one
            emap = {**effect_map, **over}
            label = sel[target_col].astype(str).str.strip()
            eff = pd.DataFrame({"readout": rk, "_label": label})
            # SCHEMA.md §target_id: the id MUST be an Ensembl identifier and MUST NOT be
            # a bare symbol. A label the resolver could not place is dropped, not
            # emitted with its symbol standing in for an accession.
            eff["target_id"] = label.map(tid_map)
            nm = target_map.get("target_name")
            name_col = nm.column if nm and nm.operation == "column" else None
            src_name = (sel[name_col].astype(str).str.strip()
                        if name_col in sel.columns else label)
            eff["target_name"] = label.map(canon_map).fillna(src_name)

            # Every declared mapping is validated against the real frame and executed
            # here. A mapping that will not run yields no column and an unresolved
            # report — never a column of nulls standing in for a statistic the study
            # did not publish.
            lfc_map = emap.get("effect_logfc")
            lfc_column = (lfc_map.column if lfc_map and lfc_map.operation == "column"
                          and not lfc_map.file else "")
            for fld in ("effect_logfc", "effect_pvalue", "effect_fdr",
                        "effect_standard_error"):
                m = emap.get(fld)
                if m is None:
                    eff[fld] = pd.NA
                    continue
                values, report = mappings.resolve(
                    m, sel=sel, label=label, frames=frames,
                    screen_key=key, readout_key=rk,
                    default_direction_column=lfc_column)
                mapping_reports.append(report)
                eff[fld] = pd.NA if values is None else values
            # A readout-level `effect` block (curated for each readout of a multi-readout
            # screen) states its own control and test; the screen-level block is the
            # fallback. One screen-level sentence for every readout was the commonest
            # vacuous answer: "readout-specific: X uses ..., Y uses ...".
            ro_eff = _values(slot.get("effect"))
            for fld in ("effect_control_definition", "effect_statistical_test"):
                eff[fld] = ro_eff.get(fld) or effect_vals.get(fld)

            # `repeated_per_target`: the sheet has one row per GUIDE but the effect
            # columns already hold the gene-level value, repeated on each of that gene's
            # guide rows. Keeping them all would put four identical rows on one primary
            # key. Collapsing is only safe if the values really ARE identical, so that is
            # checked rather than assumed — a column that varies within a target is
            # genuinely per-guide data, and silently keeping one guide would be inventing
            # an aggregate the study never published.
            if src["row_grain"] == "repeated_per_target":
                value_cols = [c for c in ("effect_logfc", "effect_pvalue", "effect_fdr",
                                          "effect_standard_error") if c in eff.columns]
                varying_labels: set = set()
                for c in value_cols:
                    v = pd.to_numeric(eff[c], errors="coerce")
                    if not v.notna().any():
                        continue
                    spread = pd.to_numeric(
                        v.groupby(eff["_label"]).transform(lambda s: s.max() - s.min()),
                        errors="coerce").fillna(0)
                    varying_labels |= set(eff.loc[spread > 1e-9, "_label"].unique())
                # Per target, not all-or-nothing. Refusing the whole readout because a
                # handful of labels disagree throws away 19,638 correctly-repeated genes to
                # protect 2 — and in zhao2021 those 2 were Excel date corruptions
                # (`43160`, `43161`) that merged two distinct genes under one label, so the
                # disagreement was in the LABEL, not the measurement. Collapse the targets
                # whose values are genuinely identical; keep every row of the ones that are
                # not, since discarding a real per-guide difference is the unrecoverable error.
                if varying_labels:
                    keep = eff["_label"].isin(varying_labels)
                    before = len(eff)
                    eff = pd.concat([eff[keep],
                                     eff[~keep].drop_duplicates(subset=["_label"],
                                                                keep="first")])
                    problems.append(
                        f"screen {key!r} readout {rk!r}: row_grain=repeated_per_target "
                        f"collapsed {before:,} guide rows to {len(eff):,} rows. "
                        f"{len(varying_labels)} label(s) had values that differ within the "
                        f"target ({sorted(varying_labels)[:4]}) and were left uncollapsed — "
                        f"usually one label covering two genes, e.g. an Excel date "
                        f"corruption; they will collide on the primary key.")
                else:
                    before = len(eff)
                    eff = eff.drop_duplicates(subset=["_label"], keep="first")
                    problems.append(
                        f"screen {key!r} readout {rk!r}: row_grain=repeated_per_target "
                        f"collapsed {before:,} guide rows to {len(eff):,} target rows "
                        f"(values verified identical within each target)")

            # A readout whose rows carry NO measured value is not curated data — it is a
            # list of gene names. Two studies shipped 17,544 such rows under `status: ok`
            # because `column_mapping` was EMPTY: validation only checks the mappings that
            # exist, so declaring none passed silently. "No mapping" is the same defect as
            # "a mapping that will not run", and is reported the same way.
            MEASURES = ("effect_logfc", "effect_pvalue", "effect_fdr",
                        "effect_standard_error")
            measured = [c for c in MEASURES
                        if c in eff.columns and eff[c].notna().any()]
            if not measured and unavailable >= {"effect_logfc", "effect_pvalue",
                                                "effect_fdr"}:
                # The study publishes no effect size. SCHEMA's effect block cannot be
                # satisfied by a rank, so these rows are gene names, not curated data:
                # drop them and let the screen fall to identified_not_curated with the
                # reason extraction already gave. Emitting 17,436 rows of bare identifiers
                # under `status: ok` is what this replaces.
                why = next((m.get("reason") for m in
                            (blocks.get("effect") or {}).get("must_field_report", [])
                            if m.get("field") == "effect_logfc"), "")
                no_effect_reason = (
                    f"the sources publish no effect size for this screen, only a rank "
                    f"metric: {str(why)[:200]}")
                problems.append(
                    f"screen {key!r} readout {rk!r}: {len(eff):,} rows dropped — no "
                    f"effect size is published (extraction reported effect_logfc, "
                    f"effect_pvalue and effect_fdr all unavailable), so the screen is "
                    f"recorded as identified_not_curated rather than as rows of bare "
                    f"target identifiers")
                continue
            if not measured:
                rep = mappings.Report(
                    screen_key=key, readout_key=rk, schema_field="effect_logfc",
                    file="", sheet=src["sheet"], operation="(none declared)",
                    expected_source_rows=int(len(sel)), affected_rows=int(len(eff)),
                    resolved=False,
                    reason=("no effect measurement was mapped for this readout — "
                            "column_mapping declared none of effect_logfc, effect_pvalue, "
                            "effect_fdr or effect_standard_error, so the rows carry only "
                            "target identifiers. Map the column that holds the effect, or "
                            "record the screen as identified_not_curated."))
                mapping_reports.append(rep)

            # A label without an Ensembl identifier is one of two different things, and
            # only one of them may be dropped:
            #   * a control or a non-gene unit, as classified by the resolution
            #     sub-agent — not a target, excluded and counted;
            #   * a gene symbol the identifier service could not place (withdrawn,
            #     provisional, no gene model, or ambiguous between loci) — a real
            #     published measurement. It is KEPT, with target_id empty and the source
            #     spelling in `_source_target_label`. Deleting it lost 165 genes with
            #     complete published LFC and FDR from one Schmidt screen, and the count
            #     reached no consumer artifact. An empty target_id says "we could not
            #     resolve this", which is true; a missing row says "the study did not
            #     measure this", which is false.
            no_id = eff["target_id"].isna()
            kind = eff["_label"].map(excluded_labels)
            drop = no_id & kind.notna()
            keep_unresolved = no_id & kind.isna()
            eff["_target_resolution"] = "resolved"
            eff.loc[keep_unresolved, "_target_resolution"] = "unresolved"
            n_excl = int(drop.sum())
            n_unres = int(keep_unresolved.sum())
            tr = target_resolution.setdefault(key, {"rows_resolved": 0,
                                                    "rows_unresolved_kept": 0,
                                                    "rows_excluded": {}})
            tr["rows_resolved"] += int((~no_id).sum())
            tr["rows_unresolved_kept"] += n_unres
            for k_, n_ in kind[drop].value_counts().items():
                tr["rows_excluded"][k_] = tr["rows_excluded"].get(k_, 0) + int(n_)
            if n_excl or n_unres:
                problems.append(
                    f"screen {key!r} readout {rk!r}: {n_unres:,} of {len(eff):,} rows "
                    f"have no Ensembl identifier and are KEPT with an empty target_id "
                    f"(`_target_resolution`='unresolved'); {n_excl:,} rows were excluded "
                    f"as controls or non-gene units "
                    f"({kind[drop].value_counts().to_dict()})")
            # SCHEMA.md §target_name: "Where the source publication uses a different or
            # outdated symbol, curators SHOULD record the canonical symbol here and retain
            # the source's spelling in the curation provenance." `target_name` is
            # canonicalised above, so without this the source spelling is gone — and when
            # annotation has MERGED two library entries into one gene (PALM2 + AKAP2 ->
            # PALM2AKAP2), the rows that collide on the primary key become indistinguishable
            # from each other. Kept as provenance, underscore-prefixed because it is not a
            # SCHEMA field.
            keep = eff[~drop].rename(columns={"_label": "_source_target_label"})
            screen_effects.append(keep)

        eff_all = (pd.concat(screen_effects, ignore_index=True)
                   if screen_effects else pd.DataFrame())

        # ---- the strict effect-completeness rule -------------------------------
        # SCHEMA's effect block makes effect_logfc, effect_pvalue, effect_fdr,
        # effect_control_definition and effect_statistical_test all mandatory, and gives
        # no provision for a source that publishes only some of them. Ruling of
        # 2026-11-08: enforce that literally. A screen missing any one of them entirely
        # is recorded `identified_not_curated` with the gap named, rather than as rows
        # carrying a mandatory field that is empty for every target.
        #
        # This is not a small rule. Measured over the 2026-11-08 batch it moves 18 of 28
        # curated screens and 188,157 of 294,379 effect rows, and reduces six studies to
        # metadata only -- Molony (174,123 rows), Patterson (6,479), LaFleur (5,394),
        # Guo (674), Belanger (656), Pretto (497). In all of those but Pretto the source
        # publishes a gene-level log fold change and simply never published per-gene
        # p-values. The rule was reaffirmed with those numbers in hand, so it is applied
        # deliberately and not as an accident of missing data.
        #
        # The mappings stay declared in `curated.json`; only the rows are withheld. So if
        # the rule is ever relaxed, a rebuild restores every one of these screens at no
        # model cost.
        incomplete: list[str] = []
        if len(eff_all):
            for fld in schema.block("effect").must:
                if fld not in eff_all.columns:
                    incomplete.append(fld)
                    continue
                col = eff_all[fld]
                filled = col.notna() & (col.astype(str).str.strip() != "")
                if not bool(filled.any()):
                    incomplete.append(fld)
        if incomplete:
            no_effect_reason = (
                f"SCHEMA's effect block requires "
                f"{', '.join(schema.block('effect').must)}; this source publishes no "
                f"value for {', '.join(incomplete)} on any target, so the screen is "
                f"recorded as identified_not_curated rather than as "
                f"{len(eff_all):,} rows whose mandatory "
                f"{'fields are' if len(incomplete) > 1 else 'field is'} empty for every "
                f"target. The column mappings remain declared, so a rebuild restores the "
                f"rows if the requirement changes.")
            # The per-readout notes above say rows "are KEPT"; none of this screen's rows
            # reach the database, so those notes would now be false.
            kept_note = f"screen {key!r} readout "
            problems[:] = [p for p in problems
                           if not (p.startswith(kept_note) and "are KEPT with an empty" in p)]
            problems.append(f"screen {key!r}: withheld {len(eff_all):,} effect row(s) "
                            f"-- no value for {incomplete} on any target")
            eff_all = eff_all.iloc[0:0]
            screen_effects = []

        n_targets = int(eff_all["target_id"].nunique()) if len(eff_all) else 0
        is_curated = curatable and bool(len(eff_all))

        # ---- derived fields, computed here and nowhere else --------------------
        screen_row, iv_row, notes = derived.apply(
            schema,
            screen_row=_values(blocks.get("screen")),
            screen_key=key,
            intervention_row=_values(blocks.get("intervention")),
            n_targets=n_targets if is_curated else None,
            n_readouts=len(readout_rows),
            curated=is_curated,
            annotation_release=res.get("release"),
            # The no-effect reason wins: the resolver's reason is about symbol lookup and
            # is populated even for a curatable screen, so it answers the wrong question
            # when what the record needs is why the screen is NOT curated.
            not_curated_reason=no_effect_reason or res.get("reason", ""))
        derivation_notes += [f"{key}: {n}" for n in notes]
        screen_id = screen_row["screen_id"]

        if not is_curated:
            skipped.append({"screen_key": key, "screen_id": screen_id,
                            "reason": screen_row.get("screen_not_curated_reason")})

        tr_ = target_resolution.get(key, {})
        rows["screen"].append({**screen_row, "_screen_key": key,
                               "_n_unresolved_target_rows": tr_.get("rows_unresolved_kept", 0),
                               "_title_declared": spec.get("title"),
                               "_split_rationale": spec.get("rationale")})
        rows["cellular_system"].append({"screen_id": screen_id,
                                        **_values(blocks.get("cellular_system"))})
        rows["intervention"].append({"screen_id": screen_id, **iv_row})
        for rk, assay_v, pheno_v in readout_rows:
            rows["assay"].append({"screen_id": screen_id, "readout": rk, **assay_v})
            rows["phenotype"].append({"screen_id": screen_id, "readout": rk, **pheno_v})

        if len(eff_all):
            eff_all.insert(0, "screen_id", screen_id)
            rows["effect"].append(eff_all)
            # SCHEMA.md §target_type: "It MUST be `combination` exactly when
            # `target_id` carries more than one component, and `gene` exactly when it
            # carries one — the two fields MUST NOT disagree." So the type is read off
            # the identifier rather than asked of anyone; nothing else can make them
            # disagree.
            single = schema.required_value("target", "target_type") or "gene"
            rows["target"] += [{"target_id": t, "target_name": n,
                                "target_type": (COMBINATION_TYPE
                                                if COMPONENT_SEP in str(t) else single)}
                               for t, n in zip(eff_all["target_id"], eff_all["target_name"])
                               if pd.notna(t)]

    effect = (pd.concat(rows.pop("effect"), ignore_index=True)
              if rows.get("effect") else
              # No screen carried effect rows (every screen identified_not_curated). The
              # table still gets its full column set, so readers that select effect_logfc
              # etc. find an empty, well-formed table rather than a missing column.
              pd.DataFrame(columns=["screen_id", "readout", "target_id", "target_name",
                                    "effect_logfc", "effect_pvalue", "effect_fdr",
                                    "effect_standard_error", "effect_control_definition",
                                    "effect_statistical_test", "_source_target_label",
                                    "_target_resolution"]))

    # SCHEMA.md §cellular_system_ontology_term_id: "Within a dataset, a given
    # `cellular_system_name` MUST resolve to exactly one `cellular_system_ontology_term_id`.
    # The same described system cannot be two cell types."
    #
    # Nothing upstream enforces it. `cellular_system` is curated once per SCREEN by an
    # independent sub-agent call, so six screens of one study are six unrelated judgements:
    # akana2026's four A375 screens produced CLO:0009058, CLO:0009348 and two blanks — two of
    # them from the *same* evidence sentence. Detected here because it is a property of the
    # assembled record, not of any single screen.
    cs_rows = rows.get("cellular_system") or []
    by_name: dict[str, dict[str, list]] = {}
    for r in cs_rows:
        nm = str(r.get("cellular_system_name") or "").strip()
        tm = str(r.get("cellular_system_ontology_term_id") or "").strip()
        if nm and tm:
            by_name.setdefault(nm, {}).setdefault(tm, []).append(r.get("screen_id"))
    for nm, terms in by_name.items():
        if len(terms) > 1:
            problems.append(
                f"cellular_system_name {nm!r} resolves to {len(terms)} different ontology "
                f"terms across this study's screens "
                f"({', '.join(sorted(terms))}) — SCHEMA.md requires exactly one per name. "
                f"The same described system cannot be two cell types.")

    # Annotation drift: the library was designed against an older build, and current
    # Ensembl has since merged entries. Reported explicitly because the collision it causes
    # is not a curation mistake and should not be read as one.
    if len(effect) and "_source_target_label" in effect.columns:
        merged = (effect.groupby("target_id")["_source_target_label"]
                  .nunique().pipe(lambda s: s[s > 1]))
        if len(merged):
            ex = {}
            for tid in list(merged.index)[:4]:
                ex[tid] = sorted(set(
                    effect.loc[effect["target_id"] == tid, "_source_target_label"]))
            problems.append(
                f"{len(merged)} gene id(s) were reached by more than one source label — "
                f"the library targeted them as separate entries and current annotation "
                f"merges them (e.g. {ex}). Their rows carry different measurements and "
                f"collide on the primary key; the source spelling is retained in "
                f"`_source_target_label`.")

    # SCHEMA.md §unit-of-curation: a curated screen MUST NOT hold two effect values for
    # one (screen_id, target_id, readout). Report a collision rather than dedupe it —
    # it means two arms were folded into one screen, and dropping a side is exactly the
    # silent loss the schema warns about.
    n_dupes = 0
    if len(effect):
        # An unresolved row has no target_id; it is identified by its source label, so
        # two unresolved labels never collide with each other on a shared null.
        _pk = effect["target_id"].astype(object).where(
            effect["target_id"].notna(),
            "label:" + effect.get("_source_target_label", pd.Series("", index=effect.index))
            .astype(str))
        dupes = (effect.assign(_pk=_pk)
                 .duplicated(subset=["screen_id", "_pk", "readout"], keep=False))
        n_dupes = int(dupes.sum())
        if n_dupes:
            problems.append(
                f"{n_dupes} effect rows collide on (screen_id, target_id, readout) — two "
                f"arms are folded into one screen/readout: "
                f"{effect[dupes].groupby(['screen_id', 'readout']).size().head(6).to_dict()}")

    target = (pd.DataFrame(rows.pop("target")).drop_duplicates(subset=["target_id"])
              if rows.get("target") else
              pd.DataFrame(columns=["target_id", "target_name", "target_type"]))

    # SCHEMA.md §target_id: every component of a composite identifier "MUST satisfy the
    # two rules above — a real Ensembl gene identifier". Checking the whole string's
    # prefix would pass `ENSG00000141510|BATF3`, which is exactly the bare symbol the
    # schema forbids, hiding in a combination.
    bad_ids = [t for t in target["target_id"].astype(str)
               if not all(is_accession(c) for c in components(t))] if len(target) else []
    if bad_ids:
        problems.append(f"{len(bad_ids)} target_id values are not Ensembl identifiers "
                        f"(or composites of them); SCHEMA.md §target_id forbids a bare "
                        f"gene symbol. First: {bad_ids[:5]}")

    # A block with no rows still gets its columns, from the schema. A study where every
    # screen was skipped should produce an empty, well-formed database rather than a
    # table with no columns at all.
    def _empty_columns(name: str) -> list[str]:
        head = (["screen_id", "readout"] if name in ("assay", "phenotype")
                else [] if name == "screen" else ["screen_id"])
        return head + [f for f in schema.block(name).must if f not in head]

    tables = {name: (pd.DataFrame(vals) if vals
                     else pd.DataFrame(columns=_empty_columns(name)))
              for name, vals in rows.items()}
    tables["effect"] = effect
    tables["target"] = target

    # Exhaustive, row-anchored provenance check of every emitted effect value (verify.py).
    from . import verify
    try:
        provenance = verify.verify_effects(
            declaration=declaration, curated=curated, effect=effect, frames=frames,
            screen_ids={r.get("_screen_key"): r.get("screen_id")
                        for r in (rows.get("screen") or [])})
    except Exception as exc:                                  # noqa: BLE001
        provenance = {"error": f"{type(exc).__name__}: {exc}"}
    if provenance.get("mismatched"):
        problems.append(f"provenance check: {provenance['mismatched']:,} of "
                        f"{provenance['checked']:,} effect values are not found in their "
                        f"own target's source row")

    import duckdb
    db_path = out_dir / "screens.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    try:
        for name, tdf in tables.items():
            con.register("_t", tdf.astype(object).where(pd.notna(tdf), None))
            con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _t')
            con.unregister("_t")
            # DuckDB writes the parquet itself — pandas' writer needs pyarrow, which is
            # deliberately absent from this environment.
            con.execute(f"""COPY "{name}" TO '{out_dir / "tables" / f"{name}.parquet"}'
                            (FORMAT PARQUET)""")
    finally:
        con.close()

    # curated.json keeps the sub-agent output plus a resolution SUMMARY; the id maps
    # themselves are tens of thousands of entries per screen and live in their own file,
    # so `rebuild` can reproduce the database without calling the model again.
    # `table_headers` is what makes a rebuild reproduce the same tables. The
    # `set_table_header` registry is in-process, so without this a rebuild reads every
    # sheet at offset 0: the declared column names are simply absent and the screen comes
    # out with no effect rows and a misleading reason. Raynor 2024 lost 4,767 rows that
    # way before this was recorded.
    try:
        from . import sources as _sources
        table_headers = _sources.declared_headers()
    except Exception:                                              # noqa: BLE001
        table_headers = []
    (out_dir / "curated.json").write_text(
        json.dumps({"declaration": declaration, "curated": curated,
                    "table_headers": table_headers,
                    "resolution_summary": {
                        k: {kk: vv for kk, vv in (v or {}).items()
                            if kk not in ("target_id", "canonical")}
                        for k, v in resolutions.items()}},
                   indent=2, default=str), encoding="utf-8")
    (out_dir / "resolutions.json").write_text(
        json.dumps(resolutions, indent=2, default=str), encoding="utf-8")

    # A build with an unresolved mapping is INCOMPLETE, not successful. Some column the
    # curation asked for could not be read, and the rows that depended on it are empty
    # for a reason that has nothing to do with what the study reported.
    unresolved = [r for r in mapping_reports if not r.resolved]
    required = set(schema.block("effect").must)
    blocking = [r for r in unresolved if r.schema_field in required]
    status = "incomplete" if unresolved else "ok"

    one_tail = _one_tail_signature(effect)
    if one_tail:
        problems = list(problems) + one_tail

    result = {
        "status": status,
        "ok": not unresolved,
        "database": str(db_path),
        "one_tail_significance": one_tail,
        "tables": {n: int(len(t)) for n, t in tables.items()},
        "screens": int(len(tables["screen"])),
        "screens_not_curated": skipped,
        "readouts": int(len(tables["phenotype"])),
        "effect_rows": int(len(effect)),
        "distinct_targets": int(effect["target_id"].nunique()) if len(effect) else 0,
        "effect_rows_unresolved_target": (int(effect["target_id"].isna().sum())
                                          if len(effect) else 0),
        "target_resolution": target_resolution,
        "primary_key_violations": n_dupes,
        "provenance_check": {k: v for k, v in provenance.items() if k != "readouts"},
        "provenance_by_readout": provenance.get("readouts"),
        "non_ensembl_target_ids": len(bad_ids),
        "derived_field_notes": derivation_notes,
        "mapping_report": [r.to_dict() for r in mapping_reports],
        "unresolved_mappings": [r.to_dict() for r in unresolved],
        "unresolved_required_mappings": [r.to_dict() for r in blocking],
        "problems": problems,
    }
    if unresolved:
        result["error"] = mappings.render_unresolved(mapping_reports)
        result["affected_rows_total"] = sum(r.affected_rows for r in unresolved)
    (out_dir / "mapping_report.json").write_text(
        json.dumps({"status": status,
                    "mappings": [r.to_dict() for r in mapping_reports]},
                   indent=2, default=str), encoding="utf-8")
    return result
