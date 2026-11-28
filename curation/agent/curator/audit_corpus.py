"""Audit a directory of curator runs, read-only, against SCHEMA.md.

There is no ground truth for the corpus, so nothing here compares a value to a known
answer. Every check is either **internal** (the record contradicts itself or the schema)
or **structural** (the shape of the built data cannot be what the declaration claims).
That is a narrower question than "is this right", and it is the one that can be answered
at 46-study scale without a curator reading every paper.

Vocabularies, mandatory-field lists and block membership all come from a live parse of
SCHEMA.md. Nothing is hardcoded, so tightening the schema tightens the audit for free.

Findings carry a severity:

  ERROR  the record violates something SCHEMA.md states as MUST, or the data cannot be
         what was declared. Someone has to fix it.
  WARN   strongly suggestive of a curation mistake but not provably one — a stacked-arm
         duplication ratio, two screens that differ in nothing the schema records.
  INFO   worth knowing, not wrong: an honest gap, a study whose sources were incomplete.

Read-only by construction: every DuckDB is opened with `read_only=True`, so an audit can
never be the thing that modified the database it is auditing.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

#: SCHEMA.md §target_id — the identifier prefix must match the organism. Mirrors
#: `genes.SPECIES`; imported rather than restated where possible.
try:
    from curator.genes import SPECIES as _SPECIES
except Exception:                                                 # noqa: BLE001
    _SPECIES = {"NCBITaxon:9606": ("human", "ENSG"),
                "NCBITaxon:10090": ("mouse", "ENSMUSG"),
                "NCBITaxon:10116": ("rat", "ENSRNOG")}

#: Blocks whose fields are constant across a screen. Two screens of one study that agree
#: on every one of these differ in nothing the schema records as screen-defining, so the
#: splitting rule says they should have been one screen with several readouts.
SCREEN_CONSTANT_BLOCKS = ("cellular_system", "intervention")


@dataclass
class Finding:
    severity: str
    check: str
    study: str
    detail: str
    screen: str = ""
    count: int = 0
    evidence: Any = None

    def to_dict(self) -> dict:
        d = {"severity": self.severity, "check": self.check, "study": self.study,
             "detail": self.detail}
        if self.screen:
            d["screen"] = self.screen
        if self.count:
            d["count"] = self.count
        if self.evidence is not None:
            d["evidence"] = self.evidence
        return d


@dataclass
class Audit:
    findings: list[Finding] = dc_field(default_factory=list)
    stats: dict = dc_field(default_factory=dict)

    def add(self, severity, check, study, detail, **kw) -> None:
        self.findings.append(Finding(severity, check, study, detail, **kw))


def _tables(con) -> dict[str, pd.DataFrame]:
    out = {}
    for t in ("screen", "cellular_system", "intervention", "assay", "phenotype",
              "target", "effect"):
        try:
            out[t] = con.execute(f'SELECT * FROM "{t}"').df()
        except Exception:                                         # noqa: BLE001
            out[t] = pd.DataFrame()
    return out


def _filled(v) -> bool:
    if v is None:
        return False
    try:
        if pd.isna(v):
            return False
    except (TypeError, ValueError):
        pass
    return str(v).strip() not in ("", "nan", "<NA>", "None")


# ---------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------
#: `derived.FORBIDDEN_WHEN_NOT_CURATED` — for a screen recorded as
#: `identified_not_curated` these mandatory fields MUST be empty (there is no curated
#: data for a count to count, and no object to point at). Counting them as gaps would
#: penalise the pipeline for obeying the schema.
try:
    from curator.derived import FORBIDDEN_WHEN_NOT_CURATED as _NOT_CURATED_EMPTY
except Exception:                                                 # noqa: BLE001
    _NOT_CURATED_EMPTY = ("screen_data_url", "screen_annotation_release",
                          "screen_n_targets", "screen_n_phenotypes", "screen_data_object")


def check_must_completeness(a: Audit, schema, study: str, tabs: dict, derived_fields) -> dict:
    """Every mandatory field of every block, per screen and per readout.

    Derived fields are counted separately: they are computed at build time, so an empty
    one is a build defect rather than a curation gap — EXCEPT on a screen the record
    marks `identified_not_curated`, where the schema requires several of them to be
    empty. Those are excluded rather than reported, or the audit would flag conformance
    as an error.
    """
    per_screen = {}
    screen = tabs["screen"]
    if screen.empty:
        return per_screen

    readout_blocks = {"assay", "phenotype"}
    for _, srow in screen.iterrows():
        sid = srow.get("screen_id")
        not_curated = (str(srow.get("screen_curation_status") or "").strip()
                       == "identified_not_curated")
        exempt = set(_NOT_CURATED_EMPTY) if not_curated else set()
        missing_sourced, missing_derived = [], []
        for block in schema.blocks:
            must = schema.block(block).must
            if block in readout_blocks:
                continue
            df = tabs.get(block, pd.DataFrame())
            if block == "screen":
                row = srow
            elif block == "target":
                row = None                       # per-row table, checked separately
            elif block == "effect":
                row = None
            else:
                sub = df[df.get("screen_id") == sid] if "screen_id" in df else pd.DataFrame()
                row = sub.iloc[0] if len(sub) else None
            if row is None:
                continue
            for f in must:
                if f in exempt:
                    continue           # the schema requires this to be empty here
                if f in row.index and _filled(row[f]):
                    continue
                (missing_derived if f in derived_fields else missing_sourced).append(f)

        # readout-scoped blocks
        for block in ("assay", "phenotype"):
            df = tabs.get(block, pd.DataFrame())
            sub = df[df.get("screen_id") == sid] if "screen_id" in df else pd.DataFrame()
            if sub.empty:
                missing_sourced += [f"{block}.<no rows>"]
                continue
            for _, rrow in sub.iterrows():
                for f in schema.block(block).must:
                    if f in rrow.index and _filled(rrow[f]):
                        continue
                    (missing_derived if f in derived_fields else missing_sourced).append(
                        f"{f}@{rrow.get('readout')}")

        # per-row blocks: mandatory effect/target fields are satisfied by a populated column
        eff = tabs["effect"]
        e = eff[eff["screen_id"] == sid] if len(eff) and "screen_id" in eff else pd.DataFrame()
        for block in ("effect", "target"):
            for f in schema.block(block).must:
                if f in derived_fields or not_curated:
                    continue           # no curated rows: per-row fields cannot be filled
                if f in e.columns:
                    if len(e) and e[f].notna().any():
                        continue
                    missing_sourced.append(f)
                elif block == "target" and f in ("target_id", "target_name", "target_type"):
                    tgt = tabs["target"]
                    if not (len(tgt) and f in tgt.columns and tgt[f].notna().any()):
                        missing_sourced.append(f)

        total_must = sum(len(schema.block(b).must) for b in schema.blocks)
        per_screen[sid] = {"missing_sourced": sorted(set(missing_sourced)),
                           "missing_derived": sorted(set(missing_derived)),
                           "curation_status": "identified_not_curated" if not_curated
                                              else "curated",
                           "must_total": total_must - len(exempt)}
        if missing_derived:
            a.add("ERROR", "derived-field-empty", study,
                  f"{len(set(missing_derived))} mandatory DERIVED field(s) empty; these "
                  f"are computed at build time, so an empty one is a build defect",
                  screen=str(sid), count=len(set(missing_derived)),
                  evidence=sorted(set(missing_derived))[:8])
    return per_screen


def check_vocabularies(a: Audit, schema, study: str, tabs: dict) -> int:
    """Every closed-vocabulary field must hold a member. This is the one class of error
    that is decidable without reading the paper."""
    bad = 0
    readout_blocks = {"assay", "phenotype"}
    for block in schema.blocks:
        df = tabs.get(block, pd.DataFrame())
        if df.empty:
            continue
        for f in schema.block(block).must + schema.block(block).may:
            vocab = schema.vocabulary(block, f)
            if not vocab or f not in df.columns:
                continue
            allowed = set(vocab)
            vals = df[f].dropna().astype(str).str.strip()
            off = sorted({v for v in vals if v and v not in allowed})
            if off:
                bad += len(off)
                a.add("ERROR", "closed-vocabulary", study,
                      f"`{block}.{f}` holds {len(off)} value(s) outside its SCHEMA "
                      f"vocabulary", count=len(off),
                      evidence={"offending": off[:6], "allowed": vocab})
    return bad


def check_identifiers(a: Audit, schema, study: str, tabs: dict) -> None:
    """SCHEMA.md §target_id: an Ensembl identifier whose prefix matches the organism."""
    tgt, cs, eff = tabs["target"], tabs["cellular_system"], tabs["effect"]
    if len(tgt) and "target_id" in tgt:
        ids = tgt["target_id"].dropna().astype(str)
        non_ens = sorted({i for i in ids if not i.startswith("ENS")})
        if non_ens:
            a.add("ERROR", "target-id-not-ensembl", study,
                  f"{len(non_ens)} target_id value(s) are not Ensembl identifiers",
                  count=len(non_ens), evidence=non_ens[:6])

    # prefix vs organism, per screen — a silent species mix-up is the failure mode
    if len(eff) and len(cs) and "organism_ontology_term_id" in cs:
        for _, row in cs.iterrows():
            sid, org = row.get("screen_id"), str(row.get("organism_ontology_term_id") or "")
            spec = _SPECIES.get(org.strip())
            if not spec:
                continue
            prefix = spec[1]
            sub = eff[eff["screen_id"] == sid]
            if not len(sub):
                continue
            # A row whose source label has no Ensembl identifier is kept with an empty
            # target_id. That is an unresolved target, not another species' identifier.
            ids = sub["target_id"]
            has_id = ids.notna() & (ids.astype(str).str.strip() != "")
            n_empty = int((~has_id).sum())
            if n_empty:
                a.add("INFO", "target-id-unresolved", study,
                      f"{n_empty:,} of {len(sub):,} effect rows have no Ensembl identifier "
                      f"(the source label could not be resolved); they are kept with an "
                      f"empty target_id",
                      screen=str(sid), count=n_empty)
            sub = sub[has_id]
            wrong = sub[~sub["target_id"].astype(str).str.startswith(prefix)]
            if len(wrong):
                a.add("ERROR", "organism-prefix-mismatch", study,
                      f"organism {org} requires the {prefix} prefix, but "
                      f"{len(wrong):,} effect rows carry another species' identifier",
                      screen=str(sid), count=int(len(wrong)),
                      evidence=sorted(set(wrong["target_id"].astype(str)))[:5])


def check_effect_values(a: Audit, study: str, tabs: dict) -> dict:
    """Ranges that are true by definition, and population rates."""
    eff = tabs["effect"]
    if eff.empty:
        return {}
    stats = {"rows": int(len(eff))}
    for col, lo, hi in (("effect_pvalue", 0.0, 1.0), ("effect_fdr", 0.0, 1.0)):
        if col not in eff.columns:
            continue
        v = pd.to_numeric(eff[col], errors="coerce").dropna()
        stats[f"{col}_filled"] = int(len(v))
        out = v[(v < lo) | (v > hi)]
        if len(out):
            a.add("ERROR", "value-out-of-range", study,
                  f"{len(out):,} `{col}` value(s) outside [{lo}, {hi}]",
                  count=int(len(out)),
                  evidence={"min": float(v.min()), "max": float(v.max())})
    if "effect_logfc" in eff.columns:
        v = pd.to_numeric(eff["effect_logfc"], errors="coerce")
        stats["effect_logfc_filled"] = int(v.notna().sum())
        inf = int((~v.isna() & ~v.apply(lambda x: math.isfinite(float(x)))).sum())
        if inf:
            a.add("WARN", "non-finite-effect", study,
                  f"{inf:,} `effect_logfc` value(s) are not finite", count=inf)
        if v.notna().any() and float(v.abs().max()) > 50:
            a.add("WARN", "implausible-effect-magnitude", study,
                  f"max |effect_logfc| = {float(v.abs().max()):.1f}; a log2 fold change "
                  f"beyond ~50 usually means the column is not a log fold change",
                  evidence={"max_abs": float(v.abs().max())})
    return stats


def check_unmeasured_rows(a: Audit, study: str, tabs: dict) -> int:
    """Effect rows carrying no measured value at all.

    Not the same as a study that published only a fold change: this is a row with none of
    logfc, p-value, FDR or standard error. Two studies shipped 17,544 such rows under
    `status: ok` because the extraction declared an EMPTY column_mapping — the build
    validated the mappings it was given, and being given none passed silently.
    """
    eff = tabs["effect"]
    if eff.empty:
        return 0
    cols = [c for c in ("effect_logfc", "effect_pvalue", "effect_fdr",
                        "effect_standard_error") if c in eff.columns]
    if not cols:
        blank = eff
    else:
        blank = eff[eff[cols].isna().all(axis=1)]
    if not len(blank):
        return 0
    frac = len(blank) / len(eff)
    a.add("ERROR" if frac > 0.5 else "WARN", "rows-without-any-measurement", study,
          f"{len(blank):,} of {len(eff):,} effect rows ({100*frac:.1f}%) carry no "
          f"measured value at all — no logfc, p-value, FDR or standard error. Those rows "
          f"are target identifiers, not curated effect data.",
          count=int(len(blank)),
          evidence={"readouts": sorted(set(blank["readout"].astype(str)))[:6]}
                   if "readout" in blank.columns else None)
    return int(len(blank))


def check_ontology_consistency(a: Audit, study: str, tabs: dict) -> int:
    """One `cellular_system_name`, one ontology term — SCHEMA.md states it as a MUST.

    Violated because the block is curated once per screen by an independent sub-agent call
    with no shared state and no reconciliation afterwards. It is the same class of problem
    `genes.py` solves for `target_id` by resolving symbols once, after curation.
    """
    cs = tabs["cellular_system"]
    if cs.empty or "cellular_system_name" not in cs.columns:
        return 0
    col = "cellular_system_ontology_term_id"
    if col not in cs.columns:
        return 0
    bad = 0
    for nm, grp in cs.groupby(cs["cellular_system_name"].astype(str).str.strip()):
        terms = sorted({str(x).strip() for x in grp[col].dropna() if str(x).strip()})
        blanks = int(grp[col].isna().sum())
        if len(terms) > 1:
            bad += 1
            a.add("ERROR", "ontology-term-divergence", study,
                  f"`{nm}` resolves to {len(terms)} different ontology terms across this "
                  f"study's screens ({', '.join(terms)}); SCHEMA.md requires exactly one "
                  f"per name" + (f", and {blanks} screen(s) left it empty" if blanks else ""),
                  count=len(terms), evidence={"name": nm, "terms": terms, "blank": blanks})
        elif terms and blanks:
            a.add("WARN", "ontology-term-partly-blank", study,
                  f"`{nm}` has term {terms[0]} on some screens and none on {blanks} other(s) "
                  f"of the same study", count=blanks,
                  evidence={"name": nm, "term": terms[0]})
    return bad


def check_primary_key(a: Audit, study: str, tabs: dict) -> int:
    """SCHEMA.md §unit-of-curation: (screen_id, target_id, readout) is the primary key.

    A clean integer duplication ratio is the signature of a sheet that stacks several
    arms per target with no row filter to separate them — the whole sheet was taken for
    each readout, so every target appears once per stacked arm.
    """
    eff = tabs["effect"]
    if eff.empty or not {"screen_id", "target_id", "readout"} <= set(eff.columns):
        return 0
    dup = eff.duplicated(subset=["screen_id", "target_id", "readout"], keep=False)
    n = int(dup.sum())
    if not n:
        return 0

    key = ["screen_id", "readout", "target_id"]
    colliding = eff[dup]
    # Three different things collide on this key, and they need different verdicts.
    #
    #  * ANNOTATION MERGE — the rows came from DIFFERENT source labels (`PALM2`, `AKAP2`,
    #    `PALM2-AKAP2`) that current Ensembl merges into one gene. The library targeted
    #    them separately, the measurements are real and distinct, and
    #    `_source_target_label` tells them apart. Accepted, reported so nobody joins on
    #    target_id alone.
    #  * DUPLICATE SOURCE LABEL — one label appears twice. In this corpus that is always
    #    an Excel date corruption (`MARCH1` -> `2021-03-01`) collapsing two genes onto one
    #    label, so the rows are two different genes wearing one name.
    #  * STACKED ARMS — a clean integer duplication over most of the readout: the whole
    #    sheet was taken for each readout when it stacks several arms per target.
    #
    # Ratios are always computed against the FULL readout, never a filtered subset, or the
    # denominator becomes an artifact of this function.
    if "_source_target_label" in colliding.columns:
        nlab = colliding.groupby(key)["_source_target_label"].nunique()
        size = colliding.groupby(key).size()
        merge_keys = set(nlab[nlab == size].index)
        dup_label_keys = set(nlab[nlab < size].index)
    else:
        size = colliding.groupby(key).size()
        merge_keys, dup_label_keys = set(), set(size.index)

    if merge_keys:
        rows = int(sum(size[k] for k in merge_keys))
        ex = {}
        for k in list(merge_keys)[:3]:
            sub = colliding[(colliding["screen_id"] == k[0]) & (colliding["readout"] == k[1])
                            & (colliding["target_id"] == k[2])]
            ex[str(k[2])] = sorted(set(sub["_source_target_label"].astype(str)))
        a.add("WARN", "annotation-merge-collision", study,
              f"{len(merge_keys):,} key(s) / {rows:,} rows collide because current Ensembl "
              f"merges symbols the library targeted separately (e.g. {ex}). The "
              f"measurements are distinct and real; `_source_target_label` distinguishes "
              f"them. Do not join on target_id alone.",
              count=len(merge_keys), evidence=ex)

    for (sid, ro), grp in colliding.groupby(["screen_id", "readout"]):
        mine = {k for k in dup_label_keys if k[0] == sid and k[1] == ro}
        if not mine:
            continue
        whole = eff[(eff["screen_id"] == sid) & (eff["readout"] == ro)]   # FULL readout
        distinct = int(whole["target_id"].nunique())
        ratio = len(whole) / max(distinct, 1)
        affected = int(sum(size[k] for k in mine))
        frac = affected / max(len(whole), 1)
        stacked = frac > 0.5 and abs(ratio - round(ratio)) < 0.05 and round(ratio) >= 2
        if stacked:
            a.add("ERROR", "primary-key-collision", study,
                  f"{affected:,} of {len(whole):,} rows collide at a clean {round(ratio)}x "
                  f"ratio over {distinct:,} distinct targets — the sheet stacks "
                  f"{round(ratio)} arms per target and no row filter separates them, so "
                  f"the arms were folded into one readout",
                  screen=f"{sid}/{ro}", count=affected,
                  evidence={"duplication_ratio": round(ratio, 2),
                            "distinct_targets": distinct})
        else:
            labs = sorted({str(x) for k in mine for x in
                           colliding[(colliding["screen_id"] == k[0])
                                     & (colliding["readout"] == k[1])
                                     & (colliding["target_id"] == k[2])]
                           ["_source_target_label"]})[:4] \
                   if "_source_target_label" in colliding.columns else []
            a.add("WARN", "duplicate-source-label", study,
                  f"{len(mine)} target(s) / {affected:,} rows share one source label "
                  f"({labs}) — one label covering two genes, which in this corpus is an "
                  f"Excel date corruption of a MARCH/SEPT symbol",
                  screen=f"{sid}/{ro}", count=affected, evidence={"labels": labs})
    return n


def check_derived_consistency(a: Audit, study: str, tabs: dict) -> None:
    """The counts the build derived must equal the data it built.

    `screen_n_targets` and `screen_n_phenotypes` are computed from the curated rows, so a
    disagreement means the number and the table were produced from different states — the
    exact defect that let an earlier run ship `screen_n_targets = 18,928` against 18,930
    real rows.
    """
    screen, eff, pheno = tabs["screen"], tabs["effect"], tabs["phenotype"]
    if screen.empty:
        return
    for _, srow in screen.iterrows():
        sid = srow.get("screen_id")
        if str(srow.get("screen_curation_status") or "") == "identified_not_curated":
            continue
        sub = eff[eff["screen_id"] == sid] if len(eff) and "screen_id" in eff else pd.DataFrame()
        for fieldname, actual, what in (
                ("screen_n_targets", int(sub["target_id"].nunique()) if len(sub) else 0,
                 "distinct target_id in the effect table"),
                ("screen_n_phenotypes",
                 int(len(pheno[pheno["screen_id"] == sid])) if len(pheno) else 0,
                 "readout rows in the phenotype table")):
            if fieldname not in srow.index or not _filled(srow[fieldname]):
                continue
            try:
                claimed = int(float(str(srow[fieldname])))
            except (TypeError, ValueError):
                a.add("ERROR", "derived-count-not-numeric", study,
                      f"`{fieldname}` is {srow[fieldname]!r}, which is not a number",
                      screen=str(sid))
                continue
            if claimed != actual:
                a.add("ERROR", "derived-count-mismatch", study,
                      f"`{fieldname}` says {claimed:,} but there are {actual:,} "
                      f"{what}", screen=str(sid), count=abs(claimed - actual),
                      evidence={"claimed": claimed, "actual": actual})


def check_screen_splitting(a: Audit, schema, study: str, tabs: dict) -> None:
    """Over-splitting: two screens that agree on every screen-defining field.

    SCHEMA.md's rule is that `cellular_system_*` and `intervention_*` differences make
    separate screens, and `assay_*`/`phenotype_*` differences are readouts within one.
    Two screens identical across both screen-constant blocks therefore differ in nothing
    the schema records as screen-defining, and should have been one screen with several
    readouts.
    """
    screen = tabs["screen"]
    if len(screen) < 2:
        return
    sig = {}
    for _, srow in screen.iterrows():
        sid = srow.get("screen_id")
        parts = []
        for block in SCREEN_CONSTANT_BLOCKS:
            df = tabs.get(block, pd.DataFrame())
            sub = df[df.get("screen_id") == sid] if "screen_id" in df else pd.DataFrame()
            if sub.empty:
                parts.append((block, None))
                continue
            row = sub.iloc[0]
            for f in sorted(schema.block(block).must):
                parts.append((f, str(row[f]).strip() if f in row.index else None))
        sig.setdefault(tuple(parts), []).append(sid)

    for _key, sids in sig.items():
        if len(sids) < 2:
            continue
        a.add("WARN", "possible-over-split", study,
              f"{len(sids)} screens are identical across every mandatory "
              f"{'/'.join(SCREEN_CONSTANT_BLOCKS)} field. SCHEMA's splitting rule makes "
              f"those readouts of one screen unless they differ in something the schema "
              f"does not record — check the rationale.",
              count=len(sids), evidence=[str(s) for s in sids][:6])


def check_readout_structure(a: Audit, study: str, tabs: dict) -> None:
    """A readout that carries no effect rows, and readouts duplicated within a screen."""
    eff, pheno = tabs["effect"], tabs["phenotype"]
    if pheno.empty:
        return
    declared = {(r.get("screen_id"), r.get("readout")) for _, r in pheno.iterrows()}
    have = set()
    if len(eff) and {"screen_id", "readout"} <= set(eff.columns):
        have = {(a_, b_) for a_, b_ in eff[["screen_id", "readout"]].drop_duplicates().values}
    empty = sorted(declared - have)
    if empty and have:                     # if NOTHING was built, that is reported elsewhere
        a.add("WARN", "readout-without-data", study,
              f"{len(empty)} declared readout(s) carry no effect rows while other "
              f"readouts of the study do", count=len(empty),
              evidence=[f"{s}/{r}" for s, r in empty[:6]])
    dupes = pheno.groupby(["screen_id", "readout"]).size()
    dupes = dupes[dupes > 1]
    if len(dupes):
        a.add("ERROR", "duplicate-readout-row", study,
              f"{len(dupes)} (screen, readout) pair(s) have more than one phenotype row",
              count=int(len(dupes)))


def audit_run(a: Audit, schema, run_dir: Path, derived_fields) -> dict:
    study = run_dir.name
    rec = {"study": study}
    rj = run_dir / "run.json"
    if not rj.exists():
        a.add("ERROR", "no-run-json", study, "the run produced no run.json")
        return rec
    run = json.loads(rj.read_text())
    db = run.get("database") or {}
    rec.update(stop=run.get("stop"), status=db.get("status"),
               usd=run.get("usage", {}).get("usd", 0),
               screens=db.get("screens") or 0, readouts=db.get("readouts") or 0,
               effect_rows=db.get("effect_rows") or 0,
               not_curated=len(db.get("screens_not_curated") or []))

    if run.get("stop") != "finished":
        a.add("ERROR", "run-did-not-finish", study,
              f"run stopped with `{run.get('stop')}`")
    if db.get("status") == "incomplete":
        a.add("ERROR", "build-incomplete", study,
              f"{len(db.get('unresolved_mappings') or [])} mapping(s) could not be "
              f"executed, affecting {db.get('affected_rows_total', 0):,} rows",
              count=len(db.get("unresolved_mappings") or []))

    dbp = run_dir / "screens.duckdb"
    if not dbp.exists():
        if rec.get("screens"):
            a.add("ERROR", "no-database", study, "run reports screens but wrote no database")
        else:
            a.add("INFO", "no-database", study,
                  "no database written; the run declined to curate this study")
        return rec

    con = duckdb.connect(str(dbp), read_only=True)      # never opened read-write
    try:
        tabs = _tables(con)
    finally:
        con.close()

    if tabs["effect"].empty:
        nc = db.get("screens_not_curated") or []
        a.add("INFO" if nc else "WARN", "no-effect-data", study,
              (f"{len(nc)} screen(s) recorded as identified_not_curated: "
               f"{str(nc[0].get('reason'))[:120]}" if nc else
               "the build reported ok but produced no effect rows and gave no reason"),
              count=len(nc))

    per_screen = check_must_completeness(a, schema, study, tabs, derived_fields)
    rec["must"] = per_screen
    check_vocabularies(a, schema, study, tabs)
    check_identifiers(a, schema, study, tabs)
    rec["effect_stats"] = check_effect_values(a, study, tabs)
    rec["pk_collisions"] = check_primary_key(a, study, tabs)
    rec["unmeasured_rows"] = check_unmeasured_rows(a, study, tabs)
    rec["ontology_divergence"] = check_ontology_consistency(a, study, tabs)
    check_derived_consistency(a, study, tabs)
    check_screen_splitting(a, schema, study, tabs)
    check_readout_structure(a, study, tabs)
    # Counts come from the DATABASE, not from run.json: `curator rebuild` rewrites the
    # database without touching the run record, so a rebuilt study would otherwise be
    # audited against the numbers of the run that produced it.
    rec["effect_rows"] = int(len(tabs["effect"]))
    rec["screens"] = int(len(tabs["screen"]))
    rec["screen_ids"] = [str(s) for s in tabs["screen"].get("screen_id", pd.Series(dtype=str))]
    return rec


def cross_study(a: Audit, records: list[dict]) -> None:
    """Checks that only make sense over the whole corpus."""
    seen = defaultdict(list)
    for r in records:
        for sid in r.get("screen_ids") or []:
            seen[sid].append(r["study"])
    for sid, studies in seen.items():
        if len(studies) > 1:
            a.add("ERROR", "duplicate-screen-id", "<corpus>",
                  f"screen_id `{sid}` appears in {len(studies)} studies; it is a hash of "
                  f"doi|title and must be unique", count=len(studies),
                  evidence=studies[:5])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, help="directory of run output directories")
    ap.add_argument("--schema", required=True)
    ap.add_argument("--out", default=None, help="write the full JSON report here")
    ap.add_argument("--severity", default="INFO", choices=["ERROR", "WARN", "INFO"])
    args = ap.parse_args()

    from curator import derived as derived_mod
    from curator import schema as schema_mod
    schema = schema_mod.load(args.schema)
    derived_fields = set(derived_mod.DERIVED)

    a = Audit()
    records = []
    for d in sorted(Path(args.runs).iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name == "slurm":
            continue
        records.append(audit_run(a, schema, d, derived_fields))
    cross_study(a, records)

    # ---- report -----------------------------------------------------------------
    order = {"ERROR": 0, "WARN": 1, "INFO": 2}
    cutoff = order[args.severity]
    shown = [f for f in a.findings if order[f.severity] <= cutoff]
    by_check = Counter((f.severity, f.check) for f in a.findings)

    curated = [r for r in records if r.get("effect_rows")]
    total_must = sum(len(schema.block(b).must) for b in schema.blocks)
    filled, screens, denom = 0, 0, 0
    curated_filled, curated_denom, curated_screens = 0, 0, 0
    for r in records:
        for sid, m in (r.get("must") or {}).items():
            screens += 1
            tot = m.get("must_total", total_must)
            got = tot - len(m["missing_sourced"]) - len(m["missing_derived"])
            filled += got; denom += tot
            if m.get("curation_status") == "curated":
                curated_screens += 1; curated_filled += got; curated_denom += tot

    print("=" * 78)
    print(f"CORPUS AUDIT — {len(records)} runs, {screens} screens, "
          f"{sum(r.get('effect_rows', 0) for r in records):,} effect rows, "
          f"${sum(r.get('usd', 0) for r in records):.2f}")
    print("=" * 78)
    print(f"\nMANDATORY-FIELD COMPLETENESS")
    print(f"  all {screens} screens          : {filled}/{denom} "
          f"({100 * filled / max(denom, 1):.1f}%)")
    print(f"  {curated_screens} curated screens only : {curated_filled}/{curated_denom} "
          f"({100 * curated_filled / max(curated_denom, 1):.1f}%)")
    print(f"  (identified_not_curated screens are scored against a reduced denominator: "
          f"SCHEMA requires their counts/URLs to be empty)")
    gaps = Counter()
    for r in records:
        for m in (r.get("must") or {}).values():
            gaps.update(f.split("@")[0] for f in m["missing_sourced"])
    if gaps:
        print("  most-missed mandatory fields:")
        for f, n in gaps.most_common(10):
            print(f"    {n:4} screens  {f}")

    print(f"\nFINDINGS ({len(a.findings)} total)")
    for sev in ("ERROR", "WARN", "INFO"):
        rows = [(c, n) for (s, c), n in by_check.items() if s == sev]
        if not rows:
            continue
        print(f"  {sev}:")
        for c, n in sorted(rows, key=lambda x: -x[1]):
            print(f"    {n:4}  {c}")

    print(f"\nDETAIL (severity <= {args.severity})")
    for f in sorted(shown, key=lambda x: (order[x.severity], x.check, x.study)):
        loc = f"{f.study}" + (f" [{f.screen}]" if f.screen else "")
        print(f"  {f.severity:5} {f.check:28} {loc}")
        print(f"        {f.detail}")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"records": records, "findings": [f.to_dict() for f in a.findings],
             "summary": {"runs": len(records), "screens": screens,
                         "must_filled": filled, "must_total": denom,
                         "curated_screens": curated_screens,
                         "curated_must_filled": curated_filled,
                         "curated_must_total": curated_denom,
                         "by_check": {f"{s}:{c}": n for (s, c), n in by_check.items()}}},
            indent=1, default=str))
        print(f"\nfull report: {args.out}")
    return 1 if any(f.severity == "ERROR" for f in a.findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
