"""Full provenance check of every curated effect value. Deterministic, no model.

The experiment's traceability metric sampled 40 values per screen and asked only whether
each number appears ANYWHERE in ANY source file. That cannot see a correct table attached
to the wrong genes. This check is exhaustive and row-anchored: for every effect row, the
emitted value must be present in a source row belonging to THAT row's own target label —
in the readout's own sheet, under its declared row filter, or in a declared foreign table
joined on that label. It re-reads the sources and the built database independently of the
code path that built them, so a join, filter or sign-selection bug shows up as a mismatch.

What it does NOT decide is whether the right COLUMN was chosen (an LFC mapped from the
p-value column still lives in the gene's own row). That is a semantic question; the
mapping ensemble (several independent mapping declarations, executed and compared) is
what answers it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import pandas as pd

from . import mappings

VALUE_FIELDS = ("effect_logfc", "effect_pvalue", "effect_fdr", "effect_standard_error")


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _row_values(df: pd.DataFrame, key_col: str) -> dict[str, list[float]]:
    """label -> every numeric cell of every row carrying that label."""
    out: dict[str, list[float]] = {}
    if key_col not in df.columns:
        return out
    num = df.apply(pd.to_numeric, errors="coerce")
    labels = df[key_col].astype(str).str.strip()
    for lab, row in zip(labels, num.itertuples(index=False)):
        vals = [x for x in row if x == x]               # drop NaN
        if vals:
            out.setdefault(lab, []).extend(float(x) for x in vals)
    return out


def _member(v: float, pool: list[float]) -> bool:
    for p in pool:
        if p == v or abs(p - v) <= 1e-12 * max(1.0, abs(v)):
            return True
    return False


def _member_rel(v: float, pool: list[float], rel: float = 1e-9) -> bool:
    """`_member`, but on a RELATIVE tolerance.

    For a transformed value the comparison has to be relative. `_member`'s tolerance is
    `1e-12 * max(1.0, |v|)`, which is absolute for anything small -- so a stored p-value
    of 1e-18 would "match" every other tiny number in the row and the check would pass
    without testing anything. A value reconstructed through `10**x` differs from the
    recomputed one only in the last bits, so 1e-9 relative is loose enough to accept the
    arithmetic and tight enough to reject a wrong cell.
    """
    for p in pool:
        if p == v or abs(p - v) <= rel * max(abs(p), abs(v), 1e-300):
            return True
    return False


def verify_effects(*, declaration: dict, curated: dict, effect: pd.DataFrame,
                   screen_ids: dict[str, str], frames: Optional[mappings.Frames] = None
                   ) -> dict:
    """Check every non-null effect value against its own target's source row(s).

    `screen_ids` maps screen_key -> screen_id. Returns totals and, per readout, how many
    values were checked, matched and mismatched, with examples of mismatches.
    """
    from . import db                                   # late import: db imports this module
    frames = frames or mappings.Frames()
    per: list[dict] = []
    tot_checked = tot_ok = 0
    if effect is None or not len(effect):
        return {"checked": 0, "matched": 0, "mismatched": 0, "readouts": []}
    for spec in declaration.get("screens", []):
        key = spec["screen_key"]
        sid = screen_ids.get(key)
        if sid is None:
            continue
        blocks = (curated.get(key) or {}).get("blocks", {})
        emap = mappings.collect(blocks.get("effect"))
        for r in db.readouts_of(spec):
            rk = r["readout_key"]
            rows = effect[(effect["screen_id"] == sid) & (effect["readout"] == rk)]
            if not len(rows):
                continue
            src = db.source_of(declaration, spec, r)
            try:
                df = frames.get(src["path"], src["sheet"])
            except Exception as exc:                          # noqa: BLE001
                per.append({"screen_key": key, "readout": rk, "error": str(exc)})
                continue
            sel = df[db.mask(df, src["row_filter"], src["target_column"])] if all(
                c in df.columns for c in src["row_filter"]) else df.iloc[0:0]
            pools = _row_values(sel, src["target_column"])
            over = {f: mappings.normalise(c, schema_field=f)
                    for f, c in (src.get("effect_columns") or {}).items()}
            merged = {**emap, **{f: m for f, m in over.items() if m}}
            # foreign tables joined on the label contribute their own row values
            for m in merged.values():
                if m and m.path and m.join:
                    try:
                        fdf = frames.get(m.path, m.sheet)
                    except Exception:                         # noqa: BLE001
                        continue
                    rk_col = m.join.get("right_key")
                    for lab, vals in _row_values(fdf, rk_col).items():
                        pools.setdefault(lab, []).extend(vals)
            checked = ok = 0
            bad: list[dict] = []
            labels = rows.get("_source_target_label",
                              pd.Series("", index=rows.index)).astype(str).str.strip()
            for lab, (_, row) in zip(labels, rows.iterrows()):
                pool = pools.get(lab, [])
                for fld in VALUE_FIELDS:
                    if fld not in rows.columns:
                        continue
                    v = _num(row[fld])
                    if v is None:
                        continue
                    checked += 1
                    # A mapping may declare an arithmetic transform, in which case the
                    # stored value is NOT a copy of any source cell and this check has to
                    # compare against the transformed row instead. Without this the
                    # provenance rate for a transformed field would read 0% -- which is
                    # the opposite of the truth, and would look exactly like the silent
                    # corruption this check exists to catch.
                    tname = getattr(merged.get(fld), "transform", "") or ""
                    fn = mappings.TRANSFORMS.get(tname)
                    if fn is None:
                        hit = _member(v, pool)
                    else:
                        try:
                            hit = _member_rel(v, [float(fn(p)) for p in pool])
                        except (TypeError, ValueError, OverflowError):
                            hit = _member(v, pool)
                    if hit:
                        ok += 1
                    elif len(bad) < 5:
                        bad.append({"label": lab, "field": fld, "value": v})
            tot_checked += checked
            tot_ok += ok
            per.append({"screen_key": key, "readout": rk, "checked": checked,
                        "matched": ok, "mismatched": checked - ok,
                        "examples": bad or None,
                        "source": f"{Path(src['path']).name}"
                                  f"{'/' + src['sheet'] if src['sheet'] else ''}"})
    return {"checked": tot_checked, "matched": tot_ok,
            "mismatched": tot_checked - tot_ok,
            "match_rate": round(tot_ok / tot_checked, 6) if tot_checked else None,
            "readouts": per}
