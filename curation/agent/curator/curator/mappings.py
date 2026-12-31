"""Normalisation layer: a declared mapping -> one validated column of values.

`db.py` writes rows. This module decides what a row's value *is*, and it is the only
place that reads a declaration and touches a source frame on that declaration's behalf.

The split exists because the two jobs fail differently. Writing rows fails loudly — a
bad frame raises. Interpreting a declaration fails *quietly*: a column name that does not
exist produces a column of nulls that looks exactly like a study which did not report the
statistic. Two runs shipped 166,432 effect rows with no p-value that way, and both
reported success. So every mapping is validated against the actual frames BEFORE any row
is generated, and a mapping that cannot be executed is an error with a row count attached,
never a null.

Three things are deliberately absent, because each one is a guess wearing a fix's
clothing: no fuzzy matching of near-miss column names, no parsing of transformation rules
out of `note`, and no parsing of structure out of a column string. `"neg|p-value /
pos|p-value"` is a column name that does not exist, and `"out_screen_pval.csv:il4"` is a
column name that does not exist. Both are reported as such. The model that wrote them was
describing a rule it had no field for; the answer is to give it the field, which is what
the structured form below does — not to teach this module to read prose.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from . import sources

#: Operations a `value` block may name. Anything else is rejected by name rather than
#: silently ignored — an unsupported operation is a declaration the curator meant, and
#: dropping it would lose the field without saying so.
OPERATIONS = ("column", "choose_by_sign")

#: Arithmetic conversions a mapping may apply after reading its column(s).
#:
#: Papers very often publish a significance on a log scale, and until this existed the
#: curator could see such a column, name it correctly, and still not use it: the whole
#: mapping vocabulary was `column` and `choose_by_sign`, neither of which takes a
#: transform, so the field came out empty and the screen was then withheld for a
#: mandatory field its source had actually published. Molony 2022 is the case that forced
#: it -- 174,123 rows whose FDR is deposited as `logFDR.Activator/Sensitizer.CONTRAST`,
#: i.e. log10(FDR), on every row.
#:
#: Only exact inverses of the two log conventions are offered. Anything richer would be a
#: calculator in the declaration, and the point is to READ what the authors published,
#: not to compute something new.
#:
#:   pow10      10**x    for a column stored as log10(p)   -- values <= 0
#:   neg_pow10  10**-x   for a column stored as -log10(p)  -- values >= 0
TRANSFORMS = {
    "pow10": lambda s: 10.0 ** s,
    "neg_pow10": lambda s: 10.0 ** (-s),
}

#: Fields whose value is a probability, so a transform's output must land in [0, 1].
#: This is the check that makes the transform safe to offer: picking the wrong one of the
#: two inverses is the obvious failure, and it is caught immediately because 10**x on a
#: `-log10(p)` column returns 10**17 rather than 10**-17.
_PROBABILITY_FIELDS = ("effect_pvalue", "effect_fdr")


#: `choose_by_sign` policies for a direction that is exactly zero. Only `null` is
#: implemented; the others are named here so the error can say what IS supported.
ZERO_POLICIES = ("null", "positive", "negative")

#: Join cardinalities. Both require the right key to be unique — a non-unique right key
#: multiplies rows, which would put two effect values on one (screen, target, readout).
CARDINALITIES = ("one_to_one", "many_to_one")


@dataclass
class Mapping:
    """One schema field, and exactly where its value comes from."""
    schema_field: str
    operation: str = "column"
    column: str = ""
    direction_column: str = ""
    negative_column: str = ""
    positive_column: str = ""
    zero_policy: str = "null"
    #: empty `file` means the readout's own frame
    file: str = ""
    path: str = ""
    sheet: Optional[str] = None
    join: Optional[dict] = None
    note: str = ""
    #: an arithmetic conversion applied AFTER the column(s) are read. See `TRANSFORMS`.
    transform: str = ""
    #: set by `normalise` when the declaration used a form that predates the structured one
    legacy_form: str = ""

    def columns_used(self) -> list[str]:
        if self.operation == "choose_by_sign":
            return [c for c in (self.direction_column, self.negative_column,
                                self.positive_column) if c]
        return [self.column] if self.column else []

    def describe_source(self) -> str:
        if not self.file:
            return "(the readout's own sheet)"
        return f"{self.file}{'/' + self.sheet if self.sheet else ''}"


def _s(d: dict, *keys: str) -> str:
    for k in keys:
        v = d.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def normalise(raw: Any, schema_field: str = "") -> Optional[Mapping]:
    """Accept every declaration form and return one shape, or None if it says nothing.

    Three forms are understood, and the two older ones are kept working because runs
    already on disk use them:

    * structured (current) — `{"source": {...}, "value": {"operation": ...}, "join": {...}}`
    * direct column — `{"source_column": "p_value"}`
    * the first attempt at a direction pair — `column_when_effect_negative` /
      `column_when_effect_positive`, which named no direction column because it assumed
      `effect_logfc`. That assumption is exactly what the structured form makes explicit,
      so it is translated here and flagged as legacy rather than left to rot.
    """
    if raw is None:
        return None
    if isinstance(raw, str):                       # a bare column name
        return Mapping(schema_field=schema_field, operation="column",
                       column=raw.strip()) if raw.strip() else None
    if not isinstance(raw, dict):
        return None

    fld = _s(raw, "schema_field") or schema_field
    m = Mapping(schema_field=fld, note=_s(raw, "note"))

    src = raw.get("source") or {}
    if isinstance(src, dict):
        m.file = _s(src, "file")
        m.path = _s(src, "path")
        m.sheet = src.get("sheet") if str(src.get("sheet") or "").strip() else None
    # a `file`/`path` at the top level is the pre-structured spelling of the same thing
    m.file = m.file or _s(raw, "file")
    m.path = m.path or _s(raw, "path")
    if m.sheet is None and _s(raw, "sheet"):
        m.sheet = _s(raw, "sheet")

    join = raw.get("join")
    if isinstance(join, dict) and (_s(join, "left_key") or _s(join, "right_key")):
        m.join = {"left_key": _s(join, "left_key"),
                  "right_key": _s(join, "right_key"),
                  "cardinality": _s(join, "cardinality") or "one_to_one"}

    val = raw.get("value")
    if isinstance(val, dict) and _s(val, "operation"):
        m.operation = _s(val, "operation")
        m.column = _s(val, "column")
        m.direction_column = _s(val, "direction_column")
        m.negative_column = _s(val, "negative_column")
        m.positive_column = _s(val, "positive_column")
        m.zero_policy = _s(val, "zero_policy") or "null"
        m.transform = _s(val, "transform")
        return m

    neg = _s(raw, "column_when_effect_negative")
    pos = _s(raw, "column_when_effect_positive")
    if neg and pos:
        m.operation = "choose_by_sign"
        m.negative_column, m.positive_column = neg, pos
        m.direction_column = _s(raw, "direction_column")
        m.zero_policy = _s(raw, "zero_policy") or "null"
        m.transform = _s(raw, "transform")
        m.legacy_form = "column_when_effect_negative/positive"
        return m

    one = _s(raw, "source_column", "column")
    if one:
        m.operation = "column"
        m.column = one
        if not raw.get("value"):
            m.legacy_form = m.legacy_form or "source_column"
        return m
    return None


def collect(block: Optional[dict]) -> dict[str, Mapping]:
    """schema_field -> Mapping, from a curated block's `column_mapping`."""
    out: dict[str, Mapping] = {}
    for raw in (block or {}).get("column_mapping", []):
        m = normalise(raw)
        if m and m.schema_field:
            out[m.schema_field] = m
    return out


class Frames:
    """Reads each (path, sheet) once.

    Screens routinely share a sheet and a wide table can carry five readouts of it;
    re-reading a 130k-row sheet per readout is the sort of cost that shows up as minutes.
    Locked because target resolution walks the screens in parallel.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple, pd.DataFrame] = {}
        self._sheets: dict[str, list[str]] = {}
        self._lock = threading.Lock()

    def get(self, path: str, sheet: Optional[str]) -> pd.DataFrame:
        # The declared header offset is part of the key. Without it, a sheet read during
        # exploration and then given an offset would be served from this cache at its old
        # shape, so the build would map columns the model never saw.
        key = (sources._key(path, sheet), sources.header_of(path, sheet))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = sources._read(path, sheet)
            return self._cache[key]

    def sheet_names(self, path: str) -> list[str]:
        with self._lock:
            if path not in self._sheets:
                try:
                    # `sheet_index` returns a list of per-sheet records. Only a workbook
                    # has named sheets to check a declaration against; a delimited file
                    # is one unnamed table whatever the declaration calls it.
                    idx = (sources.sheet_index(path)
                           if str(path).lower().endswith((".xlsx", ".xlsm", ".xls")) else [])
                    self._sheets[path] = [s["sheet"] for s in idx
                                          if s.get("sheet") and not s.get("unreadable")]
                except Exception:                                  # noqa: BLE001
                    self._sheets[path] = []
            return self._sheets[path]


# ---------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------
@dataclass
class Report:
    """What one mapping did, or why it could not run.

    Carries the row counts on purpose. "column does not exist" is a different fact from
    "column does not exist, and 57,029 output rows depend on it"; only the second one
    tells a curator whether to stop.
    """
    screen_key: str
    readout_key: str
    schema_field: str
    file: str
    sheet: Optional[str]
    operation: str
    transform: str = ""
    columns: list[str] = dc_field(default_factory=list)
    expected_source_rows: int = 0
    affected_rows: int = 0
    populated_rows: int = 0
    null_source_values: int = 0
    null_direction_rows: int = 0
    zero_direction_rows: int = 0
    unmatched_join_rows: int = 0
    resolved: bool = True
    reason: str = ""

    def to_dict(self) -> dict:
        d = {"screen_key": self.screen_key, "readout_key": self.readout_key,
             "schema_field": self.schema_field, "file": self.file or "(own sheet)",
             "sheet": self.sheet, "operation": self.operation,
             "columns": self.columns,
             "expected_source_rows": self.expected_source_rows,
             "affected_rows": self.affected_rows,
             "populated_rows": self.populated_rows,
             "null_source_values": self.null_source_values,
             "resolved": self.resolved}
        for k in ("null_direction_rows", "zero_direction_rows", "unmatched_join_rows"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        if self.reason:
            d["reason"] = self.reason
        return d

    def render(self) -> str:
        head = "ERROR: Unresolved mapping" if not self.resolved else "Mapping"
        where = self.file or "(the readout's own sheet)"
        lines = [head,
                 f"Screen: {self.screen_key}   Readout: {self.readout_key}",
                 f"Field: {self.schema_field}",
                 f"File: {where}"
                 + (f"   Sheet: {self.sheet}" if self.sheet else ""),
                 f"Operation: {self.operation}",
                 f"Column(s): {', '.join(self.columns) or '(none declared)'}"]
        if self.reason:
            lines.append(f"Reason: {self.reason}")
        lines.append(f"Affected rows: {self.affected_rows}")
        return "\n".join(lines)


def _fail(rep: Report, reason: str) -> Report:
    rep.resolved = False
    rep.reason = reason
    rep.populated_rows = 0
    return rep


def _frame_for(m: Mapping, *, sel: pd.DataFrame, frames: Frames,
               rep: Report) -> tuple[Optional[pd.DataFrame], Optional[Report]]:
    """The frame this mapping reads, or a failure report."""
    if not m.file and not m.path:
        return sel, None
    if not m.path:
        return None, _fail(rep, f"source file {m.file!r} was not found among the "
                                f"study's files")
    if not Path(m.path).exists():
        return None, _fail(rep, f"source file {m.file!r} does not exist at {m.path}")
    if m.sheet:
        names = frames.sheet_names(m.path)
        if names and m.sheet not in names:
            return None, _fail(rep, f"sheet {m.sheet!r} is not in {m.file} "
                                    f"(sheets: {names})")
    try:
        return frames.get(m.path, m.sheet), None
    except Exception as exc:                                       # noqa: BLE001
        return None, _fail(rep, f"{m.file} could not be read: {type(exc).__name__}: {exc}")


#: Significance fields whose value is only meaningful for one direction of effect. A
#: MAGeCK `gene_summary` reports depletion and enrichment separately -- `neg|p-value`
#: alongside `pos|p-value` -- and takes no position on which applies to a given gene.
_DIRECTIONAL_FIELDS = ("effect_pvalue", "effect_fdr")
_ONE_TAIL = re.compile(r"^\s*(neg|pos)\s*\|\s*(.+?)\s*$", re.I)


#: How much of a numeric column may fail to parse before the mapping is refused. A real
#: statistics column has occasional blanks and `NA`s; it does not have a majority of
#: values pandas cannot read as numbers.
_UNPARSED_LIMIT = 0.5


def _unparsed_numeric_refusal(column_name: str, raw: pd.Series,
                              parsed: pd.Series) -> str:
    """A refusal when a column mapped to a numeric field does not parse as numbers.

    `column()` reads every effect field with `pd.to_numeric(..., errors="coerce")`, so a
    column the model has correctly identified but pandas cannot parse does not fail -- it
    arrives as a column of NaN. The provenance check cannot catch it either: there is no
    wrong value to find, only an absent one.

    Pretto 2025 is the case in hand. Its per-organ screen sheets report the STARS
    statistic with a decimal comma (`12,17939` for 12.17939), which `to_numeric` coerces
    to NaN for every row. The same shape catches the other common spellings a published
    table uses for a number: a thousands separator (`1,234`), a censored p-value
    (`<0.001`), a significance word (`n.s.`), or a unicode minus.

    The message has to say what to do about it, because no mapping operation can express
    a numeric transform -- `OPERATIONS` is (`column`, `choose_by_sign`) and neither takes
    one. The only remedy is a repaired source, so that is what it asks for. Warning about
    something no available tool can act on is the mistake the header-offset warning made
    four times before `set_table_header` existed.
    """
    kept = raw.notna() & ~raw.astype(str).str.strip().str.lower().isin(
        ["", "nan", "none", "null", "na", "n/a", "#n/a", "<na>", "-"])
    n = int(kept.sum())
    if n < 20:
        return ""
    bad = kept & parsed.isna()
    frac = int(bad.sum()) / n
    if frac <= _UNPARSED_LIMIT:
        return ""

    texts = raw[bad].astype(str).str.strip()
    examples = texts.head(4).tolist()
    swapped = pd.to_numeric(texts.str.replace(",", ".", regex=False), errors="coerce")
    diagnosis = ""
    if len(swapped) and float(swapped.notna().mean()) > 0.9:
        # A comma that parses as a decimal point could still be a thousands separator,
        # and the two readings differ by 1000x. A thousands separator always leaves
        # groups of exactly three digits; a decimal comma usually does not. Only the
        # unambiguous case gets a confident diagnosis -- `1,234` keeps both readings,
        # because asserting the wrong one here is worse than saying it is unclear.
        groups = texts.str.extract(r",(\d+)", expand=False).dropna().str.len()
        three = float((groups == 3).mean()) if len(groups) else 0.0
        if three < 0.2:
            diagnosis = (" Every failing value parses once a comma is read as the "
                         "decimal point, and the digit groups after the comma are not "
                         "all of length 3, so this column uses a DECIMAL COMMA "
                         f"(European formatting): {examples[0]!r} means "
                         f"{str(examples[0]).replace(',', '.')}.")
        else:
            diagnosis = (" The failing values are numbers containing a comma, in groups "
                         "of three digits, so the comma is either a thousands separator "
                         f"({examples[0]!r} = {str(examples[0]).replace(',', '')}) or a "
                         f"decimal comma ({str(examples[0]).replace(',', '.')}). These "
                         "differ by a factor of 1000 and the table itself does not say "
                         "which it is; do not guess.")
    return (f"column {column_name!r} is mapped to a numeric field but {frac:.0%} of its "
            f"{n:,} non-blank values cannot be read as numbers, e.g. {examples}. Mapping "
            f"it would store an empty column, and nothing downstream would report that: "
            f"the provenance check looks for wrong values, not absent ones.{diagnosis} No "
            f"mapping operation can convert this, so the source sheet has to be repaired "
            f"before it can be curated. Report this column and the file it is in as an "
            f"unresolvable mapping and carry on with the rest of the study.")


def _one_tail_refusal(m: Mapping, frame: pd.DataFrame) -> str:
    """A refusal message when a single column is mapped to a significance field but the
    source reports both tails, or "" when the mapping is fine.

    Battistello 2023 is why this exists. `effect_pvalue` and `effect_fdr` were each
    mapped to one `neg|` column, so every gene received the depletion statistic --
    including the 51.8% of rows whose own log-fold-change is positive. Nothing failed:
    the build reported 100% provenance match, because each stored value really was
    a faithful copy of the cell it named. The paper states its own hit counts, and the
    stored rule reproduces its 27 depleted hits while finding 0 of its enriched ones;
    on the confirmatory readout it loses 23 of 38 significant genes, among them the two
    strongest (`Kat7` +3.60 and `Dot1l` +2.80, stored as p = 1.0).

    A one-tailed statistic copied across both directions is not a smaller version of the
    right answer, so this refuses rather than warns. `choose_by_sign` with the shared
    `lfc` column as `direction_column` is the schema-sanctioned form.
    """
    if m.schema_field not in _DIRECTIONAL_FIELDS:
        return ""
    hit = _ONE_TAIL.match(str(m.column or ""))
    if not hit:
        return ""
    side, stat = hit.group(1).lower(), hit.group(2)
    other = {"neg": "pos", "pos": "neg"}[side]
    counterpart = next((c for c in frame.columns
                        if (g := _ONE_TAIL.match(str(c)))
                        and g.group(1).lower() == other
                        and g.group(2).strip().lower() == stat.strip().lower()), None)
    if counterpart is None:
        return ""
    lfc = next((str(c) for c in frame.columns
                if (g := _ONE_TAIL.match(str(c)))
                and g.group(2).strip().lower() in ("lfc", "log2fc", "logfc")), "")
    hint = (f"declare operation 'choose_by_sign' with direction_column={lfc!r}, "
            f"column_when_negative={m.column!r}, column_when_positive={counterpart!r}"
            if lfc else
            f"declare operation 'choose_by_sign', selecting {m.column!r} for depleted "
            f"targets and {counterpart!r} for enriched ones")
    return (f"{m.schema_field} was mapped to the single column {m.column!r}, but this "
            f"source reports both directions separately ({m.column!r} and "
            f"{counterpart!r}). One tail copied across every row silently stores a "
            f"wrong-direction significance value for every target that moved the other "
            f"way, and no completeness or provenance check can see it. Instead: {hint}.")


def resolve(m: Mapping, *, sel: pd.DataFrame, label: pd.Series, frames: Frames,
            screen_key: str, readout_key: str,
            default_direction_column: str = "") -> tuple[Optional[pd.Series], Report]:
    """Validate one mapping against the real frames, then execute it.

    Validation and execution are one function on purpose: every check below needs the
    frame in hand, and splitting them would mean reading each frame twice and keeping
    two lists of column names in step.

    Returns `(values, report)`. `values` is None exactly when the report says
    unresolved — a resolved mapping always returns a column, even if every cell in it
    is null, because a null the source really contains is a fact and an unresolved
    mapping is a defect.
    """
    rep = Report(screen_key=screen_key, readout_key=readout_key,
                 schema_field=m.schema_field, file=m.file, sheet=m.sheet,
                 operation=m.operation, columns=m.columns_used(),
                 expected_source_rows=int(len(sel)), affected_rows=int(len(sel)))

    if m.operation not in OPERATIONS:
        return None, _fail(rep, f"operation {m.operation!r} is not supported "
                                f"(supported: {', '.join(OPERATIONS)})")

    frame, failure = _frame_for(m, sel=sel, frames=frames, rep=rep)
    if failure is not None:
        return None, failure

    missing = [c for c in m.columns_used() if c not in frame.columns]
    if missing:
        which = "column does not exist" if len(missing) == 1 else "columns do not exist"
        return None, _fail(rep, f"{which}: {missing}")
    if not m.columns_used():
        return None, _fail(rep, "the mapping names no column")

    # ---- align the other frame to these rows, by the DECLARED keys only -----------
    if frame is not sel:
        if not m.join or not m.join.get("left_key") or not m.join.get("right_key"):
            return None, _fail(rep, f"reads {m.file} but declares no join; a join with "
                                    f"left_key and right_key is required to align "
                                    f"another table's rows to these")
        card = m.join.get("cardinality") or "one_to_one"
        if card not in CARDINALITIES:
            return None, _fail(rep, f"join cardinality {card!r} is not supported "
                                    f"(supported: {', '.join(CARDINALITIES)})")
        lk, rk = m.join["left_key"], m.join["right_key"]
        if lk not in sel.columns:
            return None, _fail(rep, f"join left_key {lk!r} is not a column of this "
                                    f"readout's sheet")
        if rk not in frame.columns:
            return None, _fail(rep, f"join right_key {rk!r} is not a column of {m.file}")

        left = sel[lk].astype(str).str.strip()
        # Blank keys are padding, not targets: excluded before the uniqueness check, so a
        # sheet padded with empty rows does not read as "57k duplicate keys".
        rmask = frame[rk].notna() & ~frame[rk].astype(str).str.strip().isin(["", "nan"])
        frame = frame[rmask]
        right = frame[rk].astype(str).str.strip()
        dup_right = int(right.duplicated().sum())
        if dup_right:
            examples = sorted(right[right.duplicated()].unique())[:5]
            return None, _fail(rep, f"join right_key {rk!r} is not unique in {m.file}: "
                                    f"{dup_right} duplicate key(s), e.g. {examples}. A "
                                    f"non-unique right key would multiply effect rows")
        if card == "one_to_one":
            dup_left = int(left.duplicated().sum())
            if dup_left:
                examples = sorted(left[left.duplicated()].unique())[:5]
                return None, _fail(rep, f"join declared one_to_one but left_key {lk!r} "
                                        f"has {dup_left} duplicate(s), e.g. {examples}")
        aligned = frame.set_index(right.values)
        rep.unmatched_join_rows = int((~left.isin(set(right))).sum())
        if card == "one_to_one" and rep.unmatched_join_rows:
            return None, _fail(rep, f"join declared one_to_one but {rep.unmatched_join_rows}"
                                    f" of {len(left)} left keys have no match in {m.file}")

        def raw_column(name: str) -> pd.Series:
            return pd.Series(left.map(aligned[name]).values, index=sel.index)
    else:
        def raw_column(name: str) -> pd.Series:
            return pd.Series(frame[name].values, index=sel.index)

    # Every numeric read passes through here, so checking the parse here covers both
    # operations and every column either of them touches.
    unparsed: list[str] = []

    def column(name: str) -> pd.Series:
        raw = raw_column(name)
        parsed = pd.to_numeric(raw, errors="coerce")
        bad = _unparsed_numeric_refusal(name, raw, parsed)
        if bad and bad not in unparsed:
            unparsed.append(bad)
        return parsed

    # ---- execute -----------------------------------------------------------------
    if m.operation == "column":
        tail = _one_tail_refusal(m, frame)
        if tail:
            return None, _fail(rep, tail)
        values = column(m.column)
    else:
        if m.zero_policy not in ZERO_POLICIES:
            return None, _fail(rep, f"zero_policy {m.zero_policy!r} is not supported "
                                    f"(supported: {', '.join(ZERO_POLICIES)})")
        # The legacy `column_when_effect_negative/positive` keys named no direction
        # column because "when_effect_negative" meant the effect value itself. Honouring
        # that is executing the declaration as written, not inferring one; the structured
        # form makes it explicit and is what new declarations use.
        direction_column = m.direction_column or default_direction_column
        if not direction_column:
            return None, _fail(rep, "choose_by_sign requires a direction_column naming "
                                    "the column whose sign selects the side")
        if direction_column not in frame.columns:
            return None, _fail(rep, f"direction_column {direction_column!r} is not a "
                                    f"column of {m.describe_source()}")
        rep.columns = sorted(set(rep.columns) | {direction_column})
        direction = column(direction_column)
        # "Direction values are numeric or null." A cell holding something else cannot
        # select a side, and silently treating it as null would hide a column that is
        # not what the declaration thinks it is.
        raw = raw_column(direction_column)
        bad = int((direction.isna() & raw.notna()
                   & (raw.astype(str).str.strip() != "")).sum())
        if bad:
            examples = sorted(set(raw[direction.isna() & raw.notna()].astype(str)))[:5]
            return None, _fail(rep, f"direction_column {direction_column!r} holds "
                                    f"{bad} non-numeric value(s), e.g. {examples}; a "
                                    f"direction must be numeric or null")
        neg, pos = column(m.negative_column), column(m.positive_column)
        rep.null_direction_rows = int(direction.isna().sum())
        rep.zero_direction_rows = int((direction == 0).sum())
        # zero_policy: a direction of exactly zero picks no side ("null"), or the side
        # the declaration names ("positive" / "negative").
        values = pd.Series(pd.NA, index=sel.index, dtype="object")
        values = values.where(~(direction < 0), neg)
        values = values.where(~(direction > 0), pos)
        if m.zero_policy == "positive":
            values = values.where(~(direction == 0), pos)
        elif m.zero_policy == "negative":
            values = values.where(~(direction == 0), neg)
        values = pd.to_numeric(values, errors="coerce")

    if unparsed:
        return None, _fail(rep, " ".join(unparsed))

    # ---- the declared transform, applied once, to whatever the operation produced ----
    # Deliberately here and nowhere else: `column` and `choose_by_sign` both finish at
    # this point, so one site covers both and a transform cannot be applied twice or
    # skipped on one path. `choose_by_sign` ∘ `pow10` is the shape Molony needs -- pick
    # the tail by the sign of the log fold change, then undo the log10.
    if m.transform:
        rep.transform = m.transform
        if m.transform not in TRANSFORMS:
            return None, _fail(rep, f"transform {m.transform!r} is not supported "
                                    f"(supported: {', '.join(sorted(TRANSFORMS))})")
        before = pd.to_numeric(values, errors="coerce")
        values = pd.to_numeric(TRANSFORMS[m.transform](before), errors="coerce")
        # A transform that turns a populated column into an empty one is a bug, not a
        # measurement: say so rather than reporting the field as simply unpopulated.
        lost = int((before.notna() & values.isna()).sum())
        if lost:
            return None, _fail(rep, f"transform {m.transform!r} produced a non-finite "
                                    f"result on {lost:,} of {int(before.notna().sum()):,} "
                                    f"value(s); the column is not on the scale the "
                                    f"transform assumes")
        if m.schema_field in _PROBABILITY_FIELDS and values.notna().any():
            lo, hi = float(values.min()), float(values.max())
            if lo < 0 or hi > 1.0000001:
                return None, _fail(
                    rep, f"transform {m.transform!r} on {m.schema_field} yields values "
                         f"outside [0, 1] (observed [{lo:.4g}, {hi:.4g}]). A probability "
                         f"cannot lie there, so the column is on the other log "
                         f"convention: use "
                         f"{'neg_pow10' if m.transform == 'pow10' else 'pow10'} instead.")

    values.index = sel.index
    rep.populated_rows = int(values.notna().sum())
    rep.null_source_values = int(len(values) - rep.populated_rows)
    return values, rep


def render_unresolved(reports: list[Report]) -> str:
    """The unresolved mappings, as the run's most prominent output."""
    bad = [r for r in reports if not r.resolved]
    if not bad:
        return ""
    return "\n\n".join(r.render() for r in bad)
