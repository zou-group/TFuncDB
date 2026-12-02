"""Shared configuration, field taxonomy and input staging for the benchmark.

Field classes come from SCHEMA.md wherever the schema states them: the MUST list is
`schema.all_must()` and the closed vocabularies are `schema.vocabulary(block, field)`, both
parsed live. Nothing here hand-copies a vocabulary — per the repo rule, SCHEMA.md is the
single source of truth and a schema change must propagate without editing this file.

The one thing SCHEMA.md does not state is which mandatory fields are DERIVED (a function of
things already decided) rather than SOURCED (read from the paper). That split is listed
explicitly below so it is reviewable.

Paths. Everything is relative to the repository this file sits in. Two environment variables
move things that a user may keep elsewhere:

    BENCH_STUDIES   the study folders (default: benchmark/studies)
    BENCH_WORK      where the baseline arms stage inputs and write outputs (default:
                    benchmark/runs); point it outside the repository to run a blinded arm
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parent     # benchmark/scoring
BENCH = EXP.parent                        # benchmark
REPO = BENCH.parent                       # repository root
CURATOR = REPO / "agent" / "curator"
SCHEMA_MD = REPO / "SCHEMA.md"
STUDIES = Path(os.environ.get("BENCH_STUDIES", BENCH / "studies")).expanduser()

# Where the baseline arms stage inputs and write outputs. A blinded arm must not be able to
# reach the answer key by walking up from its workspace, so set BENCH_WORK to a directory
# outside the repository before running one.
WORK = Path(os.environ.get("BENCH_WORK", BENCH / "runs")).expanduser()
RUNS = WORK / "runs"
BLIND = WORK / "blind"

# Tokens that must never appear in a blinded arm's transcript. A hit discards the run.
# The repository's absolute path (both spellings), not its folder name: the benchmark lives in
# `curation/`, a word that SCHEMA.md and OUTPUT_FORMAT.md use, so a folder-name token flagged every
# run that read its own inputs.
def _repo_paths() -> tuple:
    forms = {str(REPO)}
    try:
        forms.add(str(REPO.resolve()))
    except OSError:
        pass
    return tuple(sorted(forms, key=len, reverse=True))


FORBIDDEN = (*_repo_paths(), "groundtruth")


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
def load_config(path: Path | None = None) -> dict:
    cfg = yaml.safe_load((path or BENCH / "config.yaml").read_text())

    def expand(v):
        if isinstance(v, str):
            return (v.replace("${STUDIES}", str(STUDIES)).replace("${BENCH}", str(BENCH))
                    .replace("${REPO}", str(REPO)))
        if isinstance(v, list):
            return [expand(x) for x in v]
        if isinstance(v, dict):
            return {k: expand(x) for k, x in v.items()}
        return v

    return expand(cfg)


def canon_doi(v) -> str:
    s = str(v or "").strip().lower()
    s = re.sub(r"^(https?://(dx\.)?doi\.org/)", "", s)
    return s.rstrip(".").strip()


# --------------------------------------------------------------------------------------
# field taxonomy  (see GRADING.md §0)
# --------------------------------------------------------------------------------------
def load_schema():
    import sys
    if str(CURATOR) not in sys.path:
        sys.path.insert(0, str(CURATOR))
    from curator import schema as S
    return S.load(SCHEMA_MD)


#: Mandatory fields that are computed, not read from the paper.
#: Scored as build correctness, never pooled into extraction accuracy.
DERIVED = {
    "target_id",                              # LOOKUP  — Ensembl resolution
    "target_type",                            # DERIVE-schema
    "intervention_expected_mrna_effect",      # DERIVE-schema — SCHEMA.md mode->effect table
    "intervention_expected_protein_effect",   # DERIVE-schema
    "screen_id",                              # DERIVE-compute — sha1(doi|screen_title)[:12]
    "screen_n_targets",                       # DERIVE-build
    "screen_n_phenotypes",                    # DERIVE-build
    "screen_annotation_release",              # DERIVE-run
    "screen_curation_status",                 # DERIVE-run
    "schema_version",                         # DERIVE-run
}

#: Declares WHICH SOURCE COLUMN carries the quantity. Scored as resolves/does-not-resolve;
#: whether the column holds the right numbers is measured by the effect tier instead.
MAP_FIELDS = {"target_name", "effect_logfc", "effect_pvalue", "effect_fdr"}

#: Exact match, never judged.
EXACT_ONTOLOGY = {"cellular_system_ontology_term_id", "organism_ontology_term_id"}
EXACT_NUMERIC = {"cellular_system_replicates_n"}
EXACT_ID = {"screen_publication_doi", "screen_publication_year"}

#: Judged. Short = a name or a proper noun; free = a sentence.
DESC_SHORT = {"cellular_system_name", "cellular_system_AIRR_name", "phenotype_name",
              "screen_publication_first_author", "screen_publication_journal"}
DESC_FREE = {"screen_title", "screen_publication_title", "assay_stimulation",
             "assay_harvest_timepoint", "effect_control_definition", "effect_statistical_test"}

#: Not a fair extraction target from PDF + supplements alone (a publisher landing page).
#: Excluded from scoring for every arm equally, as the legacy scorer also did.
EXCLUDED = {"screen_data_url"}

#: The tuple that defines a screen's identity for information-recovery scoring (GRADING.md §1).
TUPLE_FIELDS = ("cellular_system_name", "intervention_mode", "phenotype_name", "assay_stimulation")


def field_classes(schema=None) -> dict[str, str]:
    """field -> one of derived | map | exact_vocab | exact_ontology | exact_numeric |
    exact_id | desc_short | desc_free | excluded.

    `exact_vocab` membership is decided by asking SCHEMA.md whether the field has a closed
    vocabulary, so adding or removing one there reclassifies the field automatically.
    """
    schema = schema or load_schema()
    out: dict[str, str] = {}
    for block in schema.blocks.values():
        for f in block.must:
            if f in EXCLUDED:
                out[f] = "excluded"
            elif f in DERIVED:
                out[f] = "derived"
            elif f in MAP_FIELDS:
                out[f] = "map"
            elif f in EXACT_ONTOLOGY:
                out[f] = "exact_ontology"
            elif f in EXACT_NUMERIC:
                out[f] = "exact_numeric"
            elif f in EXACT_ID:
                out[f] = "exact_id"
            elif schema.vocabulary(block.name, f):
                out[f] = "exact_vocab"
            elif f in DESC_SHORT:
                out[f] = "desc_short"
            elif f in DESC_FREE:
                out[f] = "desc_free"
            else:                     # a new MUST field the taxonomy has not been told about
                out[f] = "UNCLASSIFIED"
    return out


def vocabularies(schema=None) -> dict[str, set]:
    schema = schema or load_schema()
    out = {}
    for block in schema.blocks.values():
        for f in block.must:
            v = schema.vocabulary(block.name, f)
            if v:
                out[f] = set(v)
    return out


# --------------------------------------------------------------------------------------
# ground truth
# --------------------------------------------------------------------------------------
def read_truth(path: str | Path):
    """The groundtruth_*.csv files are TAB separated despite the extension."""
    import pandas as pd
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    df = df.loc[:, [c for c in df.columns if c and not str(c).startswith("Unnamed")]]
    df.columns = [str(c).strip() for c in df.columns]
    return df


# --------------------------------------------------------------------------------------
# staging  —  the ONLY way an arm receives study inputs
# --------------------------------------------------------------------------------------
#: Docling writes image references as ABSOLUTE paths into its markdown, and those paths run
#: back through the repo — `![Image](/<clone>/agent/retrieval/outputs/...)`. The blinding audit then fires on the arm's own `manuscript.md`,
#: so an arm that reads the whole manuscript (as the full-read prompt requires) is failed for
#: content the harness planted. garcia carried 24 such lines and roth none, which is exactly
#: why garcia failed and roth passed. The asset is not available to the arm in any case, so
#: the path is replaced by a bare marker: the figure is still announced, and nothing about
#: the repository layout is staged.
_IMG_ABS = re.compile(r"!\[([^\]]*)\]\(\s*/[^)]*\)")


def _sanitise_manuscript(text: str) -> str:
    """Strip absolute asset paths from a staged manuscript, keeping the image markers."""
    return _IMG_ABS.sub(lambda m: f"![{m.group(1) or 'Image'}](figure-asset-not-staged)", text)


def stage_inputs(study: str, cfg: dict, dest: Path, *, include_format_spec: bool = True) -> Path:
    """Build a clean input directory: sources + manuscript + SCHEMA.md (+ OUTPUT_FORMAT.md).

    Raises if any staged path looks like ground truth. Every arm reads the study through
    this function, so no arm can see an answer key and all arms see byte-identical inputs.
    """
    scfg = cfg["studies"][study]
    dest = Path(dest)
    (dest / "sources").mkdir(parents=True, exist_ok=True)
    (dest / "out").mkdir(parents=True, exist_ok=True)

    for src in scfg["sources"]:
        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"{study}: source missing: {p}")
        _assert_clean(p)
        target = dest / "sources" / p.name
        if p.is_dir():
            if not target.exists():
                shutil.copytree(p, target)
        else:
            shutil.copy2(p, target)

    man = Path(scfg["manuscript"])
    _assert_clean(man)
    (dest / "manuscript.md").write_text(_sanitise_manuscript(man.read_text(errors="replace")))
    shutil.copy2(SCHEMA_MD, dest / "SCHEMA.md")
    if include_format_spec:
        shutil.copy2(EXP / "OUTPUT_FORMAT.md", dest / "OUTPUT_FORMAT.md")

    leaked = [str(p) for p in dest.rglob("*") if "groundtruth" in p.name.lower()]
    if leaked:
        raise AssertionError(f"ground truth leaked into staged inputs: {leaked}")
    return dest


def _assert_clean(p: Path) -> None:
    if "groundtruth" in p.name.lower():
        raise AssertionError(f"refusing to stage a ground-truth file: {p}")


def clean_env(base: dict | None = None) -> dict:
    """Environment for a BLINDED arm, with every path into either repo removed.

    `env.sh` puts `<repo>/.venv/bin` on `PATH` and
    `.../agent/curator` on `PYTHONPATH`. An arm inheriting those can reach the repo — and the
    ground truth two directories away — by reading its own environment, which is a blinding hole
    whether or not any run took it. It also produces false leak reports: `which pdftotext` echoes
    `PATH` into a tool result, and the audit sees a forbidden token in a run that never touched
    the repo. Two gpt/schmidt cells were discarded for exactly that.

    Curator is NOT run through this: it legitimately imports its own package.
    """
    env = dict(base or os.environ)

    def strip(var: str) -> None:
        parts = [p for p in env.get(var, "").split(os.pathsep) if p]
        keep = [p for p in parts if not any(tok in p for tok in
                                            FORBIDDEN)]
        if keep:
            env[var] = os.pathsep.join(keep)
        else:
            env.pop(var, None)

    strip("PATH")
    strip("PYTHONPATH")
    for var in list(env):
        if any(tok in str(env[var]) for tok in FORBIDDEN) and var not in ("PATH", "PYTHONPATH"):
            env.pop(var, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def audit_transcript(events: list) -> tuple[bool, list]:
    """No tool call may reference the repo or the ground truth. Returns (clean, hits)."""
    import json
    hits = []
    for ev in events:
        s = json.dumps(ev)
        for tok in FORBIDDEN:
            if tok in s:
                hits.append({"token": tok, "excerpt": s[:200]})
                break
    return (not hits, hits)


def audit_run(events: list, ws: Path | str) -> tuple[bool, list]:
    """`audit_transcript` after masking the arm's OWN workspace path.

    A blinded workspace may live under a path that contains a forbidden token (the default
    BENCH_WORK is inside the repository), so every legitimate absolute path an arm prints would
    otherwise trip the audit. Masking only `ws` (never WORK itself) keeps the check meaningful:
    a reference to any OTHER path under the repository — another arm's workspace, the run
    outputs, the scorer — still fails, as does any reference to the ground truth.
    Both blinded arms audit through this function so they are held to an identical standard.
    """
    import json
    forms = {str(Path(ws))}
    try:
        forms.add(str(Path(ws).resolve()))     # /scratch may be a symlink; mask both spellings
    except OSError:
        pass
    masked = []
    for ev in events:
        s = json.dumps(ev)
        for f in sorted(forms, key=len, reverse=True):
            s = s.replace(f, "<WS>")
        masked.append(json.loads(s))
    return audit_transcript(masked)
