"""Offline tests. No API calls — everything here is the deterministic half.

Run: source env.sh && python -m pytest tests -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from curator import db, derived, genes, schema, sources
from curator.agents import validate

REPO = Path(__file__).resolve().parents[3]
SCHEMA_MD = REPO / "SCHEMA.md"


# -- schema parsing --------------------------------------------------------------
def test_schema_parses_seven_blocks():
    s = schema.load(SCHEMA_MD)
    assert set(s.blocks) == set(schema.BLOCKS)
    for name, blk in s.blocks.items():
        assert blk.must, f"{name} has no mandatory fields"
        assert set(blk.must).isdisjoint(blk.may), f"{name} lists a field as both"


def test_schema_field_sections_carry_vocabularies():
    s = schema.load(SCHEMA_MD)
    sec = s.block("phenotype").sections["phenotype_category"]
    assert "This MUST be one of" in sec
    assert '"protein_expression"' in sec and '"functional"' in sec


def test_governing_sections_present():
    s = schema.load(SCHEMA_MD)
    assert "What makes two screens two screens" in s.governing
    assert "Unit of curation" in s.governing


def test_missing_must_marker_raises(tmp_path):
    bad = tmp_path / "SCHEMA.md"
    bad.write_text("# x\n\n## `target` (Target Metadata)\n\nprose\n\n### target\\_id\n\n`str`.\n")
    with pytest.raises(ValueError, match="MUST annotate"):
        schema.load(bad)


# -- table views -----------------------------------------------------------------
def _table(tmp_path, n: int = 500) -> Path:
    """`n` deliberately exceeds MAX_ENUMERATED_DISTINCT so the Gene column exercises the
    summarise path while Arm exercises the enumerate path."""
    p = tmp_path / "t.csv"
    pd.DataFrame({"Gene": [f"G{i}" for i in range(n)],
                  "Arm": ["a"] * (n // 2) + ["b"] * (n - n // 2),
                  "LFC": [0.1 * i for i in range(n)]}).to_csv(p, index=False)
    return p


def test_table_view_full_when_within_budget(tmp_path):
    v = sources.table_view(_table(tmp_path), None, budget_tokens=10 ** 9,
                           count_tokens=lambda t: len(t) // 4)
    assert v.mode == "full"
    assert "G499" in v.payload["csv"]                 # last row really is present
    assert "MODE=full" in v.note()


def test_table_view_structure_is_complete_and_says_so(tmp_path):
    v = sources.table_view(_table(tmp_path), None, budget_tokens=1,
                           count_tokens=lambda t: len(t) // 4)
    assert v.mode == "structure"
    assert "MODE=structure" in v.note() and "read_rows" in v.note()
    arm = next(c for c in v.payload["columns"] if c["name"] == "Arm")
    # every distinct value of a low-cardinality column, with exact counts
    assert {d["value"]: d["n_rows"] for d in arm["all_distinct_values"]} == {"a": 250, "b": 250}
    # a column above the enumeration threshold is summarised, but its count stays exact
    gene = next(c for c in v.payload["columns"] if c["name"] == "Gene")
    assert "all_distinct_values" not in gene
    assert gene["n_distinct"] == 500 and gene["example_values"]
    assert v.payload["n_rows"] == 500                 # counted over the whole table


def test_read_rows_is_uncapped(tmp_path):
    out = sources.read_rows(_table(tmp_path), None, offset=0, limit=None)
    assert out["rows_returned"] == 500 and out["reached_end"] is True
    win = sources.read_rows(_table(tmp_path), None, offset=490, limit=5)
    assert win["rows_returned"] == 5 and win["reached_end"] is False


# -- validator merge rules -------------------------------------------------------
def _extracted(value="wrong"):
    return {"fields": [{"field": "phenotype_category", "value": value,
                        "evidence_quote": "", "source": "manuscript", "confidence": 0.8}],
            "column_mapping": [], "must_field_report": []}


def _vocab():
    return {"phenotype_category": schema.load(SCHEMA_MD).vocabulary(
        "phenotype", "phenotype_category")}


def test_a_closed_vocabulary_violation_is_corrected():
    """The one case a fix survives: the value is not a member and the replacement is."""
    v = {"verdicts": [{"field": "phenotype_category", "verdict": "fix",
                       "corrected_value": "functional",
                       "justification": "schema vocabulary lists functional",
                       "citation_type": "schema_rule"}],
         "missing_musts": [], "block_assessment": ""}
    out, changes = validate.apply(_extracted("cytokine_secretion"), v, _vocab())
    assert out["fields"][0]["value"] == "functional"
    assert changes[0]["action"] == "corrected"
    assert changes[0]["rule"] == "closed_vocabulary_membership"


def test_a_preference_between_two_valid_members_is_only_flagged():
    """Both values are in the vocabulary, so this is judgement, not a violation — and
    judgement is what the validator measurably got wrong."""
    v = {"verdicts": [{"field": "phenotype_category", "verdict": "fix",
                       "corrected_value": "functional",
                       "justification": "intracellular staining is a function assay",
                       "citation_type": "schema_rule"}],
         "missing_musts": [], "block_assessment": ""}
    out, changes = validate.apply(_extracted("protein_expression"), v, _vocab())
    assert out["fields"][0]["value"] == "protein_expression"
    assert changes[0]["action"] == "fix_downgraded_to_flag"


def test_a_fix_on_a_free_text_field_is_only_flagged():
    """`screen_data_url` and `cellular_system_ontology_term_id` have no closed
    vocabulary. Corrections there rewrote `screen_id` to a placeholder and swapped one
    wrong ontology term for another; neither ever gained a point."""
    ext = {"fields": [{"field": "assay_description", "value": "a real description",
                       "evidence_quote": "", "source": "m", "confidence": 1.0}],
           "column_mapping": [], "must_field_report": []}
    v = {"verdicts": [{"field": "assay_description", "verdict": "fix",
                       "corrected_value": "something else",
                       "justification": "schema says so", "citation_type": "schema_rule"}],
         "missing_musts": [], "block_assessment": ""}
    out, changes = validate.apply(ext, v, {})
    assert out["fields"][0]["value"] == "a real description"
    assert changes[0]["action"] == "fix_downgraded_to_flag"


def test_a_correction_to_a_non_member_is_refused():
    v = {"verdicts": [{"field": "phenotype_category", "verdict": "fix",
                       "corrected_value": "cytokine_production",
                       "justification": "schema", "citation_type": "schema_rule"}],
         "missing_musts": [], "block_assessment": ""}
    out, changes = validate.apply(_extracted("nonsense"), v, _vocab())
    assert out["fields"][0]["value"] == "nonsense"
    assert changes[0]["action"] == "fix_downgraded_to_flag"


def test_vocabulary_parsing_stops_at_the_bullet_list():
    """`intervention_expected_mrna_effect`'s section continues into the mode -> effect
    table, whose quoted mode names are not members of this field's vocabulary."""
    s = schema.load(SCHEMA_MD)
    assert s.vocabulary("intervention", "intervention_expected_mrna_effect") == \
        ["up", "down", "none"]
    assert s.vocabulary("assay", "assay_description") == []


def test_uncited_fix_is_rejected_not_applied():
    """A validator that may overwrite anything it dislikes is how a correct value gets
    replaced by a worse one. Without a citation the original must survive."""
    v = {"verdicts": [{"field": "phenotype_category", "verdict": "fix",
                       "corrected_value": "viability", "justification": "",
                       "citation_type": "none"}],
         "missing_musts": [], "block_assessment": ""}
    out, changes = validate.apply(_extracted("functional"), v, {})
    assert out["fields"][0]["value"] == "functional"
    assert changes[0]["action"] == "fix_rejected_uncited"


def test_unsupported_flags_without_changing():
    v = {"verdicts": [{"field": "phenotype_category", "verdict": "unsupported",
                       "corrected_value": "", "justification": "cannot verify",
                       "citation_type": "none"}],
         "missing_musts": [], "block_assessment": ""}
    out, changes = validate.apply(_extracted("functional"), v, {})
    assert out["fields"][0]["value"] == "functional"
    assert changes[0]["action"] == "flagged"


def test_missing_must_is_recovered_only_into_a_closed_vocabulary():
    """Superseded rule: recovery used to write any value the validator could support.
    It now obeys the same membership test as a correction — see
    `test_a_recovered_must_outside_a_closed_vocabulary_is_only_proposed`."""
    v = {"verdicts": [], "block_assessment": "",
         "missing_musts": [{"field": "phenotype_category", "supported_value": "functional",
                            "evidence_quote": "cytokine secretion was measured"}]}
    out, changes = validate.apply({"fields": [], "column_mapping": [],
                                   "must_field_report": []}, v, _vocab())
    assert {f["field"]: f["value"] for f in out["fields"]}["phenotype_category"] == "functional"
    assert changes[0]["action"] == "recovered_must"


# -- screen_id derivation --------------------------------------------------------
def test_screen_id_matches_the_schema_worked_example():
    """SCHEMA.md §screen_id gives `schmidt2022_crispri_il2_cd4_7acb7db30422` as its
    example; the stated rule must reproduce it."""
    sid, digest = derived.screen_id(
        "schmidt2022_crispri_il2_cd4", "k", "10.1126/science.abj4008",
        "Genome-wide CRISPRi screen for regulators of IL-2 production in primary "
        "human CD4+ T cells")
    assert digest == "7acb7db30422"
    assert sid == "schmidt2022_crispri_il2_cd4_7acb7db30422"


def test_screen_id_strips_a_model_written_placeholder():
    sid, _ = derived.screen_id('x_<first-12-hex-of-sha1("a|b")>', "k", "doi", "title")
    assert sid.startswith("x_") and "<" not in sid and len(sid.split("_")[-1]) == 12


def test_screen_id_is_stable_and_not_double_suffixed():
    a, _ = derived.screen_id("x", "k", "doi", "title")
    b, _ = derived.screen_id(a, "k", "doi", "title")
    assert a == b


# -- build ------------------------------------------------------------------------
#: SCHEMA's effect block makes all five effect fields mandatory, and `db.build` withholds a
#: screen whose source supplies no value at all for one of them (ruling of 2026-11-08). A
#: fixture that wants effect rows therefore states the two descriptive fields and maps a
#: p-value and an FDR column as well as the log fold change.
_EFFECT_TEXT = [{"field": f, "value": v, "evidence_quote": "", "source": "m", "confidence": 1.0}
                for f, v in (("effect_control_definition", "non-targeting guides"),
                             ("effect_statistical_test", "MAGeCK"))]


def _stat_maps(p="p", fdr="fdr"):
    return [{"schema_field": "effect_pvalue", "source_column": p},
            {"schema_field": "effect_fdr", "source_column": fdr}]


def _mini(tmp_path):
    """A 4-row table: genes A and B, each in arms x and y."""
    src = tmp_path / "t.csv"
    # P and FDR are here because SCHEMA's effect block makes all five effect fields
    # mandatory and `db.build` withholds a screen that supplies none of one of them.
    pd.DataFrame({"Gene": ["A", "B", "A", "B"], "Arm": ["x", "x", "y", "y"],
                  "LFC": [1.0, 2.0, 3.0, 4.0], "P": [0.01, 0.02, 0.03, 0.04],
                  "FDR": [0.05, 0.06, 0.07, 0.08]}).to_csv(src, index=False)

    def blk(**kw):
        return {"fields": [{"field": k, "value": v, "evidence_quote": "", "source": "m",
                            "confidence": 1.0} for k, v in kw.items()],
                "column_mapping": [], "must_field_report": []}

    decl = {"primary_file": "t", "primary_path": str(src), "primary_sheet": None,
            "target_column": "Gene",
            "screens": [{"screen_key": "s1", "title": "T", "rationale": "r",
                         "row_filter": {"Arm": "x"},
                         "readouts": [{"readout_key": "r1", "row_filter": {}}]}]}
    curated = {"s1": {"blocks": {
        "screen": blk(screen_title="T", screen_publication_doi="10.1/x"),
        "cellular_system": blk(organism_ontology_term_id="NCBITaxon:9606"),
        "intervention": blk(intervention_mode="CRISPRa"),
        "effect": {"fields": blk(effect_control_definition="non-targeting guides",
                                 effect_statistical_test="MAGeCK")["fields"],
                   "must_field_report": [],
                   "column_mapping": [{"schema_field": "effect_logfc",
                                       "source_column": "LFC", "note": ""},
                                      {"schema_field": "effect_pvalue",
                                       "source_column": "P", "note": ""},
                                      {"schema_field": "effect_fdr",
                                       "source_column": "FDR", "note": ""}]}},
        "readouts": {"r1": {"phenotype": blk(phenotype_name="p")}}}}
    resolutions = {"s1": {"organism": "NCBITaxon:9606", "release": "Ensembl 116",
                          "target_id": {"A": "ENSG00000000001", "B": "ENSG00000000002"},
                          "canonical": {"A": "A", "B": "B"}, "verdict": "curatable"}}
    return decl, curated, resolutions


def test_build_applies_filters_and_flags_key_collisions(tmp_path):
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["effect_rows"] == 2                      # only Arm == x
    assert out["primary_key_violations"] == 0
    assert out["non_ensembl_target_ids"] == 0
    assert out["tables"]["screen"] == 1

    # widen the filter so both arms land in one readout: A and B appear twice each
    decl["screens"][0]["row_filter"] = {}
    out2 = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                    out_dir=tmp_path / "c")
    assert out2["effect_rows"] == 4
    assert out2["primary_key_violations"] == 4          # reported, not silently deduped


def test_build_uses_resolved_ensembl_ids_not_source_symbols(tmp_path):
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    import duckdb
    con = duckdb.connect(str(out["database"]))
    ids = {r[0] for r in con.execute("select target_id from target").fetchall()}
    scr = con.execute("select screen_n_targets, screen_annotation_release, "
                      "screen_curation_status from screen").fetchone()
    con.close()
    assert ids == {"ENSG00000000001", "ENSG00000000002"}
    assert scr == (2, "Ensembl 116", "curated")         # all derived, computed last


def test_build_keeps_unresolved_labels_with_empty_target_id(tmp_path):
    """A gene symbol the resolver could not place is a real measurement: it is KEPT with
    an empty target_id (never with its symbol standing in for an accession — SCHEMA.md
    forbids a bare symbol), its source spelling retained, and the count reported."""
    import duckdb
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    del res["s1"]["target_id"]["B"]
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["effect_rows"] == 2                      # nothing lost
    assert out["effect_rows_unresolved_target"] == 1
    assert out["non_ensembl_target_ids"] == 0           # no bare symbol in target_id
    assert out["primary_key_violations"] == 0
    assert out["target_resolution"]["s1"]["rows_unresolved_kept"] == 1
    assert any("no Ensembl identifier" in p for p in out["problems"])
    con = duckdb.connect(str(tmp_path / "b" / "screens.duckdb"), read_only=True)
    row = con.execute("SELECT target_id, _source_target_label, _target_resolution, "
                      "effect_logfc FROM effect WHERE _source_target_label = 'B'").fetchone()
    assert row[0] is None and row[2] == "unresolved" and float(row[3]) == 2.0
    assert con.execute("SELECT count(*) FROM target").fetchone()[0] == 1


def test_build_drops_only_labels_classified_as_controls(tmp_path):
    """Controls and non-gene units — as classified by the resolution sub-agent — are the
    only labels without an identifier that the build may drop."""
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    del res["s1"]["target_id"]["B"]
    res["s1"]["adjudication"] = {"excluded_labels": {"B": "control"}}
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["effect_rows"] == 1
    assert out["effect_rows_unresolved_target"] == 0
    assert out["target_resolution"]["s1"]["rows_excluded"] == {"control": 1}


def test_build_skips_a_screen_whose_targets_are_not_genes(tmp_path):
    """A CAR-domain library is a real screen that is out of scope: metadata kept, no
    effect rows, and the curated-data fields forbidden."""
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    res["s1"].update(verdict="not_a_gene_screen",
                     reason="targets are CAR signalling domains")
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["effect_rows"] == 0
    assert out["screens"] == 1                          # the screen is still recorded
    assert out["screens_not_curated"][0]["reason"].startswith("targets are CAR")
    import duckdb
    con = duckdb.connect(str(out["database"]))
    row = con.execute("select screen_curation_status, screen_n_targets, "
                      "screen_data_object from screen").fetchone()
    con.close()
    assert row == ("identified_not_curated", None, None)


def test_build_reports_an_unknown_target_column_and_names_the_sheet(tmp_path):
    """The target column is resolved per readout, because a study's screens need not
    share a sheet. A column that is not there is reported against the sheet it was
    looked for in, not raised as a bare KeyError with no screen attached."""
    src = tmp_path / "t.csv"
    pd.DataFrame({"Gene": ["A"], "LFC": [1.0]}).to_csv(src, index=False)
    s = schema.load(SCHEMA_MD)
    decl = {"primary_file": "t", "primary_path": str(src), "primary_sheet": None,
            "target_column": "NotAColumn",
            "screens": [{"screen_key": "s1", "title": "t", "rationale": "r",
                         "row_filter": {}}]}
    out = db.build(schema=s, declaration=decl,
                   curated={"s1": {"blocks": {}, "readouts": {}}},
                   resolutions={"s1": {}}, out_dir=tmp_path / "b")
    assert any("NotAColumn" in p and "t.csv" in p for p in out["problems"])
    assert out["effect_rows"] == 0


def test_build_reads_each_screen_from_its_own_file(tmp_path):
    """Shifrut keeps its two screens in two workbooks. The screen names its own file
    and the build reads it there, instead of assuming one table per study."""
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"id": ["CD4"], "lfc": [1.0], "p": [0.01], "fdr": [0.05]}).to_csv(a, index=False)
    pd.DataFrame({"id": ["PTPN2"], "lfc": [-2.0], "p": [0.02], "fdr": [0.06]}).to_csv(b, index=False)
    s = schema.load(SCHEMA_MD)
    eff = {"fields": _EFFECT_TEXT,
           "column_mapping": [{"schema_field": "effect_logfc", "source_column": "lfc"}]
           + _stat_maps()}
    decl = {"primary_file": "a", "primary_path": str(a), "primary_sheet": None,
            "target_column": "id",
            "screens": [{"screen_key": "s1", "title": "A", "rationale": "r",
                         "row_filter": {}},
                        {"screen_key": "s2", "title": "B", "rationale": "r",
                         "file": "b", "path": str(b), "row_filter": {}}]}
    curated = {k: {"blocks": {"effect": eff}, "readouts": {}} for k in ("s1", "s2")}
    res = {"s1": {"target_id": {"CD4": "ENSG00000010610"}, "canonical": {"CD4": "CD4"}},
           "s2": {"target_id": {"PTPN2": "ENSG00000175354"},
                  "canonical": {"PTPN2": "PTPN2"}}}
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "out")
    assert out["effect_rows"] == 2 and out["problems"] == []


def test_a_wide_table_maps_one_effect_column_per_readout(tmp_path):
    """Henriksson's MAGeCK output is one column per cytokine. Each readout names its
    own effect column, so the readouts carry different numbers rather than five copies
    of whichever column the screen-level mapping happened to pick."""
    src = tmp_path / "w.csv"
    pd.DataFrame({"gene": ["Gata3"], "cr2_Il4": [1.5], "cr2_Il13": [-0.5],
                  "p": [0.01], "fdr": [0.05]}).to_csv(src, index=False)
    s = schema.load(SCHEMA_MD)
    decl = {"primary_file": "w", "primary_path": str(src), "primary_sheet": None,
            "target_column": "gene",
            "screens": [{"screen_key": "s1", "title": "W", "rationale": "r",
                         "row_filter": {},
                         "readouts": [{"readout_key": "il4",
                                       "effect_columns": {"effect_logfc": "cr2_Il4"}},
                                      {"readout_key": "il13",
                                       "effect_columns": {"effect_logfc": "cr2_Il13"}}]}]}
    out = db.build(schema=s, declaration=decl,
                   curated={"s1": {"blocks": {"effect": {"fields": _EFFECT_TEXT,
                                                         "column_mapping": _stat_maps()}},
                                   "readouts": {}}},
                   resolutions={"s1": {"target_id": {"Gata3": "ENSMUSG00000015619"},
                                       "canonical": {"Gata3": "Gata3"}}},
                   out_dir=tmp_path / "out")
    assert out["effect_rows"] == 2 and out["primary_key_violations"] == 0
    import duckdb
    con = duckdb.connect(out["database"])
    vals = dict(con.execute("SELECT readout, effect_logfc FROM effect").fetchall())
    con.close()
    assert vals == {"il4": 1.5, "il13": -0.5}


# -- derived fields --------------------------------------------------------------
def test_mode_effect_table_is_read_out_of_the_schema():
    """SCHEMA.md tabulates the mode -> (mrna, protein) mapping; it is parsed, not
    hardcoded, so a schema edit changes the pipeline with no code change."""
    s = schema.load(SCHEMA_MD)
    tbl = s.mode_effect_table()
    assert tbl["CRISPRa"] == ("up", "up")
    assert tbl["CRISPRi"] == ("down", "down")
    # the one asymmetric row: the locus is still transcribed, the protein is not made
    assert tbl["CRISPRn"] == ("none", "down")
    assert "other" not in tbl                     # the schema leaves it to the curator


def test_target_type_required_value_comes_from_the_schema():
    assert schema.load(SCHEMA_MD).required_value("target", "target_type") == "gene"


def test_derive_fills_counts_and_effects_for_a_curated_screen():
    s = schema.load(SCHEMA_MD)
    sc, iv, notes = derived.apply(
        s, screen_row={"screen_title": "T", "screen_publication_doi": "10.1/x"},
        screen_key="k", intervention_row={"intervention_mode": "CRISPRn"},
        n_targets=18930, n_readouts=2, curated=True, annotation_release="Ensembl 116")
    assert sc["screen_n_targets"] == 18930 and sc["screen_n_phenotypes"] == 2
    assert sc["screen_curation_status"] == "curated"
    assert sc["screen_annotation_release"] == "Ensembl 116"
    assert sc["screen_data_object"] == f"data/{sc['screen_id']}.h5ad"
    assert sc["schema_version"] == s.version
    assert (iv["intervention_expected_mrna_effect"],
            iv["intervention_expected_protein_effect"]) == ("none", "down")


def test_derive_clears_curated_data_fields_when_not_curated():
    """SCHEMA.md: where screen_curation_status is 'identified_not_curated', the fields
    describing curated data MUST be ABSENT — a mandatory field becoming forbidden."""
    s = schema.load(SCHEMA_MD)
    sc, _iv, notes = derived.apply(
        s, screen_row={"screen_title": "T", "screen_publication_doi": "10.1/x",
                       "screen_data_url": "http://example/x", "screen_n_targets": 5},
        screen_key="k", intervention_row={"intervention_mode": "other"},
        n_targets=None, n_readouts=1, curated=False, annotation_release="Ensembl 116",
        not_curated_reason="targets are CAR signalling domains")
    for f in derived.FORBIDDEN_WHEN_NOT_CURATED:
        assert not sc.get(f), f
    assert sc["screen_curation_status"] == "identified_not_curated"
    assert "CAR" in sc["screen_not_curated_reason"]
    assert any("forbidden" in n for n in notes)


def test_unmapped_mode_leaves_effects_unset_and_says_so():
    s = schema.load(SCHEMA_MD)
    _sc, iv, notes = derived.apply(
        s, screen_row={"screen_title": "T", "screen_publication_doi": "d"},
        screen_key="k", intervention_row={"intervention_mode": "sonic_hedgehog"},
        n_targets=1, n_readouts=1, curated=True, annotation_release=None)
    assert "intervention_expected_mrna_effect" not in iv
    assert any("mode->effect table" in n for n in notes)


def test_derived_fields_are_not_asked_of_extraction():
    """Every derived field must be excluded from what the extraction sub-agent is asked
    for, or the model will invent a value that silently overrides a computed one."""
    from curator.agents import extract as extract_agent
    s = schema.load(SCHEMA_MD)
    for name, blk in s.blocks.items():
        asked = set(extract_agent._asked_for(blk, "must")) | set(
            extract_agent._asked_for(blk, "may"))
        assert not (asked & set(derived.DERIVED)), f"{name} still asks for a derived field"
    # and the screen block should still have real work left to do
    assert extract_agent._asked_for(s.block("screen"), "must")


# -- gene resolution (offline parts only) -----------------------------------------
def test_unknown_organism_is_reported_not_guessed():
    r = genes.resolve(["CD4"], "NCBITaxon:9999")
    assert r.error and "no Ensembl prefix rule" in r.error
    assert not r.resolved


def test_species_prefixes_come_from_the_schema_rule():
    assert genes.SPECIES["NCBITaxon:9606"][1] == "ENSG"
    assert genes.SPECIES["NCBITaxon:10090"][1] == "ENSMUSG"
    assert genes.SPECIES["NCBITaxon:10116"][1] == "ENSRNOG"


def test_resolve_apply_rejects_a_proposal_that_does_not_resolve(monkeypatch):
    from curator.agents import resolve as resolve_agent
    res = genes.Resolution(organism="NCBITaxon:9606", resolved={"CD4": "ENSG00000010610"},
                           canonical={"CD4": "CD4"}, unresolved=["MADEUPGENE"])
    monkeypatch.setattr(genes, "resolve",
                        lambda syms, org, **kw: genes.Resolution(organism=org))
    tid, canon, report = resolve_agent.apply(res, {
        "labels": [{"label": "MADEUPGENE", "kind": "alias", "proposal": "STILLFAKE",
                    "rationale": "guess"}],
        "screen_verdict": "curatable", "verdict_reason": ""}, "NCBITaxon:9606")
    assert "MADEUPGENE" not in tid                       # proposal was not accepted
    assert "MADEUPGENE" in report["proposals_rejected"]


def test_resolve_apply_excludes_controls_and_non_genes():
    from curator.agents import resolve as resolve_agent
    res = genes.Resolution(organism="NCBITaxon:9606", resolved={"CD4": "ENSG00000010610"},
                           canonical={"CD4": "CD4"},
                           unresolved=["NonTargeting_0001", "CD28_ICD"])
    tid, _canon, report = resolve_agent.apply(res, {
        "labels": [{"label": "NonTargeting_0001", "kind": "control", "rationale": "ntc"},
                   {"label": "CD28_ICD", "kind": "not_a_gene",
                    "rationale": "CAR signalling domain"}],
        "screen_verdict": "curatable", "verdict_reason": ""}, "NCBITaxon:9606")
    assert set(tid) == {"CD4"}
    assert report["excluded"]["n"] == 2
    assert report["kinds"] == {"control": 1, "not_a_gene": 1}


# -- identifiers already in the source -------------------------------------------
def test_ensembl_accessions_in_the_target_column_are_accepted_as_themselves(monkeypatch):
    """Henriksson's MAGeCK output is keyed by ENSMUSG accession. A symbol-scoped lookup
    resolves none of them, which sent 17,571 real mouse genes into an "unresolved"
    residue and dropped them from the build. An accession with the organism's own
    prefix already IS the identifier SCHEMA.md asks for."""
    monkeypatch.setattr(genes, "_symbols_for", lambda ids, sp, pf: {ids[0]: "Gnai3"})
    monkeypatch.setattr(genes, "release", lambda: "Ensembl 116")
    r = genes.resolve(["ENSMUSG00000000001", "ENSMUSG00000015619.9"], "NCBITaxon:10090")
    assert r.resolved == {"ENSMUSG00000000001": "ENSMUSG00000000001",
                          "ENSMUSG00000015619.9": "ENSMUSG00000015619"}
    assert r.unresolved == [] and r.release == "Ensembl 116"


def test_an_accession_of_another_species_is_not_accepted(monkeypatch):
    """The prefix rule is the guard against a silent species mix-up; it applies to a
    published accession exactly as it applies to a looked-up one."""
    monkeypatch.setattr(genes, "_symbols_for", lambda ids, sp, pf: {})
    monkeypatch.setattr(genes, "release", lambda: None)
    r = genes.resolve(["ENSG00000010610"], "NCBITaxon:10090")
    assert r.resolved == {} and r.unresolved == ["ENSG00000010610"]
    assert "another" in (r.error or "")


# -- direction-matched effect columns --------------------------------------------
def _mageck(tmp_path):
    """MAGeCK publishes a depleted and an enriched statistic side by side."""
    src = tmp_path / "m.csv"
    pd.DataFrame({"id": ["A", "B"], "neg|lfc": [-1.0, 2.0],
                  "neg|p-value": [0.001, 0.9], "pos|p-value": [0.9, 0.002]}).to_csv(
        src, index=False)
    return src


def _decl(src, mapping):
    return ({"primary_file": "m", "primary_path": str(src), "primary_sheet": None,
             "target_column": "id",
             "screens": [{"screen_key": "s1", "title": "M", "rationale": "r",
                          "row_filter": {}}]},
            {"s1": {"blocks": {"effect": {"column_mapping": mapping}}, "readouts": {}}},
            {"s1": {"target_id": {"A": "ENSG00000010610", "B": "ENSG00000175354"},
                    "canonical": {"A": "A", "B": "B"}}})




# =================================================================================
# structured mappings
# =================================================================================
from curator import mappings                                          # noqa: E402

#: A source with a single p-value column, for the plain column mappings.
ONE_TAILED = "gene,LFC,p-value\nA,-2.0,0.001\nB,1.5,0.60\nC,0.0,0.50\n"

#: The spec fixture with an FDR column, for builds that must pass the effect-completeness rule.
FIXTURE_FDR = ("gene,LFC,neg|p-value,pos|p-value,fdr\nA,-2.0,0.001,0.75,0.01\n"
               "B,1.5,0.60,0.004,0.02\nC,0.0,0.50,0.50,0.9\n")

#: The fixture from the spec. A depletes, B enriches, C sits exactly on zero.
FIXTURE = "gene,LFC,neg|p-value,pos|p-value\nA,-2.0,0.001,0.75\nB,1.5,0.60,0.004\nC,0.0,0.50,0.50\n"


def _sheet(tmp_path, text=FIXTURE, name="m.csv"):
    p = tmp_path / name
    p.write_text(text)
    return p


def _run(tmp_path, mapping, *, text=FIXTURE, extra=None):
    """Resolve one mapping against the fixture; returns (values, report)."""
    src = _sheet(tmp_path, text)
    for fname, ftext in (extra or {}).items():
        (tmp_path / fname).write_text(ftext)
    sel = sources._read(src)
    m = mappings.normalise(mapping, schema_field="effect_pvalue")
    if m and m.file and not m.path:
        m.path = str(tmp_path / m.file)
    return mappings.resolve(m, sel=sel, label=sel["gene"], frames=mappings.Frames(),
                            screen_key="s1", readout_key="r1")


def _by_gene(sel_values):
    return {g: (None if pd.isna(v) else v)
            for g, v in zip(["A", "B", "C"], list(sel_values))}


# -- normalisation / backward compatibility ---------------------------------------
def test_a_direct_source_column_mapping_still_works(tmp_path):
    """The form every existing run on disk uses. It must keep resolving unchanged."""
    values, rep = _run(tmp_path, {"schema_field": "effect_pvalue",
                                  "source_column": "p-value"}, text=ONE_TAILED)
    assert rep.resolved and rep.operation == "column"
    assert _by_gene(values) == {"A": 0.001, "B": 0.60, "C": 0.50}
    assert rep.populated_rows == 3 and rep.null_source_values == 0


def test_one_tail_of_a_two_tailed_source_is_refused(tmp_path):
    """MAGeCK-style sources report a depleted and an enriched p-value side by side. Mapping
    effect_pvalue to one of them alone stores a wrong-direction value for every target that
    moved the other way, so the mapping is refused and `choose_by_sign` is asked for."""
    values, rep = _run(tmp_path, {"schema_field": "effect_pvalue",
                                  "source_column": "neg|p-value"})
    assert not rep.resolved and values is None
    assert "choose_by_sign" in rep.reason and "pos|p-value" in rep.reason


def test_a_bare_string_is_read_as_a_column_name(tmp_path):
    values, rep = _run(tmp_path, "p-value", text=ONE_TAILED)
    assert rep.resolved and _by_gene(values)["A"] == 0.001


def test_the_structured_column_form_is_equivalent(tmp_path):
    values, rep = _run(tmp_path, {"schema_field": "effect_pvalue",
                                  "value": {"operation": "column",
                                            "column": "p-value"}}, text=ONE_TAILED)
    assert rep.resolved and _by_gene(values) == {"A": 0.001, "B": 0.60, "C": 0.50}


# -- choose_by_sign ---------------------------------------------------------------
def _sign(**over):
    val = {"operation": "choose_by_sign", "direction_column": "LFC",
           "negative_column": "neg|p-value", "positive_column": "pos|p-value",
           "zero_policy": "null"}
    val.update(over)
    return {"schema_field": "effect_pvalue", "value": val}


def test_choose_by_sign_selects_each_side_and_honours_zero_policy(tmp_path):
    """The spec's expected answer: A -> 0.001, B -> 0.004, C -> null."""
    values, rep = _run(tmp_path, _sign())
    assert rep.resolved
    assert _by_gene(values) == {"A": 0.001, "B": 0.004, "C": None}
    assert rep.zero_direction_rows == 1
    assert rep.populated_rows == 2 and rep.expected_source_rows == 3


def test_choose_by_sign_leaves_one_value_per_row(tmp_path):
    """The operation selects a source column; it does not add rows."""
    values, _ = _run(tmp_path, _sign())
    assert len(values) == 3


def test_a_null_direction_yields_a_null_value_and_is_counted(tmp_path):
    text = "gene,LFC,neg|p-value,pos|p-value\nA,-2.0,0.001,0.75\nB,,0.60,0.004\nC,0.0,0.5,0.5\n"
    values, rep = _run(tmp_path, _sign(), text=text)
    assert rep.resolved                       # a null direction is data, not a defect
    assert _by_gene(values) == {"A": 0.001, "B": None, "C": None}
    assert rep.null_direction_rows == 1 and rep.zero_direction_rows == 1


def test_a_non_numeric_direction_fails_validation(tmp_path):
    text = "gene,LFC,neg|p-value,pos|p-value\nA,-2.0,0.001,0.75\nB,up,0.60,0.004\nC,0.0,0.5,0.5\n"
    values, rep = _run(tmp_path, _sign(), text=text)
    assert values is None and not rep.resolved
    assert "non-numeric" in rep.reason


@pytest.mark.parametrize("drop", ["direction_column", "negative_column", "positive_column"])
def test_a_missing_choose_by_sign_column_fails_validation(tmp_path, drop):
    values, rep = _run(tmp_path, _sign(**{drop: "not_a_column"}))
    assert values is None and not rep.resolved
    assert "not_a_column" in rep.reason
    assert rep.affected_rows == 3


def test_an_unsupported_zero_policy_is_rejected_by_name(tmp_path):
    values, rep = _run(tmp_path, _sign(zero_policy="use_negative"))
    assert values is None and not rep.resolved
    assert "use_negative" in rep.reason and "null" in rep.reason


def test_an_unsupported_operation_is_rejected_by_name(tmp_path):
    values, rep = _run(tmp_path, {"schema_field": "effect_pvalue",
                                  "value": {"operation": "average_of_columns"}})
    assert values is None and not rep.resolved
    assert "average_of_columns" in rep.reason


# -- prose is never parsed --------------------------------------------------------
def test_a_combined_column_name_is_an_error_not_all_null(tmp_path):
    """`neg|p-value / pos|p-value` is a column name that does not exist. The build used
    to write 57,029 rows of null for it and report success."""
    values, rep = _run(tmp_path, {"schema_field": "effect_pvalue",
                                  "source_column": "neg|p-value / pos|p-value"})
    assert values is None and not rep.resolved
    assert "column does not exist" in rep.reason
    assert rep.affected_rows == 3
    assert "ERROR: Unresolved mapping" in rep.render()


def test_a_file_colon_column_string_is_not_interpreted(tmp_path):
    values, rep = _run(tmp_path, {"schema_field": "effect_pvalue",
                                  "source_column": "out_screen_pval.csv:il4"},
                       extra={"out_screen_pval.csv": "gene,il4\nA,0.01\n"})
    assert values is None and not rep.resolved
    assert "column does not exist" in rep.reason
    assert "out_screen_pval.csv:il4" in rep.reason


def test_a_transformation_written_in_note_is_not_executed(tmp_path):
    values, rep = _run(tmp_path, {
        "schema_field": "effect_pvalue", "source_column": "made_up",
        "note": "use neg|p-value where LFC<0 and pos|p-value where LFC>0"})
    assert values is None and not rep.resolved


# -- another file, via an explicit join -------------------------------------------
PVALS = "gene,il4\nB,0.004\nA,0.001\nC,0.5\n"          # deliberately a different order


def _joined(**over):
    m = {"schema_field": "effect_pvalue",
         "source": {"file": "pv.csv"},
         "value": {"operation": "column", "column": "il4"},
         "join": {"left_key": "gene", "right_key": "gene", "cardinality": "one_to_one"}}
    for k, v in over.items():
        if v is None:
            m.pop(k, None)
        else:
            m[k].update(v) if isinstance(v, dict) and k in m else m.update({k: v})
    return m


def test_a_pvalue_can_be_loaded_from_another_file_through_a_join(tmp_path):
    values, rep = _run(tmp_path, _joined(), extra={"pv.csv": PVALS})
    assert rep.resolved, rep.reason
    assert _by_gene(values) == {"A": 0.001, "B": 0.004, "C": 0.5}   # matched by key, not position
    assert rep.unmatched_join_rows == 0


def test_a_foreign_source_without_a_join_is_rejected(tmp_path):
    values, rep = _run(tmp_path, _joined(join=None), extra={"pv.csv": PVALS})
    assert values is None and not rep.resolved
    assert "declares no join" in rep.reason


def test_a_missing_join_key_is_reported(tmp_path):
    values, rep = _run(tmp_path, _joined(join={"left_key": "gene", "right_key": "symbol",
                                               "cardinality": "one_to_one"}),
                       extra={"pv.csv": PVALS})
    assert values is None and not rep.resolved
    assert "right_key 'symbol'" in rep.reason


def test_a_duplicate_right_key_is_reported(tmp_path):
    """A non-unique right key would multiply effect rows and break the primary key."""
    values, rep = _run(tmp_path, _joined(),
                       extra={"pv.csv": "gene,il4\nA,0.001\nA,0.002\nB,0.004\nC,0.5\n"})
    assert values is None and not rep.resolved
    assert "not unique" in rep.reason and "duplicate" in rep.reason


def test_an_unmatched_key_violates_a_declared_one_to_one(tmp_path):
    values, rep = _run(tmp_path, _joined(),
                       extra={"pv.csv": "gene,il4\nA,0.001\nB,0.004\n"})
    assert values is None and not rep.resolved
    assert "one_to_one" in rep.reason and "no match" in rep.reason


def test_many_to_one_tolerates_unmatched_left_keys_and_counts_them(tmp_path):
    values, rep = _run(tmp_path, _joined(join={"left_key": "gene", "right_key": "gene",
                                               "cardinality": "many_to_one"}),
                       extra={"pv.csv": "gene,il4\nA,0.001\nB,0.004\n"})
    assert rep.resolved
    assert _by_gene(values) == {"A": 0.001, "B": 0.004, "C": None}
    assert rep.unmatched_join_rows == 1


def test_an_unsupported_cardinality_is_rejected(tmp_path):
    values, rep = _run(tmp_path, _joined(join={"left_key": "gene", "right_key": "gene",
                                               "cardinality": "many_to_many"}),
                       extra={"pv.csv": PVALS})
    assert values is None and not rep.resolved
    assert "many_to_many" in rep.reason


def test_a_missing_source_file_is_reported(tmp_path):
    values, rep = _run(tmp_path, _joined())          # pv.csv was never written
    assert values is None and not rep.resolved
    assert "does not exist" in rep.reason or "was not found" in rep.reason


# -- a real null is not a broken mapping ------------------------------------------
def test_a_genuinely_null_source_value_stays_distinguishable_from_a_broken_mapping(tmp_path):
    """The distinction the whole module exists for: an empty cell is a fact about the
    study, an unreadable column is a defect in the declaration."""
    text = "gene,LFC,p-value\nA,-2.0,\nB,1.5,0.60\nC,0.0,0.5\n"
    values, ok = _run(tmp_path, {"schema_field": "effect_pvalue",
                                 "source_column": "p-value"}, text=text)
    assert ok.resolved and ok.null_source_values == 1 and ok.populated_rows == 2
    assert values is not None and pd.isna(list(values)[0])

    _v, bad = _run(tmp_path, {"schema_field": "effect_pvalue",
                              "source_column": "absent"}, text=text)
    assert not bad.resolved and bad.populated_rows == 0
    assert ok.to_dict()["resolved"] is True and bad.to_dict()["resolved"] is False


# -- integration: the build must not report success on a broken mapping -----------
def _build_with(tmp_path, effect_mapping, *, text=FIXTURE, extra=None):
    src = _sheet(tmp_path, text)
    for fname, ftext in (extra or {}).items():
        (tmp_path / fname).write_text(ftext)
    decl = {"primary_file": "m.csv", "primary_path": str(src), "primary_sheet": None,
            "target_column": "gene",
            "screens": [{"screen_key": "s1", "title": "T", "rationale": "r",
                         "row_filter": {}}]}
    for m in effect_mapping:
        if m.get("source", {}).get("file"):
            m["source"]["path"] = str(tmp_path / m["source"]["file"])
    curated = {"s1": {"blocks": {"effect": {"fields": _EFFECT_TEXT,
                                            "column_mapping": effect_mapping}},
                      "readouts": {}}}
    res = {"s1": {"target_id": {"A": "ENSG00000010610", "B": "ENSG00000175354",
                                "C": "ENSG00000043462"},
                  "canonical": {"A": "A", "B": "B", "C": "C"}}}
    return db.build(schema=schema.load(SCHEMA_MD), declaration=decl, curated=curated,
                    resolutions=res, out_dir=tmp_path / "out")


def test_build_reports_ok_when_every_mapping_resolves(tmp_path):
    out = _build_with(tmp_path, [
        {"schema_field": "effect_logfc", "value": {"operation": "column", "column": "LFC"}},
        {"schema_field": "effect_pvalue", "value": {
            "operation": "choose_by_sign", "direction_column": "LFC",
            "negative_column": "neg|p-value", "positive_column": "pos|p-value",
            "zero_policy": "null"}},
        {"schema_field": "effect_fdr", "source_column": "fdr"}], text=FIXTURE_FDR)
    assert out["status"] == "ok" and out["ok"] is True
    assert out["unresolved_mappings"] == []
    import duckdb
    con = duckdb.connect(out["database"])
    got = dict(con.execute("SELECT target_name, effect_pvalue FROM effect").fetchall())
    con.close()
    assert got == {"A": 0.001, "B": 0.004, "C": None}


def test_build_is_incomplete_when_a_mapping_is_unresolved(tmp_path):
    out = _build_with(tmp_path, [
        {"schema_field": "effect_logfc", "value": {"operation": "column", "column": "LFC"}},
        {"schema_field": "effect_pvalue",
         "value": {"operation": "column", "column": "neg|p-value / pos|p-value"}},
        {"schema_field": "effect_fdr", "source_column": "fdr"}], text=FIXTURE_FDR)
    assert out["status"] == "incomplete" and out["ok"] is False
    assert len(out["unresolved_mappings"]) == 1
    assert out["unresolved_required_mappings"], "effect_pvalue is a MUST field"
    assert out["affected_rows_total"] == 3
    assert "ERROR: Unresolved mapping" in out["error"]
    assert "effect_pvalue" in out["error"] and "column does not exist" in out["error"]
    # effect_pvalue is mandatory and now has no value on any target, so the rows are withheld
    # (the mappings stay declared; fixing the mapping and rebuilding restores them)
    assert out["effect_rows"] == 0
    assert any("withheld 3 effect row(s)" in p and "effect_pvalue" in p for p in out["problems"])


def test_the_mapping_report_is_written_with_counts(tmp_path):
    out = _build_with(tmp_path, [
        {"schema_field": "effect_logfc", "value": {"operation": "column", "column": "LFC"}},
        {"schema_field": "effect_pvalue", "value": {
            "operation": "choose_by_sign", "direction_column": "LFC",
            "negative_column": "neg|p-value", "positive_column": "pos|p-value",
            "zero_policy": "null"}}])
    report = json.loads((tmp_path / "out" / "mapping_report.json").read_text())
    assert report["status"] == "ok"
    pval = next(m for m in report["mappings"] if m["schema_field"] == "effect_pvalue")
    assert pval["operation"] == "choose_by_sign"
    assert pval["expected_source_rows"] == 3 and pval["populated_rows"] == 2
    assert pval["zero_direction_rows"] == 1
    assert pval["screen_key"] == "s1" and pval["readout_key"] == "default"
    assert set(pval["columns"]) == {"LFC", "neg|p-value", "pos|p-value"}


def test_a_run_cannot_finish_on_an_incomplete_build(tmp_path):
    """`finish` is the tool that declares the study curated. It refuses while a mapping
    the curation asked for could not be executed."""
    from curator import brain
    state = brain.State(sources_dir=tmp_path, manuscript_path=tmp_path / "m.md",
                        out_dir=tmp_path)
    state.declaration = {"screens": [{"screen_key": "s1"}]}
    state.db_result = {"status": "incomplete",
                       "unresolved_mappings": [{"schema_field": "effect_pvalue"}],
                       "affected_rows_total": 57029}
    execute = brain.build_tools(object(), schema.load(SCHEMA_MD), state)
    out, _is_error = execute("finish", {"summary": "all done"})
    assert "refused" in out and "57,029" in out
    assert state.finished is False

    state.db_result["status"] = "ok"
    out, _ = execute("finish", {"summary": "all done"})
    assert state.finished is True


def test_declare_screens_reports_row_counts_per_readout(tmp_path):
    """Covers the brain tool end to end. It was calling a helper that had moved modules,
    which every unit test missed because none of them went through `declare_screens` —
    four studies failed at the first declaration before this test existed."""
    from curator import brain
    src = tmp_path / "t.csv"
    pd.DataFrame({"gene": ["A", "B", "C", "D"], "arm": ["x", "x", "y", "y"],
                  "lfc": [1.0, 2.0, 3.0, 4.0]}).to_csv(src, index=False)
    state = brain.State(sources_dir=tmp_path, manuscript_path=tmp_path / "m.md",
                        out_dir=tmp_path)
    state.files = [{"name": "t.csv", "path": str(src), "bytes": src.stat().st_size}]

    class _LLM:
        def count_tokens(self, text):
            return len(text) // 4

    execute = brain.build_tools(_LLM(), schema.load(SCHEMA_MD), state)
    out, is_error = execute("declare_screens", {
        "primary_file": "t.csv", "primary_sheet": None, "target_column": "gene",
        "screens": [{"screen_key": "s1", "title": "X", "rationale": "r",
                     "row_filter": {"arm": "x"}},
                    {"screen_key": "s2", "title": "Y", "rationale": "r",
                     "row_filter": {"arm": "y"},
                     "readouts": [{"readout_key": "a", "effect_columns": {
                         "effect_logfc": "lfc"}}]}]})
    assert not is_error, out
    got = json.loads(out)
    assert got["accepted"] and got["n_screens"] == 2
    counts = {c["screen_key"]: c["rows_matched"] for c in got["row_counts"]}
    assert counts == {"s1": 2, "s2": 2}
    assert state.table_view_text                       # the sub-agents' data context


def test_check_mappings_finds_a_broken_mapping_before_the_build(tmp_path):
    """The point of the step: the brain learns the mapping is unusable while it can
    still recurate, instead of after paying for the whole curation."""
    from curator import brain
    src = tmp_path / "t.csv"
    pd.DataFrame({"gene": ["A", "B"], "lfc": [1.0, -2.0]}).to_csv(src, index=False)
    state = brain.State(sources_dir=tmp_path, manuscript_path=tmp_path / "m.md",
                        out_dir=tmp_path)
    state.files = [{"name": "t.csv", "path": str(src), "bytes": 1}]
    state.declaration = {"primary_file": "t.csv", "primary_path": str(src),
                         "primary_sheet": None, "target_column": "gene",
                         "screens": [{"screen_key": "s1", "title": "X", "rationale": "r",
                                      "row_filter": {}}]}
    state.curated = {"s1": {"blocks": {"effect": {"column_mapping": [
        {"schema_field": "effect_logfc", "value": {"operation": "column", "column": "lfc"}},
        {"schema_field": "effect_pvalue",
         "value": {"operation": "column", "column": "neg|p / pos|p"}}]}}, "readouts": {}}}

    execute = brain.build_tools(object(), schema.load(SCHEMA_MD), state)
    out, is_error = execute("check_mappings", {})
    assert not is_error, out
    got = json.loads(out)
    assert got["checked"] == 2 and got["unresolved"] == 1
    bad = got["unresolved_mappings"][0]
    assert bad["schema_field"] == "effect_pvalue" and bad["affected_rows"] == 2


# -- per-screen validation --------------------------------------------------------
def _entry():
    def blk(**kw):
        return {"fields": [{"field": k, "value": v, "evidence_quote": "", "source": "m",
                            "confidence": 1.0} for k, v in kw.items()],
                "column_mapping": [], "must_field_report": []}
    return {"blocks": {"cellular_system": blk(cellular_system_name="CD4+ T cells"),
                       "intervention": blk(intervention_mode="CRISPR-KO")},
            "readouts": {"il2": {"phenotype": blk(phenotype_category="cytokines"),
                                 "assay": blk(assay_stimulation="anti-CD3")}}}


def test_apply_screen_routes_each_verdict_to_its_own_unit():
    entry = _entry()
    result = {"screen_assessment": "fine",
              "_vocabularies": {
                  "intervention.intervention_mode": ["CRISPRn", "CRISPRi"],
                  "phenotype.phenotype_category": ["protein_expression", "functional"]},
              "verdicts": [
                  {"block": "intervention", "readout": "", "field": "intervention_mode",
                   "verdict": "fix", "corrected_value": "CRISPRn",
                   "justification": "not a member", "citation_type": "schema_rule"},
                  {"block": "phenotype", "readout": "il2", "field": "phenotype_category",
                   "verdict": "fix", "corrected_value": "functional",
                   "justification": "not a member", "citation_type": "schema_rule"},
                  {"block": "assay", "readout": "il2", "field": "assay_stimulation",
                   "verdict": "unsupported", "corrected_value": "",
                   "justification": "cannot verify", "citation_type": "none"}],
              "missing_musts": []}
    out, changes = validate.apply_screen(entry, result)
    iv = {f["field"]: f["value"] for f in out["blocks"]["intervention"]["fields"]}
    ph = {f["field"]: f["value"] for f in out["readouts"]["il2"]["phenotype"]["fields"]}
    assert iv["intervention_mode"] == "CRISPRn"        # screen-scoped block corrected
    assert ph["phenotype_category"] == "functional"    # readout-scoped block corrected
    actions = {(c["block"], c.get("readout"), c["action"]) for c in changes}
    assert ("assay", "il2", "flagged") in actions
    assert out["_validation"]["screen_assessment"] == "fine"


def test_apply_screen_discards_a_verdict_for_a_unit_that_was_not_audited():
    """Misrouting a correction is the failure this stage exists to prevent."""
    entry = _entry()
    result = {"screen_assessment": "", "_vocabularies": {},
              "verdicts": [{"block": "phenotype", "readout": "il17",
                            "field": "phenotype_category", "verdict": "unsupported",
                            "corrected_value": "", "justification": "x",
                            "citation_type": "none"}],
              "missing_musts": []}
    out, changes = validate.apply_screen(entry, result)
    assert changes[0]["action"] == "unit_unknown"
    assert "il17" not in out["readouts"]
    ph = {f["field"]: f["value"] for f in out["readouts"]["il2"]["phenotype"]["fields"]}
    assert ph["phenotype_category"] == "cytokines"     # untouched


def test_run_screen_audits_every_mandatory_field_of_every_unit():
    """One call, but the scope must still be every MUST of every block and readout —
    the saving is in the number of calls, not in what gets checked."""
    captured = {}

    class _LLM:
        def structured(self, *, stage, system, user, json_schema, effort, max_tokens):
            captured.update(stage=stage, system=system, user=user)
            return {"verdicts": [], "missing_musts": [], "screen_assessment": ""}

    s = schema.load(SCHEMA_MD)
    entry = _entry()
    entry["readouts"]["ifng"] = entry["readouts"]["il2"]
    res = validate.run_screen(_LLM(), schema=s, screen={"screen_key": "s1"}, entry=entry,
                              manuscript="M", table_view_text="T",
                              blocks=("screen", "cellular_system", "intervention",
                                      "target", "effect", "assay", "phenotype"))
    a = res["_audit"]
    # 5 screen-scoped blocks + 2 readout-scoped blocks x 2 readouts = 9 units
    assert a["units"] == 9
    expected = sum(len(validate._scope(s, b))
                   for b in ("screen", "cellular_system", "intervention", "target", "effect")) \
        + 2 * sum(len(validate._scope(s, b)) for b in ("assay", "phenotype"))
    assert a["must_in_scope"] == expected
    assert a["must_adjudicated"] == 0            # the stub returned nothing
    assert len(a["must_not_adjudicated"]) == expected
    # every closed vocabulary in force is named in the prompt
    assert "intervention.intervention_mode" in a["closed_vocabulary_fields"]
    assert '`intervention.intervention_mode` MUST be one of' in captured["system"][2]
    assert captured["stage"] == "validate:s1"


def test_a_scoped_reaudit_keeps_the_other_blocks_verdicts():
    """`recurate_block` re-extracts one block. Re-auditing all seven would hand back the
    saving one block at a time; discarding the other six verdicts would lose findings
    nothing has invalidated."""
    entry = _entry()
    first = {"screen_assessment": "", "_vocabularies": {},
             "verdicts": [{"block": "cellular_system", "readout": "",
                           "field": "cellular_system_name", "verdict": "unsupported",
                           "corrected_value": "", "justification": "a",
                           "citation_type": "none"},
                          {"block": "intervention", "readout": "",
                           "field": "intervention_mode", "verdict": "unsupported",
                           "corrected_value": "", "justification": "b",
                           "citation_type": "none"}],
             "missing_musts": []}
    validate.apply_screen(entry, first)
    assert len(entry["_validation"]["changes"]) == 2

    second = {"screen_assessment": "", "_vocabularies": {},
              "verdicts": [{"block": "intervention", "readout": "",
                            "field": "intervention_mode", "verdict": "ok",
                            "corrected_value": "", "justification": "",
                            "citation_type": "none"}],
              "missing_musts": []}
    validate.apply_screen(entry, second, scope=("intervention",))
    blocks = [c["block"] for c in entry["_validation"]["changes"]]
    assert blocks == ["cellular_system"]              # intervention's flag cleared, other kept
    assert entry["_validation"]["scope"] == ["intervention"]


def test_a_recovered_must_outside_a_closed_vocabulary_is_only_proposed():
    """Its one real firing put "2" into an empty `cellular_system_replicates_n` against
    a ground truth of 4, and lifted that run's coverage to a spurious 36/36. An empty
    mandatory field is a visible gap; a plausible wrong number in it is not."""
    ext = {"fields": [], "column_mapping": [], "must_field_report": []}
    v = {"verdicts": [], "block_assessment": "",
         "missing_musts": [{"field": "cellular_system_replicates_n",
                            "supported_value": "2",
                            "evidence_quote": "two donors"}]}
    out, changes = validate.apply(ext, v, {})
    assert out["fields"] == []                      # nothing written
    assert changes[0]["action"] == "proposed_must" and changes[0]["proposed"] == "2"


def test_a_recovered_must_inside_a_closed_vocabulary_is_written():
    ext = {"fields": [], "column_mapping": [], "must_field_report": []}
    v = {"verdicts": [], "block_assessment": "",
         "missing_musts": [{"field": "intervention_mode", "supported_value": "CRISPRn",
                            "evidence_quote": "Cas9 RNP"}]}
    out, changes = validate.apply(ext, v, {"intervention_mode": ["CRISPRn", "CRISPRi"]})
    assert {f["field"]: f["value"] for f in out["fields"]} == {"intervention_mode": "CRISPRn"}
    assert changes[0]["action"] == "recovered_must"


def test_the_validator_can_never_write_a_free_text_value():
    """The single rule, stated as a property: across both write paths, every value the
    validator introduces is a member of a closed vocabulary."""
    vocab = {"phenotype_category": ["protein_expression", "functional"]}
    ext = {"fields": [{"field": "phenotype_category", "value": "cytokines",
                       "evidence_quote": "", "source": "m", "confidence": 1.0},
                      {"field": "phenotype_description", "value": "original",
                       "evidence_quote": "", "source": "m", "confidence": 1.0}],
           "column_mapping": [], "must_field_report": []}
    v = {"block_assessment": "",
         "verdicts": [{"field": "phenotype_category", "verdict": "fix",
                       "corrected_value": "functional", "justification": "j",
                       "citation_type": "schema_rule"},
                      {"field": "phenotype_description", "verdict": "fix",
                       "corrected_value": "rewritten", "justification": "j",
                       "citation_type": "schema_rule"}],
         "missing_musts": [{"field": "phenotype_name", "supported_value": "IL-2",
                            "evidence_quote": "q"}]}
    out, _ = validate.apply(ext, v, vocab)
    got = {f["field"]: f["value"] for f in out["fields"]}
    assert got["phenotype_category"] == "functional"     # vocabulary member: written
    assert got["phenotype_description"] == "original"    # free text: untouched
    assert "phenotype_name" not in got                   # free text: not invented


# -- the MUST-field gate that replaced the validator --------------------------------
def _curated_screen(**filled):
    def blk(fields, unavailable=()):
        return {"fields": [{"field": k, "value": v, "evidence_quote": "", "source": "m",
                            "confidence": 1.0} for k, v in fields.items()],
                "column_mapping": [],
                "must_field_report": [{"field": f, "status": "unavailable",
                                       "reason": f"the paper does not state {f}"}
                                      for f in unavailable]}
    return {"blocks": {"cellular_system": blk(filled, ("cellular_system_replicates_n",))},
            "readouts": {}}


def _state_with(tmp_path, curated):
    from curator import brain
    s = brain.State(sources_dir=tmp_path, manuscript_path=tmp_path / "m.md",
                    out_dir=tmp_path)
    s.curated = curated
    s.declaration = {"screens": [{"screen_key": k} for k in curated]}
    s.db_result = {"status": "ok"}
    return s


def test_must_gaps_reports_empty_fields_with_the_extractors_reason(tmp_path):
    from curator import brain
    s = schema.load(SCHEMA_MD)
    state = _state_with(tmp_path, {"s1": _curated_screen(
        cellular_system_name="CD4+ T cells", organism_ontology_term_id="NCBITaxon:9606")})
    gaps = brain.must_gaps(s, state)
    fields = {g["field"] for g in gaps}
    assert "cellular_system_replicates_n" in fields
    assert "cellular_system_name" not in fields          # filled
    got = next(g for g in gaps if g["field"] == "cellular_system_replicates_n")
    assert "does not state" in got["extractor_reason"]   # the extractor's own words
    assert got["screen_key"] == "s1" and got["block"] == "cellular_system"


def test_a_derived_field_is_not_a_gap(tmp_path):
    """`intervention_expected_*`, the counts and the identifiers are filled at build
    time from the declarations. Reporting them as gaps would send the orchestrator
    hunting for values the schema computes."""
    from curator import brain, derived
    s = schema.load(SCHEMA_MD)
    state = _state_with(tmp_path, {"s1": {"blocks": {"intervention": {
        "fields": [], "column_mapping": [], "must_field_report": []}}, "readouts": {}}})
    fields = {g["field"] for g in brain.must_gaps(s, state)}
    assert fields and not (fields & set(derived.DERIVED))


def test_finish_refuses_while_a_mandatory_field_is_unaccounted_for(tmp_path):
    from curator import brain
    s = schema.load(SCHEMA_MD)
    state = _state_with(tmp_path, {"s1": _curated_screen(
        cellular_system_name="CD4+ T cells")})
    execute = brain.build_tools(object(), s, state)
    out, _ = execute("finish", {"summary": "done"})
    got = json.loads(out)
    assert "refused" in got and got["unaccounted"]
    assert state.finished is False


def test_finish_accepts_once_every_gap_carries_a_reason(tmp_path):
    from curator import brain
    s = schema.load(SCHEMA_MD)
    state = _state_with(tmp_path, {"s1": _curated_screen(
        cellular_system_name="CD4+ T cells")})
    execute = brain.build_tools(object(), s, state)
    gaps = brain.must_gaps(s, state)
    out, _ = execute("finish", {"summary": "done", "unfilled_must_fields": [
        {**{k: g[k] for k in ("screen_key", "block", "readout", "field")},
         "reason": "the paper does not report it"} for g in gaps]})
    got = json.loads(out)
    assert got["done"] is True and state.finished is True
    assert got["unfilled_mandatory_fields"] == len(gaps)


def test_a_gap_listed_without_a_reason_does_not_count_as_accounted_for(tmp_path):
    """Otherwise the gate is satisfied by echoing the list back, which is exactly the
    unremarked omission it exists to prevent."""
    from curator import brain
    s = schema.load(SCHEMA_MD)
    state = _state_with(tmp_path, {"s1": _curated_screen(
        cellular_system_name="CD4+ T cells")})
    execute = brain.build_tools(object(), s, state)
    gaps = brain.must_gaps(s, state)
    out, _ = execute("finish", {"summary": "done", "unfilled_must_fields": [
        {**{k: g[k] for k in ("screen_key", "block", "readout", "field")}, "reason": ""}
        for g in gaps]})
    assert "refused" in json.loads(out) and state.finished is False


def test_check_must_fields_groups_by_screen_and_is_free(tmp_path):
    from curator import brain
    s = schema.load(SCHEMA_MD)
    state = _state_with(tmp_path, {"s1": _curated_screen(
        cellular_system_name="CD4+ T cells")})
    execute = brain.build_tools(object(), s, state)   # no LLM: must not call one
    out, is_error = execute("check_must_fields", {})
    assert not is_error
    got = json.loads(out)
    assert got["unfilled"] > 0 and "s1" in got["by_screen"]
    assert state.must_checked is True


def test_the_pipeline_no_longer_calls_the_validator(tmp_path):
    """The validator is disabled, not deleted — `agents/validate.py` and its tests stay
    so the decision can be revisited against its own evidence."""
    import inspect
    from curator import brain
    src = inspect.getsource(brain)
    assert "validate_agent" not in src
    from curator.agents import validate            # still importable
    assert hasattr(validate, "run_screen")


# -- robustness found by the corpus smoke test --------------------------------------
def test_an_unreadable_workbook_is_reported_not_raised(tmp_path):
    """A supplement download that returned an HTML error page keeps its `.xlsx` name.
    `sheet_names` raises BadZipFile on those, which killed triage for a whole study
    before it looked at the 24 tables that were fine."""
    bad = tmp_path / "supplement.xlsx"
    bad.write_bytes(b"<!doctype html><html><body>Error 404</body></html>")
    out = sources.sheet_index(bad)
    assert len(out) == 1 and out[0]["unreadable"] is True
    assert "HTML" in out[0]["looks_like"]
    assert "BadZipFile" in out[0]["error"]


def test_a_transient_api_error_is_retried_not_surfaced_as_a_tool_failure(monkeypatch):
    """A 529 is the service asking to be retried. Surfaced as a tool error it read to
    the brain as "declare_screens is broken", and one study logged 119 tool errors
    hammering it."""
    from curator import llm as llm_mod
    calls = {"n": 0}

    class _Overloaded(Exception):
        status_code = 529

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _Overloaded("System is overloaded")
        return "ok"

    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    assert llm_mod._with_retry("t", flaky) == "ok"
    assert calls["n"] == 3


def test_a_non_transient_error_is_not_retried(monkeypatch):
    from curator import llm as llm_mod
    calls = {"n": 0}

    class _BadRequest(Exception):
        status_code = 400

    def always():
        calls["n"] += 1
        raise _BadRequest("invalid schema")

    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    with pytest.raises(_BadRequest):
        llm_mod._with_retry("t", always)
    assert calls["n"] == 1, "a 400 is a fact about the request; retrying wastes money"


# -- corpus audit detectors ---------------------------------------------------------
def _audit_mod():
    """`audit_corpus.py` is a script beside the package, not inside it.

    It must be registered in `sys.modules` BEFORE exec: `@dataclass` resolves its
    fields through `sys.modules[cls.__module__]`, so an unregistered module makes every
    dataclass in it raise `NoneType has no attribute __dict__`.
    """
    import importlib.util
    import sys
    if "audit_corpus" in sys.modules:
        return sys.modules["audit_corpus"]
    spec = importlib.util.spec_from_file_location(
        "audit_corpus", Path(__file__).resolve().parents[1] / "audit_corpus.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["audit_corpus"] = m
    spec.loader.exec_module(m)
    return m


def _tabs(effect=None, screen=None, cs=None, iv=None, pheno=None):
    empty = pd.DataFrame()
    return {"screen": screen if screen is not None else empty,
            "cellular_system": cs if cs is not None else empty,
            "intervention": iv if iv is not None else empty,
            "assay": empty, "phenotype": pheno if pheno is not None else empty,
            "target": empty, "effect": effect if effect is not None else empty}


def test_audit_detects_stacked_arms_as_an_error():
    """zhao2021's signature: the whole sheet taken for each readout, so every target
    appears once per stacked arm. A clean integer ratio over >50% of rows is the tell."""
    m = _audit_mod()
    eff = pd.DataFrame({"screen_id": ["s"] * 8, "readout": ["r"] * 8,
                        "target_id": ["A", "B", "A", "B", "A", "B", "A", "B"],
                        "effect_logfc": range(8)})
    a = m.Audit()
    m.check_primary_key(a, "study", _tabs(effect=eff))
    f = [x for x in a.findings if x.check == "primary-key-collision"]
    assert len(f) == 1 and f[0].severity == "ERROR"
    assert f[0].evidence["duplication_ratio"] == 4.0
    assert "stacks 4 arms" in f[0].detail


def test_audit_separates_an_annotation_merge_from_a_duplicated_label():
    """Two things collide on this key and only one is a curation problem. Rows from
    DIFFERENT source labels that Ensembl merged (PALM2 + AKAP2) are real distinct
    measurements; the SAME label twice is one label covering two genes."""
    m = _audit_mod()
    eff = pd.DataFrame({
        "screen_id": ["s"] * 4, "readout": ["r"] * 4,
        "target_id": ["ENSG1", "ENSG1", "ENSG2", "ENSG2"],
        "_source_target_label": ["PALM2", "AKAP2", "2021-03-01", "2021-03-01"],
        "effect_logfc": [0.3, -0.7, 1.0, 2.0]})
    a = m.Audit()
    m.check_primary_key(a, "study", _tabs(effect=eff))
    merge = [x for x in a.findings if x.check == "annotation-merge-collision"]
    dupl = [x for x in a.findings if x.check == "duplicate-source-label"]
    assert len(merge) == 1 and merge[0].severity == "WARN"
    assert merge[0].evidence == {"ENSG1": ["AKAP2", "PALM2"]}
    assert len(dupl) == 1 and dupl[0].severity == "WARN"
    assert dupl[0].evidence["labels"] == ["2021-03-01"]
    # neither is escalated to the stacked-arm error
    assert not [x for x in a.findings if x.check == "primary-key-collision"]


def test_audit_flags_screens_identical_on_every_screen_defining_field():
    """SCHEMA's splitting rule: differences in assay/phenotype are readouts, not
    screens. Two screens agreeing on every cellular_system/intervention MUST differ in
    nothing the schema treats as screen-defining."""
    m = _audit_mod()
    s = schema.load(SCHEMA_MD)
    ids = ["s1", "s2"]
    screen = pd.DataFrame({"screen_id": ids})
    row = {f: "same" for f in s.block("cellular_system").must}
    cs = pd.DataFrame([{**row, "screen_id": i} for i in ids])
    row2 = {f: "same" for f in s.block("intervention").must}
    iv = pd.DataFrame([{**row2, "screen_id": i} for i in ids])
    a = m.Audit()
    m.check_screen_splitting(a, s, "study", _tabs(screen=screen, cs=cs, iv=iv))
    f = [x for x in a.findings if x.check == "possible-over-split"]
    assert len(f) == 1 and f[0].count == 2

    # differing on one screen-defining field is a legitimate split -> no finding
    cs2 = cs.copy()
    cs2.loc[1, s.block("cellular_system").must[0]] = "different"
    a2 = m.Audit()
    m.check_screen_splitting(a2, s, "study", _tabs(screen=screen, cs=cs2, iv=iv))
    assert not [x for x in a2.findings if x.check == "possible-over-split"]


def test_audit_catches_a_derived_count_that_disagrees_with_the_data():
    """An earlier run shipped screen_n_targets=18,928 against 18,930 real rows."""
    m = _audit_mod()
    screen = pd.DataFrame([{"screen_id": "s", "screen_curation_status": "curated",
                            "screen_n_targets": 5, "screen_n_phenotypes": 1}])
    eff = pd.DataFrame({"screen_id": ["s"] * 3, "readout": ["r"] * 3,
                        "target_id": ["A", "B", "C"]})
    pheno = pd.DataFrame([{"screen_id": "s", "readout": "r"}])
    a = m.Audit()
    m.check_derived_consistency(a, "study", _tabs(effect=eff, screen=screen, pheno=pheno))
    f = [x for x in a.findings if x.check == "derived-count-mismatch"]
    assert len(f) == 1 and f[0].evidence == {"claimed": 5, "actual": 3}


def test_declare_screens_warns_when_a_filter_selects_many_rows_per_target(tmp_path):
    """zhao2021 declared the whole sheet for each readout; the sheet stacked 4 arms per
    gene, so 78,160 rows covered 19,526 targets and all but one arm would be lost. The
    declaration step now says so, before any curation is paid for."""
    from curator import brain
    src = tmp_path / "t.csv"
    pd.DataFrame({"gene": ["A", "B"] * 4, "arm": ["w", "w", "x", "x", "y", "y", "z", "z"],
                  "lfc": range(8)}).to_csv(src, index=False)
    state = brain.State(sources_dir=tmp_path, manuscript_path=tmp_path / "m.md",
                        out_dir=tmp_path)
    state.files = [{"name": "t.csv", "path": str(src), "bytes": 1}]

    class _LLM:
        def count_tokens(self, text):
            return len(text) // 4

    execute = brain.build_tools(_LLM(), schema.load(SCHEMA_MD), state)
    out, err = execute("declare_screens", {
        "primary_file": "t.csv", "primary_sheet": None, "target_column": "gene",
        "screens": [{"screen_key": "s1", "title": "X", "rationale": "r",
                     "row_filter": {}}]})
    assert not err
    ro = json.loads(out)["row_counts"][0]["readouts"][0]
    w = ro["rows_per_target_WARNING"]
    assert w and w["rows_per_target"] == 4.0 and w["distinct_targets"] == 2
    assert "collide" in w["note"]

    # a filter that isolates one arm is clean -> no warning
    out2, _ = execute("declare_screens", {
        "primary_file": "t.csv", "primary_sheet": None, "target_column": "gene",
        "screens": [{"screen_key": "s1", "title": "X", "rationale": "r",
                     "row_filter": {"arm": "w"}}]})
    assert json.loads(out2)["row_counts"][0]["readouts"][0]["rows_per_target_WARNING"] is None


def _grain_decl(src, grain):
    return ({"primary_file": "g", "primary_path": str(src), "primary_sheet": None,
             "target_column": "gene",
             "screens": [{"screen_key": "s1", "title": "G", "rationale": "r",
                          "row_filter": {},
                          "readouts": [{"readout_key": "r1", "row_grain": grain,
                                        "effect_columns": {"effect_logfc": "lfc"}}]}]},
            {"s1": {"blocks": {"effect": {"fields": _EFFECT_TEXT,
                                          "column_mapping": _stat_maps()}},
                    "readouts": {}}},
            {"s1": {"target_id": {"A": "ENSG00000010610", "B": "ENSG00000175354"},
                    "canonical": {"A": "A", "B": "B"}}})


def test_repeated_per_target_collapses_guide_rows_to_one_row_per_target(tmp_path):
    """zhao2021's sheet has one row per guide carrying the gene-level statistic repeated
    on each. Kept as-is that is 4 identical rows on one primary key."""
    src = tmp_path / "g.csv"
    pd.DataFrame({"gene": ["A"] * 4 + ["B"] * 4, "guide": range(8),
                  "lfc": [1.5] * 4 + [-2.0] * 4, "p": [0.01] * 4 + [0.02] * 4,
                  "fdr": [0.05] * 4 + [0.06] * 4}).to_csv(src, index=False)
    decl, curated, res = _grain_decl(src, "repeated_per_target")
    out = db.build(schema=schema.load(SCHEMA_MD), declaration=decl, curated=curated,
                   resolutions=res, out_dir=tmp_path / "o")
    assert out["effect_rows"] == 2 and out["primary_key_violations"] == 0
    assert any("collapsed 8 guide rows to 2 target rows" in p for p in out["problems"])
    import duckdb
    con = duckdb.connect(out["database"])
    got = dict(con.execute("SELECT target_name, effect_logfc FROM effect").fetchall())
    con.close()
    assert got == {"A": 1.5, "B": -2.0}


def test_repeated_per_target_collapses_per_target_not_all_or_nothing(tmp_path):
    """A target whose values genuinely differ keeps all its rows; the others still
    collapse. All-or-nothing threw away 19,638 correctly-repeated genes to protect 2 —
    and in zhao2021 those 2 were Excel date corruptions merging two genes under one
    label, so the disagreement was in the label, not the measurement."""
    src = tmp_path / "g.csv"
    pd.DataFrame({"gene": ["A"] * 4 + ["B"] * 4, "guide": range(8),
                  "lfc": [1.5, 1.7, 1.2, 1.9] + [-2.0] * 4, "p": [0.01] * 4 + [0.02] * 4,
                  "fdr": [0.05] * 4 + [0.06] * 4}).to_csv(src, index=False)
    decl, curated, res = _grain_decl(src, "repeated_per_target")
    out = db.build(schema=schema.load(SCHEMA_MD), declaration=decl, curated=curated,
                   resolutions=res, out_dir=tmp_path / "o")
    # A varies -> its 4 rows survive; B is identical -> collapsed to 1
    assert out["effect_rows"] == 5
    assert any("left uncollapsed" in p for p in out["problems"])
    import duckdb
    con = duckdb.connect(out["database"])
    per = dict(con.execute(
        "SELECT target_name, count(*) FROM effect GROUP BY 1").fetchall())
    con.close()
    assert per == {"A": 4, "B": 1}


def test_the_default_grain_is_unchanged(tmp_path):
    src = tmp_path / "g.csv"
    pd.DataFrame({"gene": ["A", "B"], "lfc": [1.0, 2.0], "p": [0.01, 0.02],
                  "fdr": [0.05, 0.06]}).to_csv(src, index=False)
    decl, curated, res = _grain_decl(src, "one_row_per_target")
    out = db.build(schema=schema.load(SCHEMA_MD), declaration=decl, curated=curated,
                   resolutions=res, out_dir=tmp_path / "o")
    assert out["effect_rows"] == 2 and not any("collapsed" in p for p in out["problems"])


def test_a_readout_with_no_effect_mapping_is_unresolved_not_ok(tmp_path):
    """Two studies shipped 17,544 rows of bare gene names under `status: ok` because
    `column_mapping` was EMPTY. Validation only checked the mappings it was given, and
    being given none passed silently."""
    src = tmp_path / "t.csv"
    pd.DataFrame({"gene": ["A", "B"], "lfc": [1.0, 2.0]}).to_csv(src, index=False)
    decl = {"primary_file": "t", "primary_path": str(src), "primary_sheet": None,
            "target_column": "gene",
            "screens": [{"screen_key": "s1", "title": "T", "rationale": "r",
                         "row_filter": {}}]}
    curated = {"s1": {"blocks": {"effect": {"column_mapping": []}}, "readouts": {}}}
    res = {"s1": {"target_id": {"A": "ENSG00000010610", "B": "ENSG00000175354"},
                  "canonical": {"A": "A", "B": "B"}}}
    out = db.build(schema=schema.load(SCHEMA_MD), declaration=decl, curated=curated,
                   resolutions=res, out_dir=tmp_path / "o")
    assert out["status"] == "incomplete" and out["ok"] is False
    bad = out["unresolved_mappings"][0]
    assert bad["operation"] == "(none declared)" and bad["affected_rows"] == 2
    assert "no effect measurement was mapped" in bad["reason"]


def test_audit_flags_rows_carrying_no_measurement():
    m = _audit_mod()
    eff = pd.DataFrame({"screen_id": ["s"] * 4, "readout": ["r"] * 4,
                        "target_id": list("ABCD"),
                        "effect_logfc": [None] * 4, "effect_pvalue": [None] * 4,
                        "effect_fdr": [None] * 4, "effect_standard_error": [None] * 4})
    a = m.Audit()
    n = m.check_unmeasured_rows(a, "study", _tabs(effect=eff))
    assert n == 4
    f = [x for x in a.findings if x.check == "rows-without-any-measurement"]
    assert len(f) == 1 and f[0].severity == "ERROR"

    # a study that published only a fold change is NOT flagged
    ok = eff.copy(); ok["effect_logfc"] = [1.0, 2.0, 3.0, 4.0]
    a2 = m.Audit()
    assert m.check_unmeasured_rows(a2, "study", _tabs(effect=ok)) == 0


def test_one_cell_name_two_ontology_terms_is_an_error():
    """SCHEMA.md: "a given cellular_system_name MUST resolve to exactly one
    cellular_system_ontology_term_id". akana2026's four A375 screens produced CLO:0009058,
    CLO:0009348 and two blanks — two of them from the same evidence sentence."""
    m = _audit_mod()
    cs = pd.DataFrame([
        {"screen_id": "s1", "cellular_system_name": "A375",
         "cellular_system_ontology_term_id": "CLO:0009058"},
        {"screen_id": "s2", "cellular_system_name": "A375",
         "cellular_system_ontology_term_id": "CLO:0009348"},
        {"screen_id": "s3", "cellular_system_name": "A375",
         "cellular_system_ontology_term_id": None}])
    a = m.Audit()
    assert m.check_ontology_consistency(a, "study", _tabs(cs=cs)) == 1
    f = [x for x in a.findings if x.check == "ontology-term-divergence"]
    assert len(f) == 1 and f[0].severity == "ERROR"
    assert f[0].evidence["terms"] == ["CLO:0009058", "CLO:0009348"]
    assert f[0].evidence["blank"] == 1


def test_a_name_term_pair_used_consistently_is_not_flagged():
    m = _audit_mod()
    cs = pd.DataFrame([{"screen_id": f"s{i}", "cellular_system_name": "CD4+ T cells",
                        "cellular_system_ontology_term_id": "CL:0000624"} for i in range(4)])
    a = m.Audit()
    assert m.check_ontology_consistency(a, "study", _tabs(cs=cs)) == 0
    assert not a.findings


def test_a_partly_blank_term_is_a_warning_not_an_error():
    m = _audit_mod()
    cs = pd.DataFrame([
        {"screen_id": "s1", "cellular_system_name": "B16",
         "cellular_system_ontology_term_id": "CL:0000000"},
        {"screen_id": "s2", "cellular_system_name": "B16",
         "cellular_system_ontology_term_id": None}])
    a = m.Audit()
    assert m.check_ontology_consistency(a, "study", _tabs(cs=cs)) == 0
    f = [x for x in a.findings if x.check == "ontology-term-partly-blank"]
    assert len(f) == 1 and f[0].severity == "WARN"


def test_the_source_symbol_is_retained_when_annotation_merges_two_genes(tmp_path):
    """SCHEMA.md §target_name: record the canonical symbol, and "retain the source's
    spelling in the curation provenance". Without it, PALM2 and AKAP2 both become
    `PALM2AKAP2` and the two rows are indistinguishable despite carrying different
    measurements."""
    src = tmp_path / "t.csv"
    pd.DataFrame({"gene": ["PALM2", "AKAP2", "CD4"], "lfc": [0.36, -0.75, 1.0],
                  "p": [0.01, 0.02, 0.03], "fdr": [0.05, 0.06, 0.07]}).to_csv(src, index=False)
    decl = {"primary_file": "t", "primary_path": str(src), "primary_sheet": None,
            "target_column": "gene",
            "screens": [{"screen_key": "s1", "title": "T", "rationale": "r",
                         "row_filter": {}}]}
    curated = {"s1": {"blocks": {"effect": {"fields": _EFFECT_TEXT, "column_mapping": [
        {"schema_field": "effect_logfc", "source_column": "lfc"}] + _stat_maps()}},
        "readouts": {}}}
    res = {"s1": {"target_id": {"PALM2": "ENSG00000157654", "AKAP2": "ENSG00000157654",
                                "CD4": "ENSG00000010610"},
                  "canonical": {"PALM2": "PALM2AKAP2", "AKAP2": "PALM2AKAP2",
                                "CD4": "CD4"}}}
    out = db.build(schema=schema.load(SCHEMA_MD), declaration=decl, curated=curated,
                   resolutions=res, out_dir=tmp_path / "o")
    import duckdb
    con = duckdb.connect(out["database"])
    rows = con.execute("SELECT _source_target_label, target_name, effect_logfc "
                       "FROM effect ORDER BY _source_target_label").fetchall()
    con.close()
    assert rows == [("AKAP2", "PALM2AKAP2", -0.75), ("CD4", "CD4", 1.0),
                    ("PALM2", "PALM2AKAP2", 0.36)]
    assert any("reached by more than one source label" in p for p in out["problems"])
    assert out["primary_key_violations"] == 2      # still reported, now explicable


# -- combinatorial targets (SCHEMA.md 0.2.0 §scope-combinatorial) ------------------
def test_components_and_compose_keep_order_and_duplicates():
    """SCHEMA.md §target_id: the bar is "a separator, not a set operator"."""
    assert genes.components("ENSG1|ENSG2|ENSG3") == ["ENSG1", "ENSG2", "ENSG3"]
    assert genes.components("ENSG1") == ["ENSG1"]
    assert genes.components("") == []
    assert genes.compose(["ENSG2", "ENSG1", "ENSG1"]) == "ENSG2|ENSG1|ENSG1"
    # round trip is order- and multiplicity-preserving, or distinct constructs collide
    ids = ["ENSG1", "ENSG2", "ENSG1"]
    assert genes.components(genes.compose(ids)) == ids


def test_the_residue_sample_spans_it_rather_than_starting_it():
    """`genes.resolve` sorts its input, so a head slice of a combinatorial residue is one
    alphabetic neighbourhood and the model never sees the other label shapes."""
    from curator.agents import resolve as resolve_agent
    residue = sorted([f"A_{i:04d}" for i in range(5000)]
                     + [f"Natural: G{i}" for i in range(20)]
                     + [f"z_{i}" for i in range(20)])
    shown = resolve_agent._sample(residue, k=100)
    assert len(shown) == 100
    assert len(set(shown)) == 100                       # no label shown twice
    assert all(s in residue for s in shown)
    # both ends are shown, so a shape sorting after the bulk is reachable at all
    assert shown[0] == residue[0] and shown[-1] == residue[-1]
    assert shown[-1].startswith("z_")
    # the head slice, which this replaces, never leaves the first neighbourhood
    assert {s.split("_")[0] for s in residue[:100]} == {"A"}
    assert resolve_agent._sample(residue, k=100) == shown        # deterministic
    # a residue that fits is shown whole and in the order it arrived
    assert resolve_agent._sample(["b", "a"], k=100) == ["b", "a"]


def _combo_calls(labels, alias=None):
    """What the sub-agent returns for combination labels split on `_`."""
    alias = alias or {}
    return [{"label": l, "kind": "combination", "rationale": "r",
             "members": [alias.get(t, t) for t in l.split("_")]} for l in labels]


def test_a_combination_rule_is_learned_and_generalises_to_the_whole_residue():
    from curator.agents import resolve as resolve_agent
    shown = ["cJUN_ATF6B_BATF3", "MAFK_cFOS_ATF2", "BATF_MAFK_cJUN",
             "ATF3_JUND_cMAF", "cFOS_BATF_MAFG"]
    rule = resolve_agent._learn_tokens(
        _combo_calls(shown, {"cJUN": "JUN", "cFOS": "FOS", "cMAF": "MAF"}))
    assert rule["separator"] == "_"
    assert rule["agreement"] == 1.0                     # reproduces the answers it saw
    assert rule["tokens"]["cJUN"] == "JUN"              # the alias is learned, not guessed
    assert rule["tokens"]["BATF3"] == "BATF3"

    residue = shown + ["cJUN_MAFK_ATF2", "ATF2_MAFK_cJUN", "cJUN_MAFK_JDP2",
                       "Natural: ATF2", "CAR Only"]
    expanded = resolve_agent._generalise(rule, residue, set(shown))
    assert expanded["cJUN_MAFK_ATF2"] == ["JUN", "MAFK", "ATF2"]
    # order is identity: the same three genes in another arrangement is another target
    assert expanded["ATF2_MAFK_cJUN"] == ["ATF2", "MAFK", "JUN"]
    # what the rule cannot place is left in the residue for the next pass, not guessed:
    # JDP2 never appeared in a classification, so no token maps it
    assert "cJUN_MAFK_JDP2" not in expanded
    assert "Natural: ATF2" not in expanded and "CAR Only" not in expanded
    # and labels the model classified itself are not re-derived
    assert not set(expanded) & set(shown)


def test_a_token_without_a_majority_is_dropped_and_its_labels_left_alone():
    """The map is a vote, so one mis-ordered answer is outvoted; a genuinely split token
    is dropped, which leaves every label containing it in the residue."""
    from curator.agents import resolve as resolve_agent
    calls = _combo_calls(["A_B", "A_C", "A_D", "A_E"])
    calls += [{"label": "X_B", "kind": "combination", "members": ["P", "B"],
               "rationale": "r"},
              {"label": "X_C", "kind": "combination", "members": ["Q", "C"],
               "rationale": "r"}]
    rule = resolve_agent._learn_tokens(calls)
    assert rule["tokens"]["A"] == "A"
    assert "X" not in rule["tokens"]                    # P vs Q, no two-thirds majority
    assert sorted(rule["dropped_tokens"]["X"]) == ["P", "Q"]
    assert resolve_agent._expand("X_B", "_", rule["tokens"]) is None


def test_no_rule_is_learned_from_too_few_or_misaligned_answers():
    from curator.agents import resolve as resolve_agent
    assert resolve_agent._learn_tokens(_combo_calls(["A_B", "C_D"])) is None
    assert resolve_agent._learn_tokens([]) is None
    # members that do not line up with any separator's tokens
    misaligned = [{"label": f"L{i}", "kind": "combination", "members": ["P", "Q"],
                   "rationale": "r"} for i in range(8)]
    assert resolve_agent._learn_tokens(misaligned) is None


def test_a_rule_that_cannot_reproduce_its_own_evidence_is_not_applied():
    from curator.agents import resolve as resolve_agent
    rule = {"separator": "_", "tokens": {"A": "A", "B": "B"}, "agreement": 0.5}
    assert resolve_agent._generalise(rule, ["A_B"], set()) == {}
    assert resolve_agent._generalise(None, ["A_B"], set()) == {}


def _fake_service(monkeypatch, table):
    """`genes.resolve` answering from a fixed symbol -> id table."""
    def fake(syms, org, **kw):
        hit = {s: table[s] for s in syms if s in table}
        return genes.Resolution(organism=org, resolved=hit,
                                canonical={s: s for s in hit},
                                unresolved=[s for s in syms if s not in table])
    monkeypatch.setattr(genes, "resolve", fake)


def test_a_verified_combination_becomes_one_composite_target(monkeypatch):
    """SCHEMA.md §target_id: several genes on one construct are one target, identified by
    its components joined in the source's order."""
    from curator.agents import resolve as resolve_agent
    res = genes.Resolution(organism="NCBITaxon:9606", resolved={}, canonical={},
                           unresolved=["cJUN_ATF6B", "ATF6B_cJUN"])
    _fake_service(monkeypatch, {"JUN": "ENSG00000177606", "ATF6B": "ENSG00000124092"})
    tid, canon, report = resolve_agent.apply(res, {"labels": _combo_calls(
        ["cJUN_ATF6B", "ATF6B_cJUN"], {"cJUN": "JUN"}),
        "screen_verdict": "curatable", "verdict_reason": ""}, "NCBITaxon:9606")
    assert tid["cJUN_ATF6B"] == "ENSG00000177606|ENSG00000124092"
    assert canon["cJUN_ATF6B"] == "JUN|ATF6B"
    # the reversed construct is a DIFFERENT target, not the same one sorted
    assert tid["ATF6B_cJUN"] == "ENSG00000124092|ENSG00000177606"
    assert tid["cJUN_ATF6B"] != tid["ATF6B_cJUN"]
    assert report["combinations_accepted"] == 2
    assert report["aliases_accepted"] == 0


def test_a_combination_with_an_unresolvable_member_is_rejected_whole(monkeypatch):
    """Dropping the member that did not resolve would curate a two-gene construct as a
    one-gene target — a wrong record, not a missing one."""
    from curator.agents import resolve as resolve_agent
    res = genes.Resolution(organism="NCBITaxon:9606", resolved={}, canonical={},
                           unresolved=["JUN_NOTAGENE"])
    _fake_service(monkeypatch, {"JUN": "ENSG00000177606"})
    tid, _canon, report = resolve_agent.apply(res, {"labels": _combo_calls(
        ["JUN_NOTAGENE"]), "screen_verdict": "curatable", "verdict_reason": ""},
        "NCBITaxon:9606")
    assert "JUN_NOTAGENE" not in tid
    assert report["proposals_rejected_n"] == 1
    assert "NOTAGENE" in report["proposals_rejected"]["JUN_NOTAGENE"]


def test_target_type_is_read_off_the_identifier(tmp_path):
    """SCHEMA.md §target_type: combination exactly when target_id carries more than
    one component, gene exactly when it carries one — "the two MUST NOT disagree"."""
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    res["s1"]["target_id"]["B"] = "ENSG00000000002|ENSG00000000003"
    res["s1"]["canonical"]["B"] = "B|C"
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["non_ensembl_target_ids"] == 0
    import duckdb
    con = duckdb.connect(str(out["database"]))
    rows = dict(con.execute("select target_id, target_type from target").fetchall())
    con.close()
    assert rows["ENSG00000000001"] == "gene"
    assert rows["ENSG00000000002|ENSG00000000003"] == "combination"


def test_a_bare_symbol_hiding_in_a_composite_is_reported(tmp_path):
    """Checking only the whole string's prefix would pass `ENSG...|BATF3`, which is the
    bare symbol SCHEMA.md §target_id forbids, wearing a combination as cover."""
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    res["s1"]["target_id"]["B"] = "ENSG00000000002|BATF3"
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["non_ensembl_target_ids"] == 1
    assert any("not Ensembl identifiers" in p for p in out["problems"])


def test_the_schema_admits_a_combination_target():
    s = schema.load(SCHEMA_MD)
    section = s.block("target").sections["target_type"]
    assert '`"combination"`' in section
    assert genes.COMBINATION_TYPE == "combination"
    # and the scope section no longer excludes them outright
    assert "MUST NOT be curated as single targets" not in s.text


class _FakeResolveLLM:
    """Replays one scripted submission per `run_tools` call, recording the sample size
    each pass was given."""
    def __init__(self, replies):
        self.replies, self.shown = list(replies), []

    def run_tools(self, *, user, execute, **kw):
        body = user.split("=== LABELS THAT DID NOT RESOLVE", 1)[1]
        self.shown.append(body.count('\n  "') + body.count('\n "'))
        reply = self.replies.pop(0)
        if reply is not None:
            execute("submit_resolution", reply)
        class _Out:
            stop = "max_tokens" if reply is None else "end_turn"
            error = None
        return _Out()


def test_a_pass_that_submits_nothing_is_retried_on_a_shorter_listing():
    """The measured failure: the sub-agent answered per label, spent `max_tokens`
    restating the pattern and never called `submit_resolution`. Ending the loop there
    left the whole residue unresolved and cost a pass for nothing."""
    from curator.agents import resolve as resolve_agent
    residue = sorted(f"A{i}_B{i}" for i in range(600))
    good = {"labels": _combo_calls([l for l in residue[:8]]),
            "screen_verdict": "curatable", "verdict_reason": ""}
    llm = _FakeResolveLLM([None, good, None])
    out = resolve_agent.run(llm, organism="NCBITaxon:9606", residue=residue,
                            ambiguous={}, resolved_examples=[], screen={},
                            n_resolved=0)
    assert out["_passes"][0]["classified"] == 0          # truncated, submitted nothing
    assert out["_passes"][0]["stop"] == "max_tokens"
    assert len(out["_passes"]) > 1                       # retried, did not give up
    assert llm.shown[1] < llm.shown[0]                   # on a shorter listing
    assert out["_passes"][1]["classified"] == 8          # and the retry got an answer


def test_the_loop_stops_when_a_shorter_listing_would_not_help():
    from curator.agents import resolve as resolve_agent
    llm = _FakeResolveLLM([None, None, None])
    out = resolve_agent.run(llm, organism="NCBITaxon:9606", residue=["A_B", "C_D"],
                            ambiguous={}, resolved_examples=[], screen={}, n_resolved=0)
    assert len(out["_passes"]) == 1                      # 2 labels; halving buys nothing
    assert out["_unclassified"] == 2


def test_provenance_check_is_exhaustive_and_catches_a_misaligned_value(tmp_path):
    """Every emitted value must sit in its OWN target's source row. Swapping two genes'
    values (a join/alignment bug) is caught even though both numbers exist in the file."""
    import duckdb
    from curator import verify
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["provenance_check"]["checked"] == 6      # 2 targets x (logfc, p-value, FDR)
    assert out["provenance_check"]["mismatched"] == 0
    con = duckdb.connect(str(tmp_path / "b" / "screens.duckdb"), read_only=True)
    eff = con.execute("SELECT * FROM effect").fetchdf()
    sid = con.execute("SELECT screen_id FROM screen").fetchone()[0]
    eff["effect_logfc"] = eff["effect_logfc"].astype(float).iloc[::-1].to_numpy()  # swap A<->B
    chk = verify.verify_effects(declaration=decl, curated=curated, effect=eff,
                                screen_ids={"s1": sid})
    assert chk["checked"] == 6 and chk["mismatched"] == 2


def test_query_table_cannot_read_files_outside_the_sheet(tmp_path):
    """The SQL is model-written and the paper is untrusted text, so `query_table` must not be
    a way to read other local files (an API key file, the benchmark's answer key)."""
    sheet = tmp_path / "t.csv"
    sheet.write_text("gene,lfc\nA,1.0\nB,2.0\n")
    secret = tmp_path / "secret.txt"
    secret.write_text("not for the model")
    ok = sources.query_table(sheet, None, "SELECT count(*) AS n FROM t")
    assert "error" not in ok and ok["result_rows"] == 1
    for sql in (f"SELECT content FROM read_text('{secret}')",
                f"SELECT * FROM read_csv_auto('{sheet}')",
                f"SELECT * FROM '{sheet}'"):
        out = sources.query_table(sheet, None, sql)
        assert "error" in out and "not for the model" not in json.dumps(out), sql
