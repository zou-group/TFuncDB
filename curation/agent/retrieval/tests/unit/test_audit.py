"""Stage D curation audit — reconcile the noisy gap list against the human-facing curated tree."""

from __future__ import annotations

import os
from types import SimpleNamespace

from retrieval_agent.assets.curate import build_curated_tree
from retrieval_agent.assets.llm.audit import (
    _entries_from_rows, _obj_key, apply_audit, reconcile_deterministic)


def _gap(label=None, atype=None, sev="medium"):
    return SimpleNamespace(missing_label=label, missing_asset_type=atype, severity=sev,
                           detail=f"expected '{label or atype}' was not retrieved")


def _asset(path, atype, label=None, size=None):
    return SimpleNamespace(local_path=str(path), asset_type=atype, label=label, title=None,
                           url=None, size_bytes=size, source="x")


def _study():
    return SimpleNamespace(study_id="study_x", title="A screen", doi="10.1/x")


def _mkfile(d, name, data=b"x"):
    p = d / name
    p.write_bytes(data)
    return p


def test_obj_key_folds_panels_prefixes_and_bundles():
    # source-data / extended-data / panel-letter variants all map to one object key.
    assert _obj_key("Source Data Extended Data Fig. 10")[0] == (True, "fig", 10)
    assert _obj_key("extdatafigs10a")[0] == (True, "fig", 10)
    assert _obj_key("Extended Data Fig 10")[0] == (True, "fig", 10)
    assert _obj_key("Source Data Fig. 2")[0] == (False, "fig", 2)
    assert _obj_key("Supplementary Table 4")[0] == (False, "table", 4)
    assert _obj_key("Supplementary Tables")[1] == "table"      # plural workbook = a bundle
    assert _obj_key("Reporting Summary")[0] is None            # not a fig/table object


def test_reconcile_collapses_subpanels_and_table_bundle():
    entries = [
        {"label": "Source Data Extended Data Fig. 1", "file": "m8.xlsx"},
        {"label": "Supplementary Tables", "file": "m3.zip"},
    ]
    gaps = [_gap("extdatafigs1a"), _gap("extdatafigs1k"),   # panels of ext-data fig 1 -> covered
            _gap("tables5"),                                 # covered by the Tables workbook
            _gap("suppdata3")]                               # genuinely uncovered
    present, residual = reconcile_deterministic(gaps, entries)
    assert {g.missing_label for g in present} == {"extdatafigs1a", "extdatafigs1k", "tables5"}
    assert [g.missing_label for g in residual] == ["suppdata3"]


def test_asset_type_gap_is_not_collapsed():
    # A missing-article gap (no label) must survive reconciliation as a real gap.
    present, residual = reconcile_deterministic([_gap(atype="article")], [])
    assert not present and len(residual) == 1


def test_apply_audit_renames_moves_and_collapses(tmp_path):
    root = tmp_path
    (root / "2_supplemental_materials").mkdir(parents=True)
    (root / "6_additional_data").mkdir(parents=True)
    f1 = _mkfile(root / "2_supplemental_materials", "Supplementary file 4 (m4).xlsx")
    f2 = _mkfile(root / "6_additional_data", "GSE1_RAW (g).tar")
    rows = {
        "2_supplemental_materials": [{"curated_name": f1.name, "file": "m4.xlsx",
                                      "label": "Supplementary file 4", "asset_type": "source_data"}],
        "6_additional_data": [{"curated_name": f2.name, "file": "GSE1_RAW.tar",
                               "label": "GEO GSE1 raw archive", "asset_type": "supplement"}],
        "3_data": [],
    }
    entries = _entries_from_rows(rows, root)
    result = SimpleNamespace(items=[
        SimpleNamespace(gap_label="tables4", verdict="misnamed", matched_file=f1.name,
                        correct_label="Supplementary Table 4", correct_category="", rationale=""),
        SimpleNamespace(gap_label="GSE1", verdict="misplaced", matched_file=f2.name,
                        correct_label="", correct_category="3_data", rationale=""),
    ])
    present, renamed, moved, missing = apply_audit(result, entries, rows, root)

    # misnamed -> renamed to the journal label, extension still at the end, old name gone.
    assert (root / "2_supplemental_materials" / "Supplementary Table 4 (m4).xlsx").exists()
    assert not f1.exists()
    # misplaced -> moved into 3_data, rows updated.
    assert (root / "3_data" / "GSE1_RAW (g).tar").exists() and not f2.exists()
    assert rows["6_additional_data"] == [] and len(rows["3_data"]) == 1
    assert len(renamed) == 1 and len(moved) == 1 and not missing


def test_apply_audit_ungrounded_match_is_kept_missing(tmp_path):
    rows = {"2_supplemental_materials": []}
    result = SimpleNamespace(items=[
        SimpleNamespace(gap_label="tableS9", verdict="present", matched_file="nope.xlsx",
                        correct_label="", correct_category="", rationale="")])
    present, renamed, moved, missing = apply_audit(result, _entries_from_rows(rows, tmp_path),
                                                   rows, tmp_path)
    assert not present and "tableS9" in missing      # cannot vouch -> stays missing


def test_build_curated_tree_audit_collapses_false_gaps_offline(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    sd1 = _mkfile(raw, "41586_2023_6733_MOESM8_ESM.xlsx")
    tabs = _mkfile(raw, "41586_2023_6733_MOESM3_ESM.zip")
    manifest = SimpleNamespace(
        status="partial",
        assets=[_asset(sd1, "source_data", label="Source Data Extended Data Fig. 1", size=10),
                _asset(tabs, "supplement", label="Supplementary Tables", size=20)],
        gaps=[_gap("extdatafigs1a"), _gap("extdatafigs1b"), _gap("tables7"), _gap("suppdata9")],
        full_text={},
    )
    out = tmp_path / "curated" / "study_x"
    ptr = build_curated_tree(_study(), manifest, [], snippet_dir=tmp_path, out_dir=out,
                             link_mode="copy", audit=True)
    assert ptr["audit"]["n_input_gaps"] == 4 and ptr["audit"]["n_real_gaps"] == 1
    assert (out / "AUDIT.md").exists()
    idx = (out / "INDEX.md").read_text(encoding="utf-8")
    assert "1 genuinely missing" in idx
    assert "Missing / gaps (1)" in idx           # only the genuinely-uncovered item remains
