"""Regression tests for defects fixed before the public release.

Each test states the failure it guards against: a run that reported success without having
built anything, rows dropped from a table without a word, and a scoring routine that counted
one judged field twice.
"""
import json
import types

import pandas as pd
import pytest

from curator import cli, db, evaluate, schema, sources
from tests.test_curator import SCHEMA_MD, _mini


# =================================================================================
# exit code
# =================================================================================
def test_exit_code_is_zero_only_for_a_finished_run_with_a_database(capsys):
    built = {"status": "ok", "provenance_check": {"checked": 6, "mismatched": 0}}
    assert cli._exit_code(built, ok=True) == 0
    assert cli._exit_code(built, ok=False) == 1                  # stopped without finishing

    # finished, screens declared, nothing built: this used to exit 0
    assert cli._exit_code({}, ok=True, n_screens=2) == 1
    assert "NO DATABASE" in capsys.readouterr().err
    # a study with no screen in scope has nothing to build, and that is a real outcome
    assert cli._exit_code({}, ok=True, n_screens=0) == 0


def test_exit_code_reports_an_unexecutable_mapping_and_a_failed_provenance_check(capsys):
    incomplete = {"status": "incomplete", "unresolved_mappings": [{}], "affected_rows_total": 3,
                  "error": "ERROR: Unresolved mapping"}
    assert cli._exit_code(incomplete, ok=True) == 2
    assert "BUILD INCOMPLETE" in capsys.readouterr().err

    mismatched = {"status": "ok", "provenance_check": {"checked": 6, "mismatched": 2}}
    assert cli._exit_code(mismatched, ok=True) == 4
    assert "PROVENANCE CHECK FAILED" in capsys.readouterr().err
    crashed = {"status": "ok", "provenance_check": {"error": "KeyError: 'x'"}}
    assert cli._exit_code(crashed, ok=True) == 4


def test_key_collisions_are_announced_but_do_not_fail_the_run(capsys):
    """Two source labels that annotation merges into one gene collide on the primary key.
    That is a property of the source, so the code stays 0, but it is never passed over."""
    built = {"status": "ok", "provenance_check": {"checked": 6, "mismatched": 0},
             "primary_key_violations": 4, "non_ensembl_target_ids": 0}
    assert cli._exit_code(built, ok=True) == 0
    err = capsys.readouterr().err
    assert "finished with warnings" in err and "4 effect row(s) share" in err


def test_finish_refuses_a_run_that_declared_screens_but_built_nothing(tmp_path):
    from curator import brain
    s = schema.load(SCHEMA_MD)
    state = brain.State(sources_dir=tmp_path, manuscript_path=tmp_path / "m.md", out_dir=tmp_path)
    execute = brain.build_tools(object(), s, state)

    out, _ = execute("finish", {"summary": "done"})              # nothing declared at all
    assert "no screens have been declared" in json.loads(out)["refused"]

    state.declaration = {"screens": [{"screen_key": "s1"}]}      # declared, never built
    out, _ = execute("finish", {"summary": "done"})
    assert "no database has been built" in json.loads(out)["refused"]
    assert state.finished is False

    state.declaration = {"screens": [], "note": "the study contains no screen in scope"}
    out, _ = execute("finish", {"summary": "no screen in scope"})
    assert json.loads(out)["done"] is True and state.finished is True


# =================================================================================
# malformed rows of a delimited file
# =================================================================================
def test_rows_left_out_of_a_delimited_file_are_counted_and_reported(tmp_path):
    src = tmp_path / "t.csv"
    src.write_text("gene,lfc\nA,1.0\nB,2.0,EXTRA\nC,3.0\n")        # row B has one field too many
    assert len(sources._read(src)) == 2
    assert sources.skipped_rows(src) == 1

    index = sources.sheet_index(src)[0]
    assert index["n_rows"] == 2 and index["malformed_rows_skipped"] == 1
    assert "left out" in index["warning"]
    structure = sources.table_structure(src)
    assert structure["malformed_rows_skipped"] == 1

    clean = tmp_path / "clean.csv"
    clean.write_text("gene,lfc\nA,1.0\nB,2.0\n")
    assert sources.skipped_rows(clean) == 0
    assert "malformed_rows_skipped" not in sources.sheet_index(clean)[0]
    assert "malformed_rows_skipped" not in sources.table_structure(clean)


def test_the_build_names_a_table_that_lost_rows(tmp_path):
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    table = decl["primary_path"]
    with open(table, "a") as fh:
        fh.write("Z,x,9.0,0.5,0.5,one-field-too-many\n")
    sources._FRAMES.clear()
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["effect_rows"] == 2
    assert any("left out when the file was read" in p for p in out["problems"])


# =================================================================================
# curator evaluate
# =================================================================================
class _Judge:
    """Stands in for `curator.llm.LLM`. Answers only the pairs it is told to."""
    calls: list = []
    fail = False

    def __init__(self, *_a, **_k):
        self.usage = types.SimpleNamespace(summary=lambda: {"usd": 0.0})

    def structured(self, *, user, **_k):
        if _Judge.fail:
            raise RuntimeError("judge unavailable")
        asked = json.loads(user)
        _Judge.calls.append([a["field"] for a in asked])
        return {"verdicts": [{"field": a["field"], "verdict": "equivalent", "note": ""}
                             for a in asked]}


def _two_readouts(tmp_path, monkeypatch):
    """One screen with two readouts. Readout r1 matches its reference exactly; r2 differs
    from its reference in `assay_stimulation` only."""
    common = {"cellular_system_name": "primary human CD4+ T cell",
              "intervention_mode": "CRISPRi"}
    extracted = [
        {**common, "_screen_key": "s1", "_readout": "r1", "_column_mapped": [],
         "phenotype_name": "IL-2 protein expression", "assay_stimulation": "anti-CD3/CD28"},
        {**common, "_screen_key": "s1", "_readout": "r2", "_column_mapped": [],
         "phenotype_name": "IFN-gamma protein expression",
         "assay_stimulation": "anti-CD3/CD28 antibodies"},
    ]
    truth = pd.DataFrame([
        {**common, "screen_id": "s1", "phenotype_name": "IL-2 protein expression",
         "assay_stimulation": "anti-CD3/CD28"},
        {**common, "screen_id": "s1", "phenotype_name": "IFN-gamma protein expression",
         "assay_stimulation": "anti-CD3/CD28 beads, 1:1"},
    ])
    path = tmp_path / "truth.tsv"
    truth.to_csv(path, sep="\t", index=False)
    monkeypatch.setattr(evaluate, "_extracted_screens", lambda _run: extracted)
    import curator.llm
    monkeypatch.setattr(curator.llm, "LLM", _Judge)
    _Judge.calls, _Judge.fail = [], False
    return path


def test_a_judge_verdict_is_applied_to_its_own_readout_and_counted_once(tmp_path, monkeypatch):
    truth = _two_readouts(tmp_path, monkeypatch)
    out = evaluate.run(schema=schema.load(SCHEMA_MD), truth_path=truth, run_dir=tmp_path)
    summary = out["summary"]
    assert _Judge.calls == [["assay_stimulation"]]               # only r2's mismatch was judged
    tally = summary["accuracy_all"]
    assert tally["semantic_correct"] <= tally["scored_fields"]
    assert tally["semantic_accuracy"] == 1.0                     # was 1.125 on this shape
    assert tally["strict_correct"] == tally["scored_fields"] - 1
    detail = json.loads((tmp_path / "evaluation.json").read_text())["detail"]
    judged = [(r["readout"], r["field"]) for r in detail if r.get("semantic")]
    assert judged == [("r2", "assay_stimulation")]
    # both sides are counted in readout records
    assert summary["screens"]["extracted"] == 2 == summary["screens"]["ground_truth"]
    assert summary["screens"]["count_correct"] and summary["screens"]["extracted_distinct_screens"] == 1


def test_a_judge_failure_is_recorded_and_the_report_is_still_written(tmp_path, monkeypatch):
    truth = _two_readouts(tmp_path, monkeypatch)
    _Judge.fail = True
    out = evaluate.run(schema=schema.load(SCHEMA_MD), truth_path=truth, run_dir=tmp_path)
    summary = out["summary"]
    assert [e["fields_not_judged"] for e in summary["judge_errors"]] == [["assay_stimulation"]]
    assert "judge unavailable" in summary["judge_errors"][0]["error"]
    assert summary["accuracy_must_only"]["scored_fields"] > 0     # the tally still ran
    assert summary["accuracy_all"]["semantic_correct"] == summary["accuracy_all"]["strict_correct"]


# =================================================================================
# file references
# =================================================================================
def test_an_exact_file_name_wins_over_a_longer_name_with_the_same_ending():
    from curator import brain
    state = types.SimpleNamespace(files=[
        {"name": "Supplementary_TableS1.xlsx", "path": "/x/Supplementary_TableS1.xlsx"},
        {"name": "TableS1.xlsx", "path": "/x/TableS1.xlsx"}])
    assert brain._resolve(state, "TableS1.xlsx") == "/x/TableS1.xlsx"
    assert brain._resolve(state, "Supplementary_TableS1.xlsx") == "/x/Supplementary_TableS1.xlsx"
    assert brain._resolve(state, "S1.xlsx") == "/x/Supplementary_TableS1.xlsx"   # suffix still works
    assert brain._resolve(state, "absent.xlsx") is None


def test_a_sheet_that_is_not_in_the_workbook_is_named_in_the_error(tmp_path):
    from curator import mappings
    book = tmp_path / "w.xlsx"
    pd.DataFrame({"gene": ["A"], "p": [0.1]}).to_excel(book, sheet_name="stats", index=False)
    frames = mappings.Frames()
    assert frames.sheet_names(str(book)) == ["stats"]             # was always []
    flat = tmp_path / "t.csv"
    flat.write_text("gene,p\nA,0.1\n")
    assert frames.sheet_names(str(flat)) == []                    # one unnamed table


def test_a_withheld_screen_does_not_also_say_its_rows_were_kept(tmp_path):
    """A screen with no p-value on any target is recorded without effect rows. The note
    about unresolved targets that 'are KEPT' is then untrue and must not be reported."""
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    del res["s1"]["target_id"]["B"]                              # B has no Ensembl identifier
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "kept")
    assert out["effect_rows"] == 2
    assert any("are KEPT with an empty target_id" in p for p in out["problems"])

    effect = curated["s1"]["blocks"]["effect"]
    effect["column_mapping"] = [m for m in effect["column_mapping"]
                                if m["schema_field"] != "effect_pvalue"]
    sources._FRAMES.clear()
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "withheld")
    assert out["effect_rows"] == 0
    assert any("withheld 2 effect row(s)" in p for p in out["problems"])
    assert not any("are KEPT" in p for p in out["problems"])


def test_the_audit_does_not_call_an_unresolved_target_another_species(tmp_path):
    """Rows kept with an empty target_id were reported as carrying another species'
    identifier. They are unresolved targets; only a filled identifier can be the wrong species."""
    from tests.test_curator import _audit_mod, _tabs
    m = _audit_mod()
    cs = pd.DataFrame({"screen_id": ["s1"], "organism_ontology_term_id": ["NCBITaxon:9606"]})
    effect = pd.DataFrame({"screen_id": ["s1"] * 3,
                           "target_id": ["ENSG00000000001", None, ""]})
    a = m.Audit()
    m.check_identifiers(a, schema.load(SCHEMA_MD), "study", _tabs(effect=effect, cs=cs))
    assert [(f.severity, f.check, f.count) for f in a.findings] == [("INFO", "target-id-unresolved", 2)]

    effect.loc[1, "target_id"] = "ENSMUSG00000000001"            # a mouse identifier in a human screen
    a = m.Audit()
    m.check_identifiers(a, schema.load(SCHEMA_MD), "study", _tabs(effect=effect, cs=cs))
    found = {f.check: (f.severity, f.count) for f in a.findings}
    assert found == {"target-id-unresolved": ("INFO", 1), "organism-prefix-mismatch": ("ERROR", 1)}
