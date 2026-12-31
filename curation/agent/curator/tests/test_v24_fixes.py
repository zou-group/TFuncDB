"""v2.4 fixes for the re-declaration loops: sheet override without file, blank padding
rows, zero_policy sides, blank join keys."""
import json

import pandas as pd

from curator import db, mappings


def test_sheet_override_without_file_is_honoured():
    decl = {"primary_path": "/x/book.xlsx", "primary_sheet": "A", "target_column": "g"}
    screen = {"screen_key": "s", "row_filter": {"arm": "1"},
              "readouts": [{"readout_key": "r1"}, {"readout_key": "r2", "sheet": "B"}]}
    a = db.source_of(decl, screen, screen["readouts"][0])
    b = db.source_of(decl, screen, screen["readouts"][1])
    assert (a["path"], a["sheet"]) == ("/x/book.xlsx", "A") and a["row_filter"] == {"arm": "1"}
    assert (b["path"], b["sheet"]) == ("/x/book.xlsx", "B")
    assert b["row_filter"] == {}            # a different sheet does not inherit the filter
    screen2 = {"screen_key": "s2", "sheet": "C", "row_filter": {}}
    assert db.source_of(decl, screen2)["sheet"] == "C"


def test_mask_drops_blank_target_labels():
    df = pd.DataFrame({"g": ["A", "B", None, "", "  ", "nan"], "v": range(6)})
    assert int(db.mask(df, {}, "g").sum()) == 2
    assert int(db.mask(df, {}).sum()) == 6  # without a target column nothing changes


def test_zero_policy_sides_and_blank_join_keys():
    sel = pd.DataFrame({"g": ["A", "B", "C"], "d": [-1.0, 0.0, 2.0],
                        "n": [0.1, 0.2, 0.3], "p": [0.7, 0.8, 0.9]})
    lab = sel["g"]
    m = mappings.normalise({"schema_field": "effect_pvalue", "value": {
        "operation": "choose_by_sign", "direction_column": "d", "negative_column": "n",
        "positive_column": "p", "zero_policy": "positive"}})
    v, rep = mappings.resolve(m, sel=sel, label=lab, frames=mappings.Frames(),
                              screen_key="s", readout_key="r")
    assert rep.resolved and list(v) == [0.1, 0.8, 0.9]


def test_v3_data_less_screen_builds_as_identified_not_curated(tmp_path):
    from curator import schema
    from tests.test_curator import _mini, SCHEMA_MD
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    decl["screens"].append({"screen_key": "s2", "title": "arm without data",
                            "rationale": "r", "row_filter": {}, "data": "none",
                            "not_curated_reason": "only per-donor values are published",
                            "readouts": [{"readout_key": "fit"}]})
    curated["s2"] = {"blocks": {"screen": curated["s1"]["blocks"]["screen"]},
                     "readouts": {"fit": {}}}
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    assert out["effect_rows"] == 2                      # only s1 contributes rows
    nc = {x["screen_key"]: x["reason"] for x in out["screens_not_curated"]}
    assert "s2" in nc and "per-donor" in nc["s2"]


def test_v3_inventory_coverage():
    from curator.brain import _inventory_coverage
    inv = {"items": [{"inventory_id": "a", "in_scope": True},
                     {"inventory_id": "b", "in_scope": True},
                     {"inventory_id": "c", "in_scope": True},
                     {"inventory_id": "d", "in_scope": False}]}
    # `a` is a single-readout screen (no `readouts` list), so its own tag counts; `b` is claimed
    # by a readout of another screen.
    decl = {"screens": [{"screen_key": "s1", "inventory_ids": ["a"]},
                        {"screen_key": "s2",
                         "readouts": [{"readout_key": "r", "inventory_ids": ["b"]}]}],
            "excluded_inventory": [{"inventory_id": "c", "category": "duplicate",
                                    "reason": "duplicate of a"}]}
    cov = _inventory_coverage(decl, inv)
    assert cov["covered"] == 2 and cov["excluded_with_reason"] == 1
    assert cov["uncovered_in_scope"] == []
    decl["excluded_inventory"] = []
    assert [i["inventory_id"] for i in _inventory_coverage(decl, inv)["uncovered_in_scope"]] == ["c"]


def test_exclusion_must_be_a_scope_reason():
    """An in-scope item excluded for missing / partial numbers is NOT covered.

    Regression for goodman: 14 in-scope arms were excluded with free-text reasons like "not
    declared because the per-domain table provides log2 fold changes but no p-value", and the
    old gate accepted any non-empty reason.
    """
    from curator.brain import _inventory_coverage
    inv = {"items": [{"inventory_id": "a", "in_scope": True},
                     {"inventory_id": "b", "in_scope": True}]}
    decl = {"screens": [], "excluded_inventory": [
        {"inventory_id": "a", "category": "molecular_profiling", "reason": "Perturb-seq readout"},
        {"inventory_id": "b", "reason": "table lacks a p-value"}]}            # no category
    cov = _inventory_coverage(decl, inv)
    assert cov["excluded_with_reason"] == 1
    assert [i["inventory_id"] for i in cov["uncovered_in_scope"]] == ["b"]
    assert [r["inventory_id"] for r in cov["rejected_exclusions"]] == ["b"]
    decl["excluded_inventory"][1]["category"] = "no_curatable_data"         # not a scope reason
    assert [i["inventory_id"] for i in _inventory_coverage(decl, inv)["uncovered_in_scope"]] == ["b"]


def test_screen_level_tag_does_not_cover_a_readout():
    """In a screen that declares readouts, a screen-level inventory tag is not coverage.

    Regression for goodman v9: all nine arms were tagged onto the screen, readouts were declared
    only for relative expansion, and the gate passed with CTV/IL-2/IFN-gamma/CD69 unrepresented.
    """
    from curator.brain import _inventory_coverage
    inv = {"items": [{"inventory_id": "exp", "in_scope": True},
                     {"inventory_id": "cd69", "in_scope": True}]}
    decl = {"screens": [{"screen_key": "s", "inventory_ids": ["exp", "cd69"],
                         "readouts": [{"readout_key": "expansion", "inventory_ids": ["exp"]}]}]}
    cov = _inventory_coverage(decl, inv)
    assert [i["inventory_id"] for i in cov["uncovered_in_scope"]] == ["cd69"]
    decl["screens"][0]["readouts"].append({"readout_key": "cd69", "data": "none",
                                           "inventory_ids": ["cd69"]})
    assert _inventory_coverage(decl, inv)["uncovered_in_scope"] == []


def test_readout_effect_text_overrides_screen_block(tmp_path):
    """A readout-level `effect` block states that readout's own control and test.

    Regression for the 11-study run: one screen-level sentence ("readout-specific: X uses the
    acute arm, Y uses the input ...") was stamped on every readout and scored vacuous.
    """
    import duckdb
    from curator import schema
    from tests.test_curator import _mini, SCHEMA_MD
    s = schema.load(SCHEMA_MD)
    decl, curated, res = _mini(tmp_path)
    decl["screens"][0]["row_filter"] = {}
    decl["screens"][0]["readouts"] = [{"readout_key": "r1", "row_filter": {"Arm": "x"}},
                                      {"readout_key": "r2", "row_filter": {"Arm": "y"}}]
    f = lambda k, v: {"field": k, "value": v, "evidence_quote": "", "source": "m",
                      "confidence": 1.0}
    curated["s1"]["blocks"]["effect"]["fields"] = [
        f("effect_control_definition", "screen-level text"), f("effect_statistical_test", "MAGeCK")]
    curated["s1"]["readouts"]["r2"] = {
        "phenotype": curated["s1"]["readouts"]["r1"]["phenotype"],
        "effect": {"fields": [f("effect_control_definition", "input before transfer")],
                   "column_mapping": [], "must_field_report": []}}
    out = db.build(schema=s, declaration=decl, curated=curated, resolutions=res,
                   out_dir=tmp_path / "b")
    con = duckdb.connect(out["database"], read_only=True)
    got = dict(con.execute("SELECT readout, any_value(effect_control_definition) "
                           "FROM effect GROUP BY 1").fetchall())
    tests = {r for (r,) in con.execute("SELECT DISTINCT effect_statistical_test FROM effect")
             .fetchall()}
    assert got == {"r1": "screen-level text", "r2": "input before transfer"}
    assert tests == {"MAGeCK"}                    # unset at readout level -> screen fallback


def test_readout_effect_block_is_not_a_must_gap():
    from curator import brain
    assert "effect" in brain.READOUT_EFFECT and "effect" in brain.SCREEN_BLOCKS


def test_figure_only_result_cannot_be_excluded_as_no_library_wide_result():
    """An item whose per-target results the inventory located in a FIGURE is a readout.

    Regression for schmidt: fig. S5 C-D is a per-gene scatter of plasmid-pool-to-unsorted log2
    fold change (the whole library), and the run excluded both dropout screens as
    `no_library_wide_result` because no supplementary table holds them — dropping 2 of the
    study's 9 reference records.
    """
    from curator.brain import _inventory_coverage
    inv = {"items": [
        {"inventory_id": "a", "in_scope": True, "where_results_are": "fig. S5, C and D"},
        {"inventory_id": "b", "in_scope": True, "where_results_are": "not published"}]}
    decl = {"screens": [], "excluded_inventory": [
        {"inventory_id": "a", "category": "no_library_wide_result", "reason": "no table"},
        {"inventory_id": "b", "category": "no_library_wide_result", "reason": "no table"}]}
    cov = _inventory_coverage(decl, inv)
    assert [r["inventory_id"] for r in cov["rejected_exclusions"]] == ["a"]
    assert cov["rejected_exclusions"][0]["contradicted_by_inventory"] == "fig. S5, C and D"
    assert [i["inventory_id"] for i in cov["uncovered_in_scope"]] == ["a"]   # b stays excluded
    assert cov["excluded_with_reason"] == 1


def test_duplicate_result_sets_are_detected(tmp_path):
    """Two readouts whose effect column resolves to the same numbers are one result set.

    Regression for goodman: the three CTV sorts are deposited twice (fig2c_rel_abund and
    figs2a_volcano), and figs2b_cd19_pos_neg_scaled — named for the antigen-negative comparison —
    is byte-identical to figs2a_volcano, so the run declared 6 readouts for 3 result sets.
    """
    import pandas as pd
    from curator.brain import _duplicate_result_sets
    src = tmp_path / "t.csv"
    pd.DataFrame({"Gene": list("ABCDEFG") * 2,
                  "Sheet": ["one"] * 7 + ["two"] * 7,
                  "LFC": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] * 2,
                  "Other": [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0] * 2}).to_csv(src, index=False)

    def col(c):
        return {"effect_logfc": {"operation": "column", "column": c}}

    decl = {"primary_file": "t", "primary_path": str(src), "primary_sheet": None,
            "target_column": "Gene",
            "screens": [{"screen_key": "s1", "title": "T", "rationale": "r", "row_filter": {},
                         "readouts": [
                             {"readout_key": "a", "row_filter": {"Sheet": "one"},
                              "effect_columns": col("LFC")},
                             {"readout_key": "b", "row_filter": {"Sheet": "two"},
                              "effect_columns": col("LFC")},
                             {"readout_key": "c", "row_filter": {"Sheet": "one"},
                              "effect_columns": col("Other")}]}]}
    dups = _duplicate_result_sets(decl)
    pairs = {tuple(sorted(d["readouts"])) for d in dups}
    assert pairs == {("s1::a", "s1::b")}
    assert dups[0]["targets_compared"] == 7


def test_dataless_screen_is_still_probed_for_rows_per_target(tmp_path):
    """A data-less screen's readouts are probed too, so the rows-per-target evidence reaches
    the orchestrator.

    Regression for goodman v16: its screen is data-less (CAR signalling domains are not genes),
    the probe was skipped, and six antigen-negative CTV readouts were declared from a sheet whose
    filter selects four sorted-bin rows per domain — read counts, not an effect per domain.
    """
    import pandas as pd
    from curator import brain, schema
    from tests.test_curator import SCHEMA_MD
    src = tmp_path / "t.csv"
    pd.DataFrame({"Gene": list("ABCDE") * 4,
                  "Bin": sum(([b] * 5 for b in "wxyz"), []),
                  "Count": range(20)}).to_csv(src, index=False)
    st = brain.State(sources_dir=tmp_path, manuscript_path=tmp_path / "m.md",
                     out_dir=tmp_path, v3=True)
    (tmp_path / "m.md").write_text("manuscript")
    st.files = [{"name": "t.csv", "path": str(src), "is_table": True}]
    class _LLM:                      # declare_screens only needs the token counter
        def count_tokens(self, *a, **k):
            return 0

    tools = brain.build_tools(llm=_LLM(), schema=schema.load(SCHEMA_MD), state=st)
    out = json.loads(tools("declare_screens", {
        "primary_file": "t.csv", "primary_sheet": None, "target_column": "Gene",
        "screens": [{"screen_key": "s1", "title": "T", "rationale": "r", "data": "none",
                     "not_curated_reason": "the perturbed unit is not a gene",
                     "row_filter": {}, "readouts": [{"readout_key": "r1", "row_filter": {}}]}],
    })[0])
    ro = out["row_counts"][0]["readouts"][0]
    assert out["row_counts"][0]["data"].startswith("none")
    assert ro["rows_matched"] == 20
    assert ro["rows_per_target_WARNING"]["rows_per_target"] == 4.0


def test_pooled_scope_restores_the_benchmark_scope():
    """`--scope pooled` is the scope the benchmark reference was curated with: arrayed
    experiments are out of scope and excluded under their own category. The default scope
    admits them, so it offers no such category."""
    from curator import brain
    assert "arrayed" not in brain.exclusion_categories("functional")
    assert list(brain.exclusion_categories("pooled"))[0] == "arrayed"
    assert "POOLED or ARRAYED" in brain.inventory_prompt("functional")
    pooled = brain.inventory_prompt("pooled")
    assert "POOLED functional screen" in pooled and "arrayed experiments (one perturbation" in pooled
    assert "POOLED or ARRAYED" not in pooled

    def enum(tools):
        spec = next(t for t in tools if t["name"] == "declare_screens")
        return spec["input_schema"]["properties"]["excluded_inventory"]["items"][
            "properties"]["category"]["enum"]
    assert "arrayed" in enum(brain._tools("pooled")) and "arrayed" not in enum(brain._tools("functional"))
    assert "arrayed" not in enum(brain.TOOLS)                # the default list is not mutated

    inv = {"items": [{"inventory_id": "a", "in_scope": True}]}
    decl = {"screens": [], "excluded_inventory": [
        {"inventory_id": "a", "category": "arrayed", "reason": "one construct per well"}]}
    assert _cov(brain, decl, inv, "pooled")["excluded_with_reason"] == 1
    assert _cov(brain, decl, inv, "functional")["excluded_with_reason"] == 0


def _cov(brain, decl, inv, scope):
    return brain._inventory_coverage(decl, inv, brain.exclusion_categories(scope))
