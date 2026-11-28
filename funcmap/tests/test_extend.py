"""Schema field names in a screen description, and adding a screen to a copy of the database."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from funcmap import spec as S
from funcmap.cli import main as cli

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = dict(phenotype_name="IL-2 production", organism_ontology_term_id="NCBITaxon:9606", intervention_mode="CRISPRn",
              cellular_system_ontology_term_id="CL:0000624", cellular_system_AIRR_class="TCR",
              assay_selection_pressure_category="marker_sorting", phenotype_category="functional",
              phenotype_method="flow_cytometry", readout_compartment="intracellular")


def test_schema_field_names_give_the_same_screen_as_the_short_names(levels, minimal):
    a = S.parse(dict(SCHEMA), levels)
    b = S.parse(dict(readout_name="IL-2 production", organism="human", perturbation="CRISPRn", cell_type="CD4", receptor="TCR",
                     selection="marker_sorting", readout_category="functional", readout_method="flow_cytometry",
                     readout_compartment="intracellular"), levels)
    assert a.corpus_fields() == b.corpus_fields() and a.readout_name == b.readout_name


def test_a_schema_value_without_a_database_level_becomes_other_with_a_note(levels):
    sp = S.parse(dict(SCHEMA, phenotype_category="cytokine_secretion", cellular_system_ontology_term_id="CL:0000084"), levels)
    assert sp.readout_category == "other" and sp.cell_type == "other"
    assert any("cytokine_secretion" in n for n in sp.notes) and any("CL:0000084" in n for n in sp.notes)


def test_a_method_without_a_database_level_is_refused_with_the_choices(levels):
    # the audited database has no catch-all measurement method, so the released weights have no level to map it to
    with pytest.raises(S.SpecError, match="choose the closest of flow_cytometry"):
        S.parse(dict(SCHEMA, phenotype_method="cytokine_secretion_assay"), levels)


def test_schema_fields_the_model_does_not_read_are_accepted_and_named(levels):
    sp = S.parse(dict(SCHEMA, screen_publication_doi="10.1/x", intervention_library_name="Brunello", effect_statistical_test="MAGeCK MLE",
                      assay_description="Cells were stimulated and sorted on IL-2."), levels)
    assert sp.statistic == "mageck_mle" and sp.readout_description.startswith("Cells were stimulated")
    assert any("intervention_library_name" in n and "screen_publication_doi" in n for n in sp.notes)


def test_the_same_field_under_both_names_is_an_error(levels):
    with pytest.raises(S.SpecError, match="same field"):
        S.parse(dict(SCHEMA, readout_name="IL-2"), levels)


def test_schema_intervention_mode_other_is_refused_because_its_direction_is_unknown(levels):
    with pytest.raises(S.SpecError, match="lowers or raises"):
        S.parse(dict(SCHEMA, intervention_mode="other"), levels)


def test_the_fields_listing_names_the_schema_fields(levels):
    text = S.describe_fields(levels)
    assert "(schema: phenotype_name)" in text and "(schema: intervention_mode)" in text


@pytest.mark.assets
def test_add_screen_writes_a_database_with_one_more_screen_and_leaves_the_rest_unchanged(assets, tmp_path, capsys):
    if not (assets / "text_encoder/model.safetensors").exists():
        pytest.skip("needs the text encoder")
    example = ROOT / "examples/new_screen"
    out = tmp_path / "assets"
    assert cli(["add-screen", "--assets", str(assets), "--screen", str(example / "screen.yaml"),
                "--effects", str(example / "effects.csv"), "--out", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    old, new = pd.read_csv(assets / "corpus/screens.csv"), pd.read_csv(out / "corpus/screens.csv")
    s = len(old)
    effects = pd.read_csv(example / "effects.csv")
    n = len(effects)
    assert len(new) == s + 1 and new.iloc[:s].equals(old) and report["screen_id"] == s and report["genes_added"] == n
    assert new.study.iloc[-1] == "Example lab 2026" and new.imode.iloc[-1] == "CRISPRn" and int(new.direction.iloc[-1]) == -1
    zo, zn = np.load(assets / "features/screen_meta.npz"), np.load(out / "features/screen_meta.npz")
    for key in ("cat", "num", "pheno", "context", "report"):
        assert len(zn[key]) == s + 1 and np.array_equal(zn[key][:s], zo[key])
    # the example is database screen 5 under another name: its rows must come out as the database has them
    cols = ["gene_id", "screen_id", "unified_signed", "sig_rz", "hit", "fdr"]
    obs = pd.read_csv(out / "corpus/obs.csv", usecols=cols)
    added = obs[obs.screen_id == s].set_index("gene_id"); original = obs[obs.screen_id == 5].set_index("gene_id")
    assert len(obs) == len(pd.read_csv(assets / "corpus/obs.csv", usecols=["gene_id"])) + n and len(added) == len(original) == n
    for col in ("unified_signed", "sig_rz", "fdr", "hit"):
        assert np.allclose(added.loc[original.index, col], original[col], atol=1e-6), col
    # the perturbation convention of the file became the database convention: a knockout that raises the readout is negative
    assert added.unified_signed[obs[obs.screen_id == s].gene_id.iloc[0]] == pytest.approx(-effects.effect.iloc[0])
    m = np.load(out / "corpus/direction_v3_1/matrices.npz")
    hit = effects.fdr < 0.1
    assert int(np.nansum(m["E"][:, -1])) == report["enriched_hits"] == int((hit & (effects.effect > 0)).sum()) > 0
    assert int(np.nansum(m["D"][:, -1])) == report["depleted_hits"] == int((hit & (effects.effect < 0)).sum()) > 0
    levels = json.loads((out / "features/levels.json").read_text())
    assert levels["n_screens"] == s + 1 and json.loads((out / "corpus/maps.json").read_text())["sizes"]["screen"] == s + 1
    assert (out / "features/sections5.npz").is_symlink() and json.loads((out / "ADDED_SCREENS.json").read_text())[0]["screen_id"] == s
    # refuses to write into the original folder or a folder that has files
    assert cli(["add-screen", "--assets", str(assets), "--screen", str(example / "screen.yaml"), "--effects", str(example / "effects.csv"),
                "--out", str(out)]) == 2


@pytest.mark.assets
def test_add_screen_refuses_a_screen_with_too_few_known_genes(assets, tmp_path, capsys):
    pd.DataFrame(dict(gene=["IL2", "IL2RA", "CD3E"], effect=[1.0, 0.5, -0.2])).to_csv(tmp_path / "e.csv", index=False)
    code = cli(["add-screen", "--assets", str(assets), "--screen", str(ROOT / "examples/new_screen/screen.yaml"),
                "--effects", str(tmp_path / "e.csv"), "--out", str(tmp_path / "out")])
    assert code == 2 and "at least 70" in capsys.readouterr().err
