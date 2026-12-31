import json
import os
from pathlib import Path

import pytest

LEVELS = {
    "categorical": {
        "imode": ["CRISPRa", "CRISPRi", "CRISPRn", "other"], "cell_grp": ["CAR", "CD4", "CD8", "other"], "airr3": ["CAR", "TCR"],
        "pressure": ["activation", "chronic_stimulation", "infection", "marker_sorting", "other", "proliferation",
                     "suppressive_condition", "trafficking", "tumor_challenge"],
        "compartment": ["intracellular", "other", "surface", "whole_cell_fate"],
        "harv_bucket": ["chronic", "endpoint", "unknown"],
        "category": ["differentiation", "functional", "other", "persistence", "proliferation", "protein_expression",
                     "trafficking"],
        "pmethod": ["flow_cytometry", "guide_sequencing", "proliferation_dye"],
        "stat": ["deseq2", "mageck_mle", "mageck_rra", "other", "ttest", "zscore"],
        "organism": ["NCBITaxon:10090", "NCBITaxon:10116", "NCBITaxon:9606"], "in_vivo": ["0", "1"], "direction": ["-1", "1"],
    },
    "numeric_order": ["tp_days", "stim_days", "intervention_n_guides_per_target", "intervention_moi",
                      "cellular_system_replicates_n", "n_obs"],
    "numeric": {
        "tp_days": {"mean": 1.66, "sd": 0.71, "log1p": True}, "stim_days": {"mean": 1.36, "sd": 1.03, "log1p": True},
        "intervention_n_guides_per_target": {"mean": 5.23, "sd": 1.81, "log1p": False},
        "intervention_moi": {"mean": 0.52, "sd": 0.58, "log1p": True},
        "cellular_system_replicates_n": {"mean": 3.86, "sd": 5.99, "log1p": False},
        "n_obs": {"mean": 7.64, "sd": 2.16, "log1p": True},
    },
    "reporters": {"IL2RA": 3}, "readout_classes": ["cd25_expression", "il2_production"],
}
MINIMAL = dict(readout_name="IL-2 production", organism="human", perturbation="CRISPRa", cell_type="CD4", receptor="TCR",
               selection="marker_sorting", readout_compartment="intracellular", readout_category="protein_expression",
               readout_method="flow_cytometry")


@pytest.fixture
def levels():
    return json.loads(json.dumps(LEVELS))


@pytest.fixture
def minimal():
    return dict(MINIMAL)


@pytest.fixture(scope="session")
def assets():
    path = os.environ.get("FUNCMAP_ASSETS")
    if not path or not (Path(path) / "features/levels.json").exists():
        pytest.skip("set FUNCMAP_ASSETS to the assets folder to run this test")
    return Path(path)
