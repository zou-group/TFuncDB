"""MAINTAINER-ONLY: regenerate figures/source_data/figure1/ from the curated database.

Reviewers do not need this file: figures/figure1.py reads only the shipped files in
figures/source_data/figure1/. This script needs the `duckdb` Python package and the released
database, downloaded into the repository folder (from the repository root):

  pip install --prefer-binary duckdb huggingface_hub
  hf download ymao17/TFuncDB --repo-type dataset --include "database/*" --local-dir t_cell_db

Set TFUNCDB_DB to use a copy elsewhere.

Database (read-only): corpus_2026-11-20_v1.duckdb. Every effect query uses the
`effect_active` view (drops superseded studies and rejected / duplicate effect rows). Tables
joined: functional_assay_instance, screen, cellular_system, intervention, assay_context,
phenotype_readout.

Writes
  headline.json                   panel b headline numbers (Q1 totals + year range)
  unique_perturbations.json       panel b "unique perturbations" tile
  assays.csv                      one row per assay instance: year, species, antigen receptor,
                                  perturbation type, library scale, phenotype category,
                                  selection pressure, number of effects (panels b, c, d)
  panel_a_matrix.csv              8 genes x 9 assays, effect_signed_score (panel a heatmap)
  panel_a_record.json             fields of the highlighted record (panel a card)
  panel_e_prolif_vs_persistence.csv
                                  per-gene knockout proliferation vs persistence scores (panel e).
                                  NOT written by this script: the shipped file is the input of
                                  record. It was copied from the analysis pipeline, where no script
                                  that wrote it was found, and it predates the audited database
                                  (built on corpus_2026-11-20_metafix).

Run (from the repository root):
  python figures/maintainer/figure1_source_data.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "figures" / "source_data" / "figure1"
DB = Path(os.environ.get("TFUNCDB_DB", REPO / "t_cell_db" / "database" / "corpus_2026-11-20_v1.duckdb"))
SPECIES = {"NCBITaxon:9606": "Human", "NCBITaxon:10090": "Mouse", "NCBITaxon:10116": "Rat"}


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"database not found: {DB}\nDownload it from the repository root with\n  hf download "
                         "ymao17/TFuncDB --repo-type dataset --include 'database/*' --local-dir t_cell_db")
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)

    # ── Q1 headline totals (panel b tiles)
    q1 = """select count(distinct study_id) studies, count(distinct screen_id) screens,
                   count(distinct functional_assay_instance_id) fai,
                   count(distinct upper(target_name)) genes, count(distinct target_id) gene_ids,
                   count(*) effects
            from effect_active"""
    hl = {k: int(v) for k, v in con.sql(q1).df().iloc[0].items()}

    # ── one row per assay instance (panels b, c, d)
    q2 = """select e.functional_assay_instance_id fai, e.screen_id, e.study_id,
                   cast(s.screen_publication_year as int) "year",
                   c.organism_ontology_term_id org, c.cellular_system_AIRR_class receptor,
                   i.intervention_mode modality,
                   p.phenotype_category phenotype_category,
                   coalesce(a.assay_selection_pressure_category, 'unspecified') selection_pressure,
                   count(*) n_effects
            from effect_active e
            join functional_assay_instance fa using (functional_assay_instance_id)
            join screen s on s.screen_id = e.screen_id
            left join cellular_system c on c.cellular_system_id = fa.cellular_system_id
            left join intervention i on i.intervention_id = fa.intervention_id
            left join phenotype_readout p on p.phenotype_id = fa.phenotype_id
            left join assay_context a on a.assay_context_id = fa.assay_context_id
            group by all"""
    A = con.sql(q2).df()
    assert A.fai.is_unique and len(A) == hl["fai"] and A.n_effects.sum() == hl["effects"]
    A["species"] = A.org.map(SPECIES)
    # library scale of the assay's screen: distinct target ids with effects in the screen
    S = con.sql("select screen_id, count(distinct target_id) n from effect_active group by 1").df()
    A["n_targets_screen"] = A.screen_id.map(S.set_index("screen_id").n).astype(int)
    A["library_scale"] = pd.cut(A.n_targets_screen, [0, 999, 14999, 10**9],
                                labels=["Focused", "Intermediate", "Genome-wide"]).astype(str)
    cols = ["fai", "screen_id", "study_id", "year", "species", "receptor", "modality",
            "library_scale", "n_targets_screen", "phenotype_category", "selection_pressure",
            "n_effects"]
    assert A[cols].notna().all().all()
    A[cols].sort_values(["year", "study_id", "fai"]).to_csv(OUT / "assays.csv", index=False)

    hl["years"] = [int(A.year.min()), int(A.year.max())]
    hl["db"] = DB.name
    hl["queries"] = {"Q1_headline": " ".join(q1.split()), "Q2_per_assay": " ".join(q2.split())}
    json.dump(hl, open(OUT / "headline.json", "w"), indent=1)

    # ── unique perturbations: distinct (target_id x intervention_mode) with >= 1 active effect
    qp = """select i.intervention_mode modality, count(distinct e.target_id) n
            from effect_active e
            join functional_assay_instance fa using (functional_assay_instance_id)
            join intervention i on i.intervention_id = fa.intervention_id
            where e.target_id is not null group by 1 order by 1"""
    P = con.sql(qp).df().set_index("modality").n
    json.dump({"unique_perturbations": int(P.sum()), "by_type": {k: int(v) for k, v in P.items()},
               "query": " ".join(qp.split())}, open(OUT / "unique_perturbations.json", "w"), indent=1)

    # ── panel a: gene x assay slice + highlighted record
    cols_a = [("99e29f268922", "Shifrut KO"), ("a6aaae", "Freitas KO"), ("ae8445", "Wang KO"),
              ("974ee0", "Legut ORF"), ("389a15", "Schmidt CRISPRi"), ("a3a7d8", "Curtis CRISPRa"),
              ("49fd17", "Chen KO"), ("7f5c3a", "Datlinger KO"), ("37c1398a3eee", "Schmidt CRISPRa")]
    genes = ["MAP4K1", "CBLB", "RASA2", "PDCD1", "SOCS1", "LCP2", "CD28", "VAV1"]
    all_fai = list(con.sql("select distinct functional_assay_instance_id f from effect_active").df().f)
    ids = []
    for suf, _ in cols_a:
        hit = [f for f in all_fai if f.endswith(suf)]
        assert len(hit) == 1, (suf, hit)
        ids.append(hit[0])
    fl = ",".join(f"'{f}'" for f in ids)
    gl = ",".join(f"'{g}'" for g in genes)
    v = con.sql(f"""select functional_assay_instance_id fai, target_name g, effect_signed_score s
                    from effect_active where functional_assay_instance_id in ({fl})
                    and target_name in ({gl})""").df()
    M = v.pivot(index="g", columns="fai", values="s").reindex(index=genes, columns=ids)
    M = M.sort_values(ids[-1])                              # rows ordered by the highlighted column
    M.columns = [lab for _, lab in cols_a]
    M.index.name = "gene"
    M.to_csv(OUT / "panel_a_matrix.csv", float_format="%.4f")

    hi = ids[-1]
    r = con.sql(f"""select * from functional_assay_instance fa
        left join cellular_system c using (cellular_system_id)
        left join intervention i using (intervention_id)
        left join assay_context a using (assay_context_id)
        left join phenotype_readout p using (phenotype_id)
        left join screen s on s.screen_id = fa.screen_id
        where functional_assay_instance_id = '{hi}'""").df().iloc[0]
    e = con.sql(f"""select * from effect_active where functional_assay_instance_id = '{hi}'
                    and target_name = 'VAV1'""").df().iloc[0]
    rec = dict(
        fai=hi, n_assays=len(all_fai), screen_id=r.screen_id, schema_version=r.schema_version,
        author=r.screen_publication_first_author, year=str(r.screen_publication_year),
        doi=r.screen_publication_doi, n_targets=int(r.screen_n_targets),
        gene=e.target_name, gene_id=e.target_id,
        target_type="gene" if "|" not in e.target_id else "combination",
        cell_name=r.cellular_system_name, cell_type_id=r.cellular_system_ontology_term_id,
        organism=r.organism_ontology_term_id, cell_class=r.cellular_system_class,
        airr_class=r.cellular_system_AIRR_class,
        intervention_mode=r.intervention_mode, nuclease=r.intervention_nuclease_type,
        delivery=r.intervention_delivery_system, library_mode=r.intervention_library_mode,
        stimulation=r.assay_stimulation, harvest=r.assay_harvest_timepoint,
        harvest_ref=r.assay_harvest_timepoint_reference,
        selection_category=r.assay_selection_pressure_category,
        phenotype_name=r.phenotype_name, phenotype_category=r.phenotype_category,
        phenotype_method=r.phenotype_method,
        logfc=float(e.effect_logfc), signed_score=float(e.effect_signed_score),
        fdr=float(e.effect_fdr), test=e.effect_statistical_test,
    )
    json.dump(rec, open(OUT / "panel_a_record.json", "w"), indent=1)

    # panel e: the shipped panel_e_prolif_vs_persistence.csv is the input of record (see module docstring)
    print("wrote", *sorted(p.name for p in OUT.iterdir()), sep="\n  ")


if __name__ == "__main__":
    main()
