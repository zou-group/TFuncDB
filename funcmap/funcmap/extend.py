"""Add a screen of your own to the database.

`funcmap add-screen` takes the description of a screen and the measured effect of every gene in it, and writes a
new assets folder: the database with one more screen. The original folder is not changed. The new folder is used
exactly like the original one:

    FUNCMAP_ASSETS=<new folder> python training/train.py --out runs/     train on the extended database
    funcmap predict --assets <new folder> ...                            the added screen is prior data

What is written for the added screen (the same things every database screen has)
    corpus/obs.csv                 one row per gene: effect in the database convention, hit label, adjusted p-value
    corpus/screens.csv             one row: study, readout and the twelve categorical fields
    corpus/screen_extra_meta.csv   one row: protocol text and numeric fields
    corpus/pheno_table.csv         one row: the readout
    corpus/pheno_feats.npz         the readout's text embedding
    corpus/maps.json               ids of the new screen, readout and (if new) study and readout class
    corpus/direction_v3_1/         enriched / depleted hit calls, if the effects file has `fdr` or `hit`
    features/screen_meta.npz       the encodings the model reads (built as for `funcmap predict`)
    features/levels.json, genes.csv, context_texts.json     counts and lookups
Everything else (gene features, text encoder, weights) is linked from the original folder, or copied with --copy.

Encodings of the existing screens are not touched: vocabularies and numeric scaling stay as released, so released
weights remain valid on the new folder.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, spec as S
from .corpus import Corpus, encode_screen

HIT_FDR = 0.1            # the database's hit rule where an adjusted p-value exists
MIN_GENES = 70           # a screen needs at least this many genes to be a training target
EXPERT_GENES = 260       # and this many, with hit calls, to train the enriched-hit expert
GENE_COLUMNS = ("gene", "gene_symbol", "symbol", "ensembl_id", "target", "target_name", "target_id")
EFFECT_COLUMNS = ("effect", "effect_size", "effect_logfc", "lfc", "logfc", "log2fc", "score", "zscore")
FDR_COLUMNS = ("fdr", "effect_fdr", "padj", "qvalue", "q")
HIT_COLUMNS = ("hit", "is_hit")
LINKED = {   # files a new screen does not change
    "corpus": ["gene_feats_esm2.csv", "folds.csv"],
    "features": ["cache_sources.npz", "raw_gene_text.npy", "raw_gene_text_have.npy", "sections5.npz", "depmap_columns.npz",
                 "gene_prior_columns.npz"],
    "text_encoder": ["vocab.txt", "config.json", "model.safetensors"],
    "weights": ["config.json", "funcmap_h.safetensors", "funcmap_expert.safetensors"],
}


class ExtendError(ValueError):
    """A problem with the inputs of add-screen."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_effects(path: str | Path, corpus: Corpus, organism: str) -> tuple[pd.DataFrame, dict]:
    """The effects file: one row per gene with `gene`, `effect` and optionally `fdr` and / or `hit`."""
    path = Path(path)
    t = pd.read_csv(path, sep=None, engine="python")
    low = {c.lower().strip(): c for c in t.columns}
    pick = lambda names: next((low[c] for c in names if c in low), None)
    gcol, ecol, fcol, hcol = pick(GENE_COLUMNS), pick(EFFECT_COLUMNS), pick(FDR_COLUMNS), pick(HIT_COLUMNS)
    if gcol is None or ecol is None:
        raise ExtendError(f"{path.name}: need a gene column (gene) and an effect column (effect); found {list(t.columns)}")
    eff = pd.to_numeric(t[ecol], errors="coerce")
    ok = eff.notna() & np.isfinite(eff) & t[gcol].notna()
    d = pd.DataFrame(dict(label=t.loc[ok, gcol].astype(str).str.strip(), effect=eff[ok].astype(float)))
    d["fdr"] = pd.to_numeric(t.loc[ok, fcol], errors="coerce") if fcol else np.nan
    if hcol:
        raw = t.loc[ok, hcol]
        text = raw.astype(str).str.strip().str.lower()
        d["hit"] = np.where(text.isin(["1", "1.0", "true", "yes"]), 1.0, np.where(text.isin(["0", "0.0", "false", "no"]), 0.0, np.nan))
    else:
        d["hit"] = np.where(d.fdr.notna(), (d.fdr < HIT_FDR).astype(float), np.nan)
    if fcol and ((d.fdr < 0) | (d.fdr > 1)).any():
        raise ExtendError(f"{path.name}: column {fcol} must hold adjusted p-values between 0 and 1")
    d["gene_id"] = corpus.map_genes(d.label.tolist(), organism)
    unmapped = sorted(set(d.label[d.gene_id < 0]))
    d = d[d.gene_id >= 0]
    n_dup = int(d.gene_id.duplicated().sum())
    d = d.groupby("gene_id", sort=False).agg(effect=("effect", "mean"), fdr=("fdr", "min"), hit=("hit", "max"),
                                             label=("label", "first")).reset_index()
    report = dict(rows_in_file=int(len(t)), rows_without_a_number=int((~ok).sum()), genes_not_in_the_database=len(unmapped),
                  examples_not_in_the_database=unmapped[:10], duplicate_rows_averaged=n_dup, genes_added=int(len(d)),
                  effect_column=ecol, fdr_column=fcol, hit_column=hcol,
                  hit_labels=("from column " + hcol) if hcol else (f"{fcol} < {HIT_FDR}" if fcol else "none"),
                  genes_with_a_hit_label=int(d.hit.notna().sum()), hits=int((d.hit == 1).sum()))
    return d, report


def winsorised_z(values: np.ndarray) -> np.ndarray:
    """A per-screen standard score with the 1% tails clipped (the `sig_rz` column; the model does not read it)."""
    v = np.asarray(values, float)
    lo, hi = np.percentile(v, [1, 99])
    w = np.clip(v, lo, hi)
    return (w - w.mean()) / max(float(w.std(ddof=1)), 1e-9)


def _place(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = src.resolve()
    if copy:
        shutil.copyfile(src, dst)
    else:
        dst.symlink_to(src)


def _append_axis0(a: np.ndarray, row) -> np.ndarray:
    row = np.asarray(row, a.dtype).reshape((1,) + a.shape[1:])
    return np.concatenate([a, row], 0)


def add_screen(assets: str | Path, screen_file: str | Path, effects_file: str | Path, out: str | Path,
               copy: bool = False) -> dict:
    """Write `out`: the database of `assets` plus the described screen. Returns a report."""
    from .textembed import TextEncoder
    assets, out = Path(assets).resolve(), Path(out).resolve()
    if out == assets:
        raise ExtendError("--out must be a different folder from the assets folder: the original is never changed")
    if out.exists() and any(out.iterdir()):
        raise ExtendError(f"{out} exists and is not empty; give a new folder")
    corpus = Corpus(assets)
    sp = S.load(screen_file, corpus.levels)
    eff, report = read_effects(effects_file, corpus, sp.organism)
    n = len(eff)
    if n < MIN_GENES:
        raise ExtendError(f"{n} genes of the effects file are in the database; a screen needs at least {MIN_GENES} "
                          f"(not recognised: {report['examples_not_in_the_database']})")
    if "library_size" not in sp.numeric:          # known here: the number of genes in the effects file
        sp.numeric["library_size"] = float(n)
        sp.notes = [x.replace(", library_size", "").replace("library_size, ", "") for x in sp.notes
                    if x != "not given, treated as unknown: library_size"]
    feat = encode_screen(sp, corpus.levels, TextEncoder(assets / "text_encoder"), corpus.screen_meta)
    cf = sp.corpus_fields()
    ms = sp.modality_sign
    unified = eff.effect.to_numpy(float) * (ms if sp.effect_sign == "perturbation" else 1)      # database convention
    perturbation = unified * ms                                                                # "raises the readout"

    maps = json.loads((assets / "corpus/maps.json").read_text())
    sizes, mp = maps["sizes"], maps["maps"]
    scr = pd.read_csv(assets / "corpus/screens.csv")
    scr = scr.sort_values("screen_id").reset_index(drop=True)
    ID = dict(mode_id=("mode", "imode"), cell_id=("cell", "cell_grp"), airr_id=("airr", "airr3"), cat_id=("category", "category"),
              method_id=("method", "pmethod"), pressure_id=("pressure", "pressure"), stat_id=("stat", "stat"),
              compartment_id=("compartment", "compartment"), harv_id=("harv", "harv_bucket"), organism_id=("organism", "organism"))
    for col, (m, name) in ID.items():        # the id maps must describe the screen table they will extend
        assert (scr[name].astype(str).map(mp[m]) == scr[col]).all(), f"maps.json and screens.csv disagree on {col}"
    s = int(sizes["screen"])
    assert s == len(scr) == corpus.n_screens
    digest = hashlib.sha256(f"{sp.study}|{sp.readout_name}|{s}|{_sha256(Path(effects_file))}".encode()).hexdigest()[:12]
    fai = f"user_{digest}"
    study_new = sp.study not in mp["study"]
    study_id = int(mp["study"].get(sp.study, sizes["study"]))
    canon = sp.readout_class or "user:" + "_".join(sp.readout_name.lower().split())
    canon_new = canon not in mp["canon"]
    canon_id = int(mp["canon"].get(canon, sizes["canon"]))
    pheno_key = f"{sp.study} | {sp.readout_name} | {fai}"
    pheno_id = int(sizes["pheno"])
    ids = dict(pheno_id=pheno_id, canon_id=canon_id, study_id=study_id,
               **{col: int(mp[m][cf[name]]) for col, (m, name) in ID.items()})

    # ---------------------------------------------------------------------------------------------- corpus/
    (out / "corpus").mkdir(parents=True); (out / "features").mkdir()
    src_obs = assets / "corpus/obs.csv"
    header = pd.read_csv(src_obs, nrows=0).columns.tolist()
    genes = corpus.genes.set_index("gene_id").loc[eff.gene_id.to_numpy()]
    ens = genes[f"ensembl_{sp.organism}"]
    rows = pd.DataFrame(dict(
        gene_id=eff.gene_id.to_numpy(), screen_id=s, **ids, direction=ms, in_vivo=int(sp.in_vivo), unified_signed=unified,
        sig_rz=winsorised_z(unified), hit=eff.hit.to_numpy(), fdr=eff.fdr.to_numpy(), gene_u=genes.symbol.astype(str).to_numpy(),
        target_id=np.where(ens.notna(), ens.astype(str), "SYMBOL:" + genes.symbol.astype(str)).tolist()))
    assert set(header) == set(rows.columns), sorted(set(header) ^ set(rows.columns))
    shutil.copyfile(src_obs.resolve(), out / "corpus/obs.csv")
    with open(out / "corpus/obs.csv", "rb+") as fh:                  # make sure the copied file ends with a newline
        fh.seek(-1, 2)
        if fh.read(1) != b"\n":
            fh.write(b"\n")
    rows[header].to_csv(out / "corpus/obs.csv", mode="a", header=False, index=False)

    row = dict(feat.row)
    row.update(screen_id=s, fai=fai, canon=canon, n_obs=n, **ids)
    assert set(scr.columns) <= set(row), sorted(set(scr.columns) - set(row))
    scr2 = pd.concat([scr, pd.DataFrame([row])[list(scr.columns)]], ignore_index=True)
    scr2.to_csv(out / "corpus/screens.csv", index=False)

    extra = pd.read_csv(assets / "corpus/screen_extra_meta.csv")
    erow = {c: row.get(c, np.nan) for c in extra.columns}
    erow.update(screen_id_x=s, screen_id_y=fai)
    erow.update({S.PROTOCOL_TEXT[k]: v for k, v in sp.protocol.items()})
    erow.update({S.NUMERIC[k]: v for k, v in sp.numeric.items() if S.NUMERIC[k] in extra.columns})
    pd.concat([extra, pd.DataFrame([erow])[list(extra.columns)]], ignore_index=True).to_csv(out / "corpus/screen_extra_meta.csv", index=False)

    pheno = pd.read_csv(assets / "corpus/pheno_table.csv")
    prow = dict(pheno_id=pheno_id, pheno_raw=pheno_key, phenotype=sp.readout_name, canon=canon, canon_id=canon_id,
                category=cf["category"], method=cf["pmethod"], pressure=cf["pressure"], compartment=cf["compartment"],
                marker_gene=sp.reporter_gene if feat.report_mask else np.nan, readout_family="user", cat_id=ids["cat_id"],
                method_id=ids["method_id"], pressure_id=ids["pressure_id"], compartment_id=ids["compartment_id"],
                assay_desc=sp.readout_description or np.nan, n_screens=1, n_obs=n)
    pd.concat([pheno, pd.DataFrame([prow])[list(pheno.columns)]], ignore_index=True).to_csv(out / "corpus/pheno_table.csv", index=False)

    phf = dict(np.load(assets / "corpus/pheno_feats.npz", allow_pickle=True))
    donor = None
    if feat.report_mask:
        key = ";".join(sorted(x.strip().upper() for x in sp.reporter_gene.replace(",", ";").split(";") if x.strip()))
        donor = int(scr.pheno_id[int(corpus.levels["reporters"][key])])
    new = dict(text=feat.readout_text, text_mask=1.0, reporter=phf["reporter"][donor] if donor is not None else 0.0 * phf["reporter"][0],
               reporter_mask=float(donor is not None), cat_id=ids["cat_id"], method_id=ids["method_id"],
               pressure_id=ids["pressure_id"], compartment_id=ids["compartment_id"], canon_id=canon_id)
    assert set(new) == set(phf), sorted(set(new) ^ set(phf))
    np.savez(out / "corpus/pheno_feats.npz", **{k: _append_axis0(np.asarray(v), new[k]) for k, v in phf.items()})

    sizes.update(screen=s + 1, pheno=pheno_id + 1)
    mp["screen"][fai] = s; mp["pheno"][pheno_key] = pheno_id
    if study_new:
        mp["study"][sp.study] = study_id; sizes["study"] = study_id + 1
    if canon_new:
        mp["canon"][canon] = canon_id; sizes["canon"] = canon_id + 1
    (out / "corpus/maps.json").write_text(json.dumps(maps))

    # ---------------------------------------------------------------- corpus/direction_v3_1 (hit calls by direction)
    truth = assets / "corpus/direction_v3_1"
    labelled = bool(eff.hit.notna().any())
    n_e = n_d = 0
    if labelled:
        (out / "corpus/direction_v3_1").mkdir()
        z = dict(np.load(truth / "matrices.npz"))
        sid = z["E"].shape[1]
        look = pd.read_csv(truth / "genes.csv").set_index(["legacy_feature_gid", "organism"]).gid
        look = look[~look.index.duplicated()]
        gid = look.reindex(pd.MultiIndex.from_arrays([eff.gene_id.to_numpy(), np.repeat(cf["organism"], n)])).to_numpy()
        ok = np.isfinite(gid); gi = gid[ok].astype(int)
        hit = eff.hit.to_numpy(float)[ok]; pert = perturbation[ok]
        col = {k: np.full(z[k].shape[0], np.nan, np.float32) for k in ("Y", "E", "D", "H")}
        col["Y"][gi] = pert
        col["H"][gi] = hit
        col["E"][gi] = np.where(np.isfinite(hit), ((hit == 1) & (pert > 0)).astype(float), np.nan)
        col["D"][gi] = np.where(np.isfinite(hit), ((hit == 1) & (pert < 0)).astype(float), np.nan)
        n_e, n_d = int(np.nansum(col["E"])), int(np.nansum(col["D"]))
        for k in ("Y", "E", "D", "H"):
            z[k] = np.concatenate([z[k], col[k][:, None]], 1)
        z["cv"] = np.concatenate([z["cv"], np.full((z["cv"].shape[0], 1), -1, z["cv"].dtype)], 1)
        for k in ("task", "task_structured"):
            if k in z:
                z[k] = np.concatenate([z[k], np.zeros((1, z[k].shape[1]), z[k].dtype)], 0)
        np.savez_compressed(out / "corpus/direction_v3_1/matrices.npz", **z)
        reg = pd.read_csv(truth / "direction_registry.csv")
        rrow = {c: np.nan for c in reg.columns}
        rrow.update(study_id=f"user_study_{study_id}", screen_id=fai, readout=canon, study_name=sp.study, intervention_mode=sp.perturbation,
                    organism=cf["organism"], phenotype_name=sp.readout_name, phenotype_category=cf["category"],
                    phenotype_assay_method=cf["pmethod"], modality_sign=ms, fai=fai, n_genes=n, n_effect=n, n_E=n_e, n_D=n_d,
                    direction_sources="user hit calls", eligible=bool(n_e > 0), family_id=f"user_study_{study_id}|{fai}", sid=sid)
        if n_e == 0:
            rrow["exclusion_reason"] = "no enriched hit"
        pd.concat([reg, pd.DataFrame([{k: v for k, v in rrow.items() if k in reg.columns}])[list(reg.columns)]],
                  ignore_index=True).to_csv(out / "corpus/direction_v3_1/direction_registry.csv", index=False)
        _place(truth / "genes.csv", out / "corpus/direction_v3_1/genes.csv", copy)
    else:
        for name in ("direction_registry.csv", "genes.csv", "matrices.npz"):
            if (truth / name).exists():
                _place(truth / name, out / "corpus/direction_v3_1" / name, copy)

    # -------------------------------------------------------------------------------------------- features/
    zm = dict(np.load(assets / "features/screen_meta.npz"))
    add = dict(cat=feat.cat, num=feat.num, pheno=feat.readout_text, pheno_mask=1.0, report=feat.report,
               report_mask=feat.report_mask, context=feat.context)
    assert all(int(c) < int(k) for c, k in zip(feat.cat, zm["cat_sizes"]))
    np.savez(out / "features/screen_meta.npz", **{k: (_append_axis0(v, add[k]) if k in add else v) for k, v in zm.items()})
    ctx_path = assets / "features/context_texts.json"
    if ctx_path.exists():
        ct = json.loads(ctx_path.read_text())
        ct["texts"] = list(ct["texts"]) + [feat.context_text]; ct["screen_ids"] = list(ct["screen_ids"]) + [s]
        (out / "features/context_texts.json").write_text(json.dumps(ct, indent=1) + "\n")
    levels = dict(corpus.levels, n_screens=s + 1, n_phenotypes=pheno_id + 1)
    if canon_new:
        levels["readout_classes"] = list(levels["readout_classes"]) + [canon]
    (out / "features/levels.json").write_text(json.dumps(levels, indent=1) + "\n")
    g = corpus.genes.copy()
    g.loc[g.gene_id.isin(eff.gene_id), f"n_screens_{sp.organism}"] += 1
    g.to_csv(out / "features/genes.csv", index=False)

    for part, names in LINKED.items():
        for name in names:
            if (assets / part / name).exists():
                _place(assets / part / name, out / part / name, copy)

    # ---------------------------------------------------------------------------------------------- record
    log_path = assets / "ADDED_SCREENS.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    notes = list(dict.fromkeys(sp.notes))
    if n < EXPERT_GENES or not labelled or n_e == 0:
        notes.append("this screen will not be used to train the enriched-hit expert, which needs at least "
                     f"{EXPERT_GENES} genes and at least one enriched hit call (give an `fdr` or `hit` column)")
    report.update(screen_id=s, screen_key=fai, study=sp.study, study_is_new=study_new, readout_name=sp.readout_name,
                  readout_class=canon, organism=sp.organism, perturbation=sp.perturbation, effect_sign=sp.effect_sign,
                  enriched_hits=n_e, depleted_hits=n_d, expert_training_screen=bool(n >= EXPERT_GENES and n_e > 0),
                  corpus_fields=cf, protocol_text=feat.context_text, screens_in_database=s + 1, notes=notes)
    log.append(dict(funcmap_version=__version__, screen_file=Path(screen_file).name, effects_file=Path(effects_file).name,
                    effects_sha256=_sha256(Path(effects_file)), **report))
    (out / "ADDED_SCREENS.json").write_text(json.dumps(log, indent=1, default=str) + "\n")
    # read back what the model code will read
    back = pd.read_csv(out / "corpus/screens.csv")
    zb = np.load(out / "features/screen_meta.npz")
    assert len(back) == s + 1 == len(zb["cat"]) == len(zb["context"]) and int(back.screen_id.iloc[-1]) == s
    assert np.array_equal(zb["cat"][:s], zm["cat"]) and np.array_equal(zb["num"][:s], zm["num"]), "existing encodings changed"
    return report
