"""The prior-screen corpus, and how a screen that is not in it is added.

The published model addresses its target screen by a row in the corpus tables. A new screen is therefore
appended as one more row of every screen-indexed table, with features built exactly as the corpus features were
built, and the unchanged model code is then run on that row. Nothing about the corpus screens changes.

What is appended for the new screen
  screen table        one row with the twelve categorical fields and the readout name
  readout features    one row holding the text embedding of the readout description
  screen metadata     categorical codes, standardised numeric fields with missing flags, the readout and protocol
                      text embeddings, and the reporter encoding if the corpus already has that reporter
  effect table        one row per measured gene (with its effect) and per gene to predict (no value)
The new screen's own values never enter the prior-screen matrix: only corpus rows are used as prior data.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import spec as S
from ._upstream import activate

CATS = ["imode", "cell_grp", "airr3", "pressure", "compartment", "harv_bucket", "category", "pmethod", "stat",
        "organism", "in_vivo", "direction"]
CONTEXT_FIELDS = ["phenotype", "organism", "imode", "cell_grp", "airr3", "assay_harvest_timepoint",
                  "assay_stimulation", "assay_stimulation_timepoint", "assay_culture_conditions"]


@dataclass
class ScreenFeatures:
    """Everything the model reads about one screen, in corpus encodings."""
    row: dict                 # columns of the screen table (strings and ints)
    cat: np.ndarray           # [12] categorical codes
    num: np.ndarray           # [12] six standardised numeric fields + six missing flags
    readout_text: np.ndarray  # [768] readout description embedding (not normalised)
    context: np.ndarray       # [768] protocol text embedding (normalised)
    report: np.ndarray        # [64] reporter encoding, zeros if none
    report_mask: float
    context_text: str
    readout_source: str       # text that was embedded for the readout


def context_text(fields: dict) -> str:
    """The protocol sentence the corpus used: 'field: value' pairs joined by '. ', empty values skipped."""
    parts = []
    for name in CONTEXT_FIELDS:
        value = str(fields.get(name, "")).strip()
        if value and value.lower() != "nan":
            parts.append(f"{name}: {value}")
    return ". ".join(parts)


def encode_screen(spec: S.ScreenSpec, levels: dict, encoder, screen_meta: dict) -> ScreenFeatures:
    """Build the features of a new screen from its description, the way the corpus features were built."""
    cf = spec.corpus_fields()
    cat = np.array([levels["categorical"][c].index(cf[c]) for c in CATS], np.int64)
    values, flags = [], []
    for col in levels["numeric_order"]:
        user = next(name for name, c in S.NUMERIC.items() if c == col)
        st = levels["numeric"][col]
        if user in spec.numeric:
            v = spec.numeric[user]
            v = float(np.log1p(v)) if st["log1p"] else float(v)
            values.append((v - st["mean"]) / st["sd"]); flags.append(0.0)
        else:
            values.append(0.0); flags.append(1.0)
    num = np.array(values + flags, np.float32)
    readout_source = spec.readout_description or spec.readout_name
    readout_text = encoder.embed(readout_source, normalize=False)
    fields = dict(phenotype=spec.readout_name, organism=cf["organism"], imode=cf["imode"], cell_grp=cf["cell_grp"],
                  airr3=cf["airr3"], **{S.PROTOCOL_TEXT[k]: v for k, v in spec.protocol.items()})
    ctext = context_text(fields)
    context = encoder.embed(ctext, normalize=True)
    report, report_mask = np.zeros(64, np.float32), 0.0
    if spec.reporter_gene:
        key = ";".join(sorted(x.strip().upper() for x in spec.reporter_gene.replace(",", ";").split(";") if x.strip()))
        donor = levels["reporters"].get(key)
        if donor is None:
            spec.notes.append(f"reporter_gene {spec.reporter_gene!r} is not among the reporters the corpus can encode; "
                              f"it is treated as not given")
        else:
            report, report_mask = np.asarray(screen_meta["report"][donor], np.float32), 1.0
    row = dict(phenotype=spec.readout_name, canon=spec.readout_class or f"user:{spec.readout_name}", study=spec.study,
               fai="user_screen", n_obs=int(spec.numeric.get("library_size", 0)), **cf)
    row["in_vivo"], row["direction"] = int(cf["in_vivo"]), int(cf["direction"])
    return ScreenFeatures(row=row, cat=cat, num=num, readout_text=readout_text, context=context, report=report,
                          report_mask=report_mask, context_text=ctext, readout_source=readout_source)


def clone_screen(corpus: "Corpus", screen_id: int) -> ScreenFeatures:
    """The stored features of a corpus screen, re-entered as if it were new (used to test the new-screen path)."""
    r = corpus.scr.iloc[int(screen_id)]
    z = corpus.screen_meta
    row = {c: r[c] for c in corpus.scr.columns if c not in ("screen_id",)}
    return ScreenFeatures(row=row, cat=np.asarray(z["cat"][screen_id]), num=np.asarray(z["num"][screen_id]),
                          readout_text=np.asarray(corpus.phf["text"][int(r.pheno_id)], np.float32),
                          context=np.asarray(z["context"][screen_id]), report=np.asarray(z["report"][screen_id]),
                          report_mask=float(z["report_mask"][screen_id]), context_text="", readout_source="")


class Corpus:
    """The corpus tables as the model code loads them, plus the lookup tables of the assets folder."""

    def __init__(self, assets: str | Path):
        self.assets = Path(assets)
        self.up = activate(self.assets)
        df, sz, _, ext, phf, _, scr, fmask = self.up.load()
        assert (scr.screen_id.to_numpy() == np.arange(len(scr))).all()
        self.df = df[["gene_id", "screen_id", "unified_signed", "hit"]].reset_index(drop=True)
        self.sz, self.ext, self.phf, self.scr, self.fmask = sz, ext, phf, scr, fmask
        self.levels = json.loads((self.assets / "features/levels.json").read_text())
        self.genes = pd.read_csv(self.assets / "features/genes.csv")
        self.screen_meta = dict(np.load(self.assets / "features/screen_meta.npz"))
        assert len(scr) == self.levels["n_screens"] == len(self.screen_meta["cat"])
        self.n_screens, self.n_rows = len(scr), len(self.df)

    # ------------------------------------------------------------------ genes
    def map_genes(self, names, organism: str) -> np.ndarray:
        """Gene ids for symbols or Ensembl ids (-1 where unknown). Symbols are matched case-insensitively."""
        sym = {s: i for s, i in zip(self.genes.symbol.astype(str), self.genes.gene_id)}
        ens = {}
        for col in ("ensembl_human", "ensembl_mouse", "ensembl_rat"):
            ens.update({e: i for e, i in zip(self.genes[col], self.genes.gene_id) if isinstance(e, str)})
        out = np.full(len(names), -1, np.int64)
        for j, name in enumerate(names):
            key = str(name).strip()
            hit = ens.get(key.split(".")[0])
            if hit is None:
                hit = sym.get(key.upper())
            if hit is not None:
                out[j] = hit
        return out

    def default_candidates(self, organism: str) -> np.ndarray:
        """Genes measured in at least one prior screen of the same organism."""
        return self.genes.gene_id[self.genes[f"n_screens_{organism}"] > 0].to_numpy(np.int64)

    def gene_label(self, gene_ids, organism: str):
        g = self.genes.set_index("gene_id").loc[np.asarray(gene_ids)]
        return g.symbol.astype(str).to_numpy(), g[f"ensembl_{organism}"].where(g[f"ensembl_{organism}"].notna(), "").to_numpy()

    def describe_screen(self, screen_id: int) -> dict:
        """A corpus screen written the way a user would describe it (for examples and tests)."""
        r = self.scr.iloc[int(screen_id)]
        extra = pd.read_csv(self.assets / "corpus/screen_extra_meta.csv").set_index("screen_id_x").loc[int(screen_id)]
        pheno = pd.read_csv(self.assets / "corpus/pheno_table.csv").set_index("pheno_id").loc[int(r.pheno_id)]
        organism = {v: k for k, v in S.ORGANISMS.items()}[str(r.organism)]
        perturbation = str(r.imode) if str(r.imode) != "other" else ("knock-in" if int(r.direction) > 0 else "RNAi")
        d = dict(study=str(r.study), readout_name=str(r.phenotype), organism=organism, perturbation=perturbation,
                 in_vivo=bool(int(r.in_vivo)), readout_class=str(r.canon))
        d.update({name: str(r[col]) for name, col in S.CATEGORICAL.items()})
        if isinstance(pheno.assay_desc, str) and pheno.assay_desc.strip():
            d["readout_description"] = pheno.assay_desc
        if isinstance(pheno.marker_gene, str) and pheno.marker_gene.strip():
            d["reporter_gene"] = pheno.marker_gene
        for name, col in S.NUMERIC.items():
            v = pd.to_numeric(extra.get(col), errors="coerce")
            if pd.notna(v):
                d[name] = float(v)
        for name, col in S.PROTOCOL_TEXT.items():
            v = extra.get(col)
            if isinstance(v, str) and v.strip() and v.strip().lower() != "nan":
                d[name] = v
        return d

    # ------------------------------------------------------------------ the new screen
    def with_screen(self, feat: ScreenFeatures, anchor_genes, anchor_values, query_genes, device: str,
                    fit_rows=None, context_seed: int = 0) -> "Episode":
        """Append one screen and build the objects the model needs to predict for it.

        anchor_values are in the corpus convention (positive = the gene promotes the readout).
        fit_rows: corpus rows used as prior data (default: all of them).
        """
        up, s = self.up, self.n_screens
        anchor_genes, query_genes = np.asarray(anchor_genes, np.int64), np.asarray(query_genes, np.int64)
        assert not np.intersect1d(anchor_genes, query_genes).size and len(set(anchor_genes)) == len(anchor_genes)
        row = {c: feat.row.get(c, -1 if c.endswith("_id") else "") for c in self.scr.columns}
        new_pheno = len(self.phf["text"])
        row.update(screen_id=s, pheno_id=new_pheno)
        scr = pd.concat([self.scr, pd.DataFrame([row])[list(self.scr.columns)]], ignore_index=True)
        phf = {}
        for k, v in self.phf.items():
            v = np.asarray(v)
            if v.ndim >= 1 and len(v) == new_pheno:
                add = np.zeros((1,) + v.shape[1:], v.dtype)
                if k == "text":
                    add[0] = feat.readout_text
                elif k == "text_mask":
                    add[0] = 1.0
                v = np.concatenate([v, add], 0)
            phf[k] = v
        n_a, n_q = len(anchor_genes), len(query_genes)
        new = pd.DataFrame(dict(gene_id=np.r_[anchor_genes, query_genes], screen_id=s,
                                unified_signed=np.r_[np.asarray(anchor_values, np.float64), np.full(n_q, np.nan)],
                                hit=np.nan))
        df = pd.concat([self.df, new], ignore_index=True)
        sz = dict(self.sz, screen=s + 1)
        z = self.screen_meta
        meta = dict(cat=np.vstack([z["cat"], feat.cat[None]]), cat_sizes=z["cat_sizes"],
                    num=np.vstack([z["num"], feat.num[None]]).astype(np.float32),
                    pheno=np.vstack([z["pheno"], feat.readout_text[None]]).astype(np.float32),
                    pheno_mask=np.r_[z["pheno_mask"], 1.0].astype(z["pheno_mask"].dtype),
                    report=np.vstack([z["report"], feat.report[None]]).astype(np.float32),
                    report_mask=np.r_[z["report_mask"], feat.report_mask].astype(z["report_mask"].dtype),
                    context=np.vstack([z["context"], feat.context[None]]).astype(np.float32))
        assert int(feat.cat.max()) < int(z["cat_sizes"].max()) and all(int(c) < int(k) for c, k in zip(feat.cat, z["cat_sizes"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "screen_meta.npz"
            np.savez(path, **meta)
            screen_meta = up.H.ScreenMeta(device, path=path)
        up.kumo_arm.GENE_FEAT = (self.ext, self.fmask)
        up.R1.RUNG = "3_study_out"                     # prior screens of the same study (if any) are never used
        fit = np.arange(self.n_rows) if fit_rows is None else np.asarray(fit_rows, np.int64)
        assert fit.max() < self.n_rows, "the new screen's own rows cannot be prior data"
        ctx, obsm, hit, hitobs = up.R1.build_context(df, sz, scr, phf, self.ext, self.fmask, fit, int(context_seed))
        elig = (~ctx.BLOCK[s]).cpu().numpy().astype(bool) & obsm.any(0)
        elig[s] = False
        return Episode(corpus=self, scr=scr, phf=phf, thin=df[["gene_id"]], screen=s,
                       anchor_rows=self.n_rows + np.arange(n_a), query_rows=self.n_rows + n_a + np.arange(n_q),
                       anchor_values=np.asarray(anchor_values, np.float64), anchor_genes=anchor_genes,
                       query_genes=query_genes, screen_meta=screen_meta, route=up.AnchorScreenRerouter(ctx, tau=0.1),
                       elig=elig, hit=hit, hitobs=hitobs, n_prior=obsm[:, elig].sum(1))


@dataclass
class Episode:
    """One prediction problem: a target screen, its measured genes, the genes to predict, and the prior screens."""
    corpus: Corpus
    scr: pd.DataFrame
    phf: dict
    thin: pd.DataFrame
    screen: int
    anchor_rows: np.ndarray
    query_rows: np.ndarray
    anchor_values: np.ndarray
    anchor_genes: np.ndarray
    query_genes: np.ndarray
    screen_meta: object
    route: object
    elig: np.ndarray
    hit: np.ndarray
    hitobs: np.ndarray
    n_prior: np.ndarray           # per gene id: number of usable prior screens that measured it

    def standardised_anchors(self):
        y = self.anchor_values
        mu, sd = float(y.mean()), max(float(y.std()), 1e-3)
        return ((y - mu) / sd).astype(np.float32), mu, sd
