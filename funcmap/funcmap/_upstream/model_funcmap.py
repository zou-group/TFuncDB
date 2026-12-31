"""FuncMap model: inductive gene tower + inductive phenotype tower + content-based (inductive) calibration.
Everything = latent/residual + MLP(content features), so unseen genes/phenotypes/screens generalize.

Shapes: gene feats F (n_gene, nfeat); phenotype feats (reporter 5120, text 768, 4 attr-id vectors);
per-screen metadata buffers. forward() precomputes pheno_emb (n_pheno,D) and calib (n_screen,4) once, then
gathers per-obs. See plan v3 (FuncMap) for the equation.
"""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn

D, DM, DMC, S = 96, 16, 8, 32          # latent / biology-ctx / calib-content / stream dims


class FuncMap(nn.Module):
    def __init__(self, sz, F, phf, scr, dev):
        """sz: sizes dict; F: (n_gene,nfeat) gene features; phf: dict of pheno-feature arrays;
        scr: dict of per-screen id arrays (len n_screen)."""
        super().__init__()
        ng, npn, nsc = sz["gene"], sz["pheno"], sz["screen"]
        self.register_buffer("FEAT", torch.tensor(F, dtype=torch.float32))
        # pheno feature buffers
        self.register_buffer("ph_rep", torch.tensor(phf["reporter"], dtype=torch.float32))
        self.register_buffer("ph_repm", torch.tensor(phf["reporter_mask"], dtype=torch.float32).unsqueeze(1))
        self.register_buffer("ph_txt", torch.tensor(phf["text"], dtype=torch.float32))
        self.register_buffer("ph_txtm", torch.tensor(phf["text_mask"], dtype=torch.float32).unsqueeze(1))
        for k in ("cat_id", "method_id", "pressure_id", "compartment_id"):
            self.register_buffer("ph_" + k, torch.tensor(phf[k], dtype=torch.long))
        # per-screen metadata buffers
        for k in ("pheno_id", "study_id", "mode_id", "cell_id", "airr_id", "pressure_id",
                  "stat_id", "compartment_id", "harv_id", "in_vivo"):
            self.register_buffer("s_" + k, torch.tensor(scr[k], dtype=torch.long))
        self.register_buffer("s_invivo_f", torch.tensor(scr["in_vivo"], dtype=torch.float32).unsqueeze(1))

        # --- gene tower ---
        self.latent_gene = nn.Embedding(ng, D); nn.init.normal_(self.latent_gene.weight, std=0.1)
        self.gene_mlp = nn.Sequential(nn.Linear(F.shape[1], 128), nn.ReLU(), nn.Linear(128, D))

        # --- phenotype tower (streams -> phi -> w_p) ---
        self.readout_proj = nn.Linear(self.ph_rep.shape[1], S)           # reporter 5120 -> 32
        self.text_proj = nn.Linear(self.ph_txt.shape[1], S)              # PubMedBERT 768 -> 32
        self.attr_cat = nn.Embedding(sz["category"], DMC); self.attr_method = nn.Embedding(sz["method"], DMC)
        self.attr_pressure = nn.Embedding(sz["pressure"], DMC); self.attr_comp = nn.Embedding(sz["compartment"], DMC)
        self.attr_mlp = nn.Sequential(nn.Linear(4 * DMC, S), nn.ReLU())
        phi_dim = S + S + S + 2                                          # rep + attr + text + 2 masks
        self.pheno_tower = nn.Sequential(nn.Linear(phi_dim, 128), nn.ReLU(), nn.Linear(128, D))
        self.skip = nn.Linear(S, D)                                     # reporter-gene prior residual
        self.latent_pheno = nn.Embedding(npn, D); nn.init.normal_(self.latent_pheno.weight, std=0.1)

        # --- content calibration CalibNet(psi_s) -> 4 knobs ---
        self.cal_mode = nn.Embedding(sz["mode"], DMC); self.cal_cell = nn.Embedding(sz["cell"], DMC)
        self.cal_airr = nn.Embedding(sz["airr"], DMC); self.cal_pressure = nn.Embedding(sz["pressure"], DMC)
        self.cal_comp = nn.Embedding(sz["compartment"], DMC); self.cal_stat = nn.Embedding(sz["stat"], DMC)
        self.cal_harv = nn.Embedding(sz["harv"], DMC)
        psi_dim = 7 * DMC + 1 + phi_dim
        self.calibnet = nn.Sequential(nn.Linear(psi_dim, 128), nn.ReLU(), nn.Linear(128, 4))
        self.study_resid = nn.Embedding(sz["study"], 4); nn.init.zeros_(self.study_resid.weight)
        self.screen_resid = nn.Embedding(nsc, 4); nn.init.zeros_(self.screen_resid.weight)

        # --- biology context embeds (SEPARATE from calib content) + heads + gene biases ---
        self.b_mode = nn.Embedding(sz["mode"], DM); self.b_cell = nn.Embedding(sz["cell"], DM)
        self.b_airr = nn.Embedding(sz["airr"], DM)
        for e in (self.b_mode, self.b_cell, self.b_airr):
            nn.init.normal_(e.weight, std=0.1)
        ctx_dim = D + 3 * DM + 1
        self.trunk = nn.Sequential(nn.Linear(D + ctx_dim, 256), nn.ReLU(), nn.Dropout(0.05), nn.Linear(256, 128), nn.ReLU())
        self.head_sig = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_hit = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.gb_sig = nn.Embedding(ng, 1); nn.init.zeros_(self.gb_sig.weight)
        self.gb_hit = nn.Embedding(ng, 1); nn.init.zeros_(self.gb_hit.weight)
        # per-screen phenotype-delta (zero by default; FEW-SHOT fits this to adapt the readout ranking to one screen)
        self.screen_pheno_delta = nn.Embedding(nsc, D); nn.init.zeros_(self.screen_pheno_delta.weight)
        self.pheno_drop = 0.5       # phenotype-dropout prob (train)
        self.gene_feat_drop = 0.0   # gene-feature-dropout prob (train; set >0 for cold-start)
        self.ablate = "full"        # full | latent_only (no features) | feat_only (no latent)

    # ---- phi_p for all phenotypes (n_pheno, phi_dim) ----
    def _phi(self):
        phi_rep = self.readout_proj(self.ph_rep) * self.ph_repm
        phi_attr = self.attr_mlp(torch.cat([self.attr_cat(self.ph_cat_id), self.attr_method(self.ph_method_id),
                                            self.attr_pressure(self.ph_pressure_id), self.attr_comp(self.ph_compartment_id)], 1))
        phi_txt = self.text_proj(self.ph_txt) * self.ph_txtm
        return torch.cat([phi_rep, phi_attr, phi_txt, self.ph_repm, self.ph_txtm], 1), phi_rep

    # ---- w_p (n_pheno, D) ----
    def _pheno_emb(self, phi, phi_rep, drop_pheno=None):
        latp = self.latent_pheno.weight
        if self.training and self.pheno_drop > 0:
            keep = (torch.rand(latp.shape[0], 1, device=latp.device) > self.pheno_drop).float()
            latp = latp * keep
        if drop_pheno is not None:                      # eval: force zero-shot for held phenotypes
            latp = latp.clone(); latp[drop_pheno] = 0.0
        tower = self.pheno_tower(phi) + self.skip(phi_rep) * self.ph_repm
        if self.ablate == "latent_only":               # pure DB factorization, no external features
            return latp
        if self.ablate == "feat_only":                 # external features only, no learned latent
            return tower
        return latp + tower

    # ---- calibration (n_screen, 4): alpha,beta,gamma,delta ----
    def _calib(self, phi):
        psi = torch.cat([self.cal_mode(self.s_mode_id), self.cal_cell(self.s_cell_id), self.cal_airr(self.s_airr_id),
                         self.cal_pressure(self.s_pressure_id), self.cal_comp(self.s_compartment_id),
                         self.cal_stat(self.s_stat_id), self.cal_harv(self.s_harv_id),
                         self.s_invivo_f, phi[self.s_pheno_id]], 1)
        cal = self.calibnet(psi) + self.study_resid(self.s_study_id) + self.screen_resid.weight
        base = torch.tensor([1.0, 0.0, 1.0, 0.0], device=cal.device)
        return cal + base                               # (n_screen,4)

    def forward(self, b):
        phi, phi_rep = self._phi()
        wp = self._pheno_emb(phi, phi_rep, drop_pheno=getattr(self, "_held", None))
        calib = self._calib(phi)                        # (n_screen,4)
        g = b["gene"]
        feat = self.FEAT[g]
        if self.training and self.gene_feat_drop > 0:
            feat = feat * (torch.rand(feat.shape[0], 1, device=feat.device) > self.gene_feat_drop).float()
        if self.ablate == "latent_only":
            u_g = self.latent_gene(g)
        elif self.ablate == "feat_only":
            u_g = self.gene_mlp(feat)
        else:
            u_g = self.latent_gene(g) + self.gene_mlp(feat)
        wp_obs = wp[b["pheno"]] + self.screen_pheno_delta(b["screen"])   # delta=0 unless few-shot-fit
        ctx = torch.cat([wp_obs, self.b_mode(b["mode"]), self.b_cell(b["cell"]),
                         self.b_airr(b["airr"]), b["dir"].unsqueeze(1)], 1)
        h = self.trunk(torch.cat([u_g, ctx], 1))
        f_sig = self.head_sig(h).squeeze(1); f_hit = self.head_hit(h).squeeze(1)
        cs = calib[b["screen"]]
        a, bt, gm, dl = cs[:, 0], cs[:, 1], cs[:, 2], cs[:, 3]
        signed = a * f_sig + bt + self.gb_sig(g).squeeze(1)
        hit = gm * f_hit + dl + self.gb_hit(g).squeeze(1)
        return signed, hit


def to_dev(df, idx, dev):
    gg = lambda c: torch.tensor(df[c].values[idx], device=dev)
    return {"gene": gg("gene_id"), "screen": gg("screen_id"), "pheno": gg("pheno_id"),
            "mode": gg("mode_id"), "cell": gg("cell_id"), "airr": gg("airr_id"),
            "dir": torch.tensor(df["direction"].values[idx], dtype=torch.float32, device=dev)}
