"""FuncMap with a GENE-FEATURE MASK. Everything else is tensor/model_funcmap.py unchanged.

Why this exists. 4,059 of 26,590 genes (15.3%) have no external features at all -- they are
single-species symbols matching neither ESM2 table, and STRING/gene-prior are human-only. The v1
loader standardised the whole matrix with `(F - mean) / std`, which maps every one of those
all-zero rows to the SAME non-zero vector (norm 1.69, against a median 13.98 for genes that do have
features). The gene tower therefore received a constant "this gene has no data" vector that is
confounded with species, and it hurt:

    signed rho, imputation      full    latent_only   delta
      human   (95 screens)      0.340      0.397     -0.057
      mouse   (40 screens)      0.277      0.290     -0.013
      rat     (11 screens)      0.141      0.335     -0.195      <- 96% of rat genes have no features

and the per-screen share of feature-less genes correlates with that delta at r = -0.27. Adding the
feature block was making the model WORSE, which is an artefact of the phantom vector rather than a
statement about external features.

The fix mirrors what the readout tower already does with `reporter_mask`: standardise using only the
genes that have features, zero the rest, and multiply the feature branch by a 0/1 mask so a
feature-less gene contributes exactly its latent and nothing else.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as _ckpt

import model_funcmap as _mf                                          # noqa: E402
DM_, DMC_ = _mf.DM, _mf.DMC
from model_funcmap import FuncMap as _FuncMap                       # noqa: E402

# Latent width is a module-level constant in v1. Overriding it here (rather than editing v1) lets
# the capacity question be tested without touching the shipped model.
if int(os.environ.get("FM_DIM", 0)):
    _mf.D = int(os.environ["FM_DIM"])


class FuncMapMasked(_FuncMap):
    """v1 FuncMap + a gene-feature mask, an optional separate hit trunk, and optional explicit
    gene x screen interaction. `tensor/model_funcmap.py` is never modified.

    hit_trunk : the signed and hit heads currently share one trunk, and they contend for it --
                removing the hit BCE gained +0.070 signed rho for only -0.015 AUROC. A separate
                trunk lets both channels keep their capacity instead of trading one for the other.
    interact  : the signed path is `trunk(cat[u_g, ctx])` -- pure concatenation, with no inner
                product anywhere. An MLP over concatenated embeddings approximates a dot product
                badly, which is the operation matrix factorisation uses; `B4_svd_r32` reaches 0.309
                where the concat model reaches 0.202.
                  "dot"      adds w_int * <u_g, wp_obs> to the signed output, OUTSIDE the
                             per-screen affine. Note this leaves the dot term unscaled by alpha_s
                             while the trunk branch is scaled by it, so their relative weight
                             varies across screens by whatever alpha_s happens to be -- an
                             uncontrolled nuisance parameter sitting directly on a rank metric.
                  "dot_in"   alpha_s * (f_sig + w_int * <u_g,wp_obs>) + beta_s -- both branches
                             share the screen's scale, which is the principled placement.
                  "dot_cal"  as dot_in, but w_int is a FIFTH CalibNet output, i.e. per-screen and
                             inferred from psi_s rather than one global scalar.
                  "dot_only" drop the trunk from the SIGNED path entirely: alpha_s*<u_g,wp_obs> +
                             beta_s + gb_sig(g). Rendle et al. 2020 found a tuned dot product beat
                             MLP-based learned similarity, and NeuMF was only competitive when
                             pretrained -- so this asks whether our trunk earns its place at all.
                             (The hit channel still uses the trunk.)
                  "hadamard" feeds u_g * wp_obs into the trunk as extra input
                  "both"     dot + hadamard
    """

    def __init__(self, sz, F, phf, scr, dev, feat_mask=None, hit_trunk=False, interact="",
                 attn_row=0, attn_dim=32, attn_key="pheno", screen_content=False,
                 zero_unseen=False, attn_gene_cond=False, attn_value="additive",
                 attn_target_message=False, knn_input=0, knn_residual=False,
                 attn_col=0, col_induce=32, attn_dense=0,
                 study_gene=0, retrieval="", ret_lowrank=0, ret_dense=0, ret_warm=0,
                 ret_selector_mode="qk", ret_content_only=True, ret_gene_cond=False,
                 ret_calib=False, positive_calib=True, b6_base=0, b6_nfeat=0):
        super().__init__(sz, F, phf, scr, dev)
        m = torch.ones(F.shape[0], 1) if feat_mask is None else \
            torch.tensor(feat_mask, dtype=torch.float32).view(-1, 1)
        self.register_buffer("FEAT_MASK", m)

        self.interact = interact or ""
        self.use_hit_trunk = bool(hit_trunk)
        d = _mf.D
        if self.interact in ("dot", "dot_in", "dot_only", "both"):
            self.w_int = torch.nn.Parameter(torch.zeros(1))   # starts as a no-op, learns its scale
        if self.interact == "dot_only":
            self.w_int = torch.nn.Parameter(torch.ones(1))    # it IS the signed path; 0 would kill it
        if self.interact == "dot_cal":
            # a fifth CalibNet output. Rebuilt here rather than editing v1; the extra column is
            # zero-init so it starts as a no-op exactly like the global scalar would.
            old = self.calibnet
            self.calibnet = torch.nn.Sequential(
                old[0], old[1], torch.nn.Linear(old[2].in_features, 5))
            with torch.no_grad():
                self.calibnet[2].weight[:4] = old[2].weight
                self.calibnet[2].bias[:4] = old[2].bias
                self.calibnet[2].weight[4].zero_(); self.calibnet[2].bias[4].zero_()
            self.study_resid = torch.nn.Embedding(self.study_resid.num_embeddings, 5)
            self.screen_resid = torch.nn.Embedding(self.screen_resid.num_embeddings, 5)
            torch.nn.init.zeros_(self.study_resid.weight)
            torch.nn.init.zeros_(self.screen_resid.weight)
        if self.interact in ("hadamard", "both"):
            # rebuild the trunk's first layer at the wider input width, preserving the rest
            in_dim = self.trunk[0].in_features + d
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(in_dim, 256), torch.nn.ReLU(), torch.nn.Dropout(0.05),
                torch.nn.Linear(256, 128), torch.nn.ReLU())
        # ---- ROW ATTENTION -------------------------------------------------------------------
        # "How did gene g behave in OTHER screens, weighted by how similar those assays are to s?"
        # This is the first mechanism in the model that reads a measured VALUE rather than an
        # identity or a feature, i.e. the learned analogue of B6_knn_meta -- which is the baseline
        # currently beating us on every column-holdout rung.
        #
        # Design follows TabICL/TabICLv2 rather than the additive form: the output is CHAINED into
        # the trunk, not added at the logit, so row context can interact with u_g and ctx_s instead
        # of only offsetting them. Hartford et al.'s exchangeable layer proves additive pooling is
        # maximally expressive for ONE layer, but additive can never express "genes like g behave
        # oddly in screens like s"; TabPFNv2 alternates and TabICL chains for exactly this reason.
        # INDUCTIVE SCREEN CONTENT. w_s = w_p[pheno] + screen_pheno_delta[screen], and
        # screen_pheno_delta is ZERO for any screen never seen in training -- so on rungs 2/3/4 the
        # only screen-specific signal in w_s comes through phi_p, which contains cat/method/pressure/
        # compartment but NOT imode, cell_grp or airr3. Matching imode raises true cross-study
        # agreement from 0.022 to 0.111, so the dot-product interaction <u_g, w_s> is computed
        # against a screen representation missing the strongest transfer predictor. This adds an
        # INDUCTIVE screen term built from those fields; the output layer is zero-init so it starts
        # as an exact no-op.
        # ---- TRANSDUCTIVE-ID MASKING -----------------------------------------------------
        # Any ID-keyed embedding whose ID received NO training rows keeps whatever it was
        # initialised to. `screen_pheno_delta`, `screen_resid` and `study_resid` are zero-init so
        # they already contribute exactly 0. `latent_pheno` is N(0,0.1) but is separately zeroed via
        # `_held`. `latent_gene` is N(0,0.1) and is NOT guarded anywhere -- an unseen gene therefore
        # injects a RANDOM 96-d vector at exactly the moment generalisation is being measured
        # (up to 1,438 genes on rung 3 / Kendirli, 244 on rung 4, 20 on rung 2b).
        # One buffer per ID space, defaulting to "all seen", set per fold by set_seen().
        self.zero_unseen = bool(zero_unseen)
        self.register_buffer("SEEN_GENE", torch.ones(F.shape[0], 1), persistent=False)

        self.screen_content = bool(screen_content)
        if self.screen_content:
            cin = 3 * DM_ + 4 * DMC_ + 1
            self.sc_mlp = torch.nn.Sequential(
                torch.nn.Linear(cin, 128), torch.nn.ReLU(), torch.nn.Linear(128, d))
            torch.nn.init.zeros_(self.sc_mlp[2].weight); torch.nn.init.zeros_(self.sc_mlp[2].bias)

        # ---- kNN AS A FIRST-CLASS INPUT ---------------------------------------------------
        # Ten structural changes have tried to make the network rediscover matrix completion and
        # none beat B6_knn_meta. Handing it the local estimate plus its reliability statistics asks
        # a different question: can gene biology and screen metadata say WHEN to trust that estimate
        # and HOW to correct it? The residual form makes the network predict only the correction.
        self.knn_input = int(knn_input)
        self.knn_residual = bool(knn_residual)
        if self.knn_input:
            self.knn_mlp = torch.nn.Sequential(
                torch.nn.Linear(self.knn_input, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32))
        if self.knn_residual:
            # gate on the kNN base, init 1 so training starts AT the kNN prediction and the network
            # only has to learn the correction.
            self.knn_gate = torch.nn.Parameter(torch.ones(1))

        # ---- COLUMN ATTENTION (ISAB, TabICL-style) -----------------------------------------
        # "How did genes SIMILAR TO g behave in THIS screen?" -- the learned analogue of B5/B7.
        #
        # Only definable when the target column retains training cells (rungs 1/1b/1c). On rungs
        # 2b/3/4 the whole column is held out, so there is nothing to attend over and the branch is
        # masked to exactly zero -- the same reason B5 is undefined there.
        #
        # The column axis runs to 19,559 genes, so full pairwise attention is impossible. TabICL
        # solves exactly this with INDUCING POINTS (ISAB): m learnable vectors summarise the whole
        # column in O(n*m) instead of O(n^2), and the summary is per-SCREEN so it is computed once
        # per forward rather than once per batch element.
        # ---- GENE-NEIGHBOURHOOD DENSIFICATION ---------------------------------------------
        # Row attention currently masks out every source screen where gene g was not measured.
        # That is severe: median 61 screens per gene, but p10 = 5 and 14% of genes appear in fewer
        # than 10 screens, so for those the row context is almost empty.
        #
        # Instead of attending to gene g's own value in screen s', attend to a GENE-NEIGHBOURHOOD
        # estimate of it:  y~[g,s'] = sum_g' a_gene(g,g') * Y[g',s'].  The gene axis DENSIFIES the
        # source screens, the screen axis SELECTS among them. This is "attend to genes in similar
        # screens", and it works even where gene g was never measured in s'.
        #
        # Reuses the per-screen ISAB summary already built for column attention -- the only change
        # is applying it to SOURCE screens instead of the target screen.
        self.attn_dense = int(attn_dense)
        # attn_col CONCATENATES the target column's summary into the trunk. On rungs 2b/3/4 that
        # feature is informative during TRAINING (training screens have columns) and identically
        # ZERO at test (the held column is empty) -- a train/test shift that would teach the model
        # to lean on something it will not have. Densification needs the ISAB summary but NOT that
        # concatenation, so the two flags are kept separate.
        self.attn_col = int(attn_col)
        self.need_induced = int(attn_col or attn_dense)
        self.col_induce = col_induce
        if self.need_induced:
            dc = attn_dim
            self.cq = torch.nn.Linear(d, dc)              # query   <- target gene embedding
            self.ce = torch.nn.Linear(d + 1, dc)          # element <- [u_g' ; measured value]
            self.ind = torch.nn.Parameter(torch.randn(col_induce, dc) * 0.1)   # inducing points
            self.cq_to_d = torch.nn.Linear(dc, d)     # project the column output into gene space
            torch.nn.init.zeros_(self.cq_to_d.weight); torch.nn.init.zeros_(self.cq_to_d.bias)

        self.attn_row = int(attn_row)
        self.attn_dim = attn_dim
        self.attn_key = attn_key
        # KEY WIDTH. "pheno" reproduces the first attempt: the key is the phenotype-tower output
        # w_s only. That output is built from phi_p = [reporter, text, cat_id, method_id,
        # pressure_id, compartment_id] and therefore CANNOT SEE imode, cell_grp or airr3.
        # Measured on cross-study same-readout pairs, matching imode raises true agreement from
        # 0.022 to 0.111 (+0.088) and matching airr3 from 0.055 to 0.126 (+0.070) -- the two
        # strongest predictors of transfer, both absent from the key. Meanwhile `stat` (-0.055) and
        # `cell_grp` (-0.038) are ANTI-predictive, which is why an unweighted metadata cosine scores
        # -0.122 across studies. "psi" hands the raw fields to W_K and lets it learn the weighting
        # instead of inheriting an unweighted average.
        # ---- EXP 1: STUDY x GENE INTERACTION -----------------------------------------------
        # `study_resid` lives only inside CalibNet, which emits per-screen SCALARS and is therefore
        # RANK-PRESERVING: nothing in the signed ranking path can express "this is the Kendirli
        # lab". B6's edge on 2b/4 tracks its same-study attention weight at rho +0.288 (+0.079 when
        # it can retrieve from the same lab vs +0.014 when it cannot), so this is the missing term.
        # Zero-init => a study with no training rows contributes EXACTLY zero, which is what makes
        # the rung-3 prediction ("no change") a real falsification test.
        self.study_gene = int(study_gene)
        if self.study_gene:
            self.study_emb = torch.nn.Embedding(sz["study"], d)
            torch.nn.init.zeros_(self.study_emb.weight)

        kd = d if attn_key == "pheno" else d + 3 * DM_ + 4 * DMC_ + 1

        # ---- EXP 2-5: DIRECT LEARNED SCREEN RETRIEVAL --------------------------------------
        # Retrieve ONLY actual measurements of the SAME gene from eligible source screens, with
        # learned gene-conditioned screen selection plus an explicit relationship bias. This asks
        # whether learned selection beats fixed kNN WITHOUT relying on gene similarity -- which the
        # diagnostics show is dead (ESM2/STRING/latent_gene all ~0 at ranking co-behaving genes).
        self.retrieval = retrieval or ""
        self.ret_lowrank = int(ret_lowrank)
        self.ret_dense = int(ret_dense)
        self.ret_warm = int(ret_warm)
        self.ret_selector_mode = str(ret_selector_mode)
        self.ret_content_only = bool(ret_content_only)
        self.ret_gene_cond = bool(ret_gene_cond)
        self.ret_calib = bool(ret_calib)
        self.positive_calib = bool(positive_calib)
        # ---- B6 AS THE BASE ESTIMATE ------------------------------------------------------
        # signed = y_B6 + delta_theta. The residual output is ZERO-INIT, so step 0 reproduces B6
        # EXACTLY and the model can only be judged on whether its correction adds anything.
        # This is the clean version of the earlier residual test, which was correcting the failed
        # learned retrieval (0.111, i.e. the gene-mean floor) rather than a strong base.
        self.b6_base = int(b6_base)
        if self.b6_base:
            self.b6_mlp = torch.nn.Sequential(
                torch.nn.Linear(b6_nfeat, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32))
        if self.retrieval:
            dr = attn_dim
            # A held screen has no trained `screen_pheno_delta`, whereas every training target does.
            # Using that ID-bearing representation as a query therefore makes selector training
            # transductive and evaluation inductive.  The repaired default uses each screen's fixed
            # B6 cosine profile (length n_screen) as a content-only descriptor.  Gene conditioning is
            # optional and detached from the upstream towers so the selector cannot unlock millions
            # of identity parameters by accident.
            rkd = int(sz["screen"]) if self.ret_content_only else kd
            qd = rkd + (d if self.ret_gene_cond else 0)
            self.tq = torch.nn.Linear(qd, dr)
            self.tk = torch.nn.Linear(rkd, dr)
            self.rel = torch.nn.Linear(5, 1, bias=False)   # same_study/readout/cell/imode/compart
            torch.nn.init.zeros_(self.rel.weight)
            # ---- WARM START AT B6 -------------------------------------------------------
            # Uniform attention over screens IS the gene mean (rho 0.130 vs a 0.122 floor); B6's
            # whole advantage is SHARPNESS -- tau=0.1 concentrates on ~40 of 138 eligible screens
            # and scores 0.186. A learned q.k with default init produces near-identical logits, and
            # a near-uniform softmax over 146 items has a Jacobian of order 1/146, so the gradient
            # that would sharpen it effectively vanishes. That is why pure learned retrieval
            # collapsed to 0.111 -- the gene-mean floor -- rather than "learning being hard".
            #
            # So: start FROM B6's key. log_tau is learnable (init log 0.1, B6's own value) and both
            # learned terms are zero-init, making the model bit-identical to B6 at step 0 and free
            # to sharpen or re-weight from there.
            self.log_tau = torch.nn.Parameter(torch.tensor([float(np.log(0.1))]))
            # Trust region around B6.  q/k keep ordinary non-zero initialisation, but their logits
            # are multiplied by tanh(gate), gate=0.  Step zero is exactly B6 while dL/dgate is live;
            # unlike zeroing both towers this is not a saddle.  q/k begin moving only after the data
            # demonstrate that departing from B6 is useful.
            self.ret_gate = torch.nn.Parameter(torch.zeros(1))
            valid_modes = {"b6", "globals", "qk"}
            if self.ret_selector_mode not in valid_modes:
                raise ValueError(f"ret_selector_mode must be one of {sorted(valid_modes)}, got "
                                 f"{self.ret_selector_mode!r}")
            if self.ret_selector_mode == "b6":
                self.tq.requires_grad_(False); self.tk.requires_grad_(False)
                self.rel.requires_grad_(False); self.log_tau.requires_grad_(False)
                self.ret_gate.requires_grad_(False)
            elif self.ret_selector_mode == "globals":
                self.tq.requires_grad_(False); self.tk.requires_grad_(False)
                self.ret_gate.requires_grad_(False)
            if self.ret_dense:
                self.dense_gate = torch.nn.Parameter(torch.zeros(1))   # starts at pure low-rank
            if self.retrieval == "residual":
                self.retfeat_mlp = torch.nn.Sequential(
                    torch.nn.Linear(6, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32))
        if self.attn_dense:
            # value now sees: source descriptor, the DIRECT value, whether it WAS directly
            # observed, and the gene-neighbourhood estimate. The observed-flag lets the model
            # learn to trust a real measurement over an inferred one.
            self.dense_mlp = torch.nn.Sequential(
                torch.nn.Linear(kd + 2 + attn_dim, 128), torch.nn.ReLU(),
                torch.nn.Linear(128, attn_dim))
        # ---- ITEM 2: GENE-CONDITIONED ATTENTION -------------------------------------------
        # The control computes q from the target screen alone, so EVERY gene in a screen receives
        # the SAME source distribution: a[s,j], i.e. P(source j | target s). What is wanted is
        # P(source j | gene g, target s) -- which gene you are asking about should change which
        # experiments are informative. Conditioning q (and optionally k) on u_g makes a[g,s,j].
        self.attn_gene_cond = bool(attn_gene_cond)
        self.attn_value = attn_value
        self.attn_target_message = bool(attn_target_message)
        if self.attn_row:
            da = attn_dim
            qd = kd + d if self.attn_gene_cond else kd
            self.rq = torch.nn.Linear(qd, da)         # query  <- (u_g ||) target screen descriptor
            self.rk = torch.nn.Linear(qd, da)         # key    <- (u_g ||) source screen descriptor
            self.rv_w = torch.nn.Linear(kd, da)       # additive value part 1 <- source descriptor
            self.rv_y = torch.nn.Linear(1, da)        # additive value part 2 <- the MEASURED value
            # ---- ITEM 3: VALUE FUNCTION -----------------------------------------------------
            # The additive control treats "which experiment" and "what was measured" as separable,
            # but +2 means different things in a CRISPRa proliferation screen and a CRISPRi
            # cytokine screen. These variants let the two interact.
            self.v_proj = torch.nn.Linear(kd, da)     # source context projected into value space
            if self.attn_value == "concat":
                self.v_mlp = torch.nn.Sequential(
                    torch.nn.Linear(kd + 1, 128), torch.nn.ReLU(), torch.nn.Linear(128, da))
            elif self.attn_value == "interaction":
                self.v_mlp = torch.nn.Sequential(
                    torch.nn.Linear(kd + 1 + da, 128), torch.nn.ReLU(), torch.nn.Linear(128, da))
            # ---- ITEM 4: TARGET-CONDITIONAL MESSAGES ----------------------------------------
            # "What does THIS measurement from THIS source imply for THIS gene in THIS target?"
            # Formed per (gene, target, source) BEFORE aggregation, rather than encoding sources
            # independently and letting the trunk reason after the fact.
            if self.attn_target_message:
                self.msg_mlp = torch.nn.Sequential(
                    torch.nn.Linear(d + 2 * kd + 1 + da, 128), torch.nn.ReLU(),
                    torch.nn.Linear(128, da))
            # W_V.[w ; y] is separable into W_V_w.w + W_V_y.y, so this is exactly the concatenated
            # projection but avoids materialising a (B, n_screen, D+1) tensor.
            self.ss_gain = torch.nn.Parameter(torch.zeros(1))
            # scalable softmax (TabICLv2 QASSMax, simplified): our row context ranges 2-121 screens,
            # a 60x spread, and plain softmax fades as context grows. Init 0 => exactly plain
            # softmax at start, so this cannot change the validated baseline before it learns.

        if self.knn_input:
            old = self.trunk
            in_dim = old[0].in_features + 32
            new0 = torch.nn.Linear(in_dim, 256)
            with torch.no_grad():
                new0.weight.zero_(); new0.bias.copy_(old[0].bias)
                new0.weight[:, :old[0].in_features] = old[0].weight
            self.trunk = torch.nn.Sequential(new0, old[1], old[2], old[3], old[4])

        if self.b6_base:
            old = self.trunk
            in_dim = old[0].in_features + 32
            new0 = torch.nn.Linear(in_dim, 256)
            with torch.no_grad():
                new0.weight.zero_(); new0.bias.copy_(old[0].bias)
                new0.weight[:, :old[0].in_features] = old[0].weight
            self.trunk = torch.nn.Sequential(new0, old[1], old[2], old[3], old[4])
            # delta must start at EXACTLY zero
            torch.nn.init.zeros_(self.head_sig[-1].weight); torch.nn.init.zeros_(self.head_sig[-1].bias)

        if self.retrieval == "residual":
            old = self.trunk
            in_dim = old[0].in_features + 32
            new0 = torch.nn.Linear(in_dim, 256)
            with torch.no_grad():
                new0.weight.zero_(); new0.bias.copy_(old[0].bias)
                new0.weight[:, :old[0].in_features] = old[0].weight
            self.trunk = torch.nn.Sequential(new0, old[1], old[2], old[3], old[4])

        if self.attn_col:            # trunk widens ONLY for the concatenated column stream
            old = self.trunk
            in_dim = old[0].in_features + attn_dim
            new0 = torch.nn.Linear(in_dim, 256)
            with torch.no_grad():
                new0.weight.zero_(); new0.bias.copy_(old[0].bias)
                new0.weight[:, :old[0].in_features] = old[0].weight
            self.trunk = torch.nn.Sequential(new0, old[1], old[2], old[3], old[4])

        if self.attn_row:
            old = self.trunk
            in_dim = old[0].in_features + attn_dim
            new0 = torch.nn.Linear(in_dim, 256)
            with torch.no_grad():
                new0.weight.zero_(); new0.bias.copy_(old[0].bias)
                new0.weight[:, :old[0].in_features] = old[0].weight
                # the attention columns start at EXACTLY zero, so at initialisation this model is
                # bit-identical to the configuration that produced rho 0.324. Attention is a strict
                # superset that has to earn its way in, and a failure degrades to the current model.
            self.trunk = torch.nn.Sequential(new0, old[1], old[2], old[3], old[4])

        if self.use_hit_trunk:
            in_dim = self.trunk[0].in_features
            self.trunk_hit = torch.nn.Sequential(
                torch.nn.Linear(in_dim, 256), torch.nn.ReLU(), torch.nn.Dropout(0.05),
                torch.nn.Linear(256, 128), torch.nn.ReLU())

    def set_seen(self, seen_gene_ids, n_gene):
        """Mark which gene IDs occurred in THIS fold's training partition."""
        m = torch.zeros(n_gene, 1)
        m[list(seen_gene_ids)] = 1.0
        dev = next(self.parameters()).device
        self.register_buffer("SEEN_GENE", m.to(dev), persistent=False)

    def set_col_context(self, ctx_g, ctx_y, ctx_m):
        """Per-screen CONTEXT SET for column attention: (n_screen, K) gene ids, values, mask.

        These rows are drawn from TRAINING cells only AND are excluded from the loss by the
        trainer, so a gene can never appear in the summary used to predict itself. That is the
        context/query split TabPFN and TabICL use, and it is the only clean way to share one
        per-screen summary across the batch -- a shared summary cannot drop individual genes.
        """
        dev = next(self.parameters()).device
        self.register_buffer("CTX_G", torch.as_tensor(ctx_g, dtype=torch.long).to(dev), persistent=False)
        self.register_buffer("CTX_Y", torch.as_tensor(ctx_y, dtype=torch.float32).to(dev), persistent=False)
        self.register_buffer("CTX_M", torch.as_tensor(ctx_m, dtype=torch.float32).to(dev), persistent=False)

    def _induced(self):
        """Per-screen ISAB summary A: (n_screen, m, dc). Computed once per forward."""
        cg, cy, cm = self.CTX_G, self.CTX_Y, self.CTX_M          # (S,K)
        lg = self.latent_gene(cg)
        if self.zero_unseen:
            lg = lg * self.SEEN_GENE[cg]
        u_c = lg + self.gene_mlp(self.FEAT[cg]) * self.FEAT_MASK[cg]        # (S,K,D)
        e = self.ce(torch.cat([u_c, cy.unsqueeze(2)], 2))                   # (S,K,dc)
        sc = (self.ind.unsqueeze(0) @ e.transpose(1, 2)) / (self.attn_dim ** 0.5)   # (S,m,K)
        sc = sc.masked_fill(cm.unsqueeze(1) < 0.5, float("-inf"))
        has = (cm.sum(1) > 0)                                               # (S,)
        sc = torch.where(has[:, None, None], sc, torch.zeros_like(sc))
        A = torch.softmax(sc, dim=2) @ e                                    # (S,m,dc)
        return A, has

    def _col_attend(self, u_g, s, A, has):
        """Query the TARGET screen's summary. Zero when that column is held out."""
        As = A[s]                                                           # (B,m,dc)
        q = self.cq(u_g)                                                    # (B,dc)
        w = torch.softmax((As @ q.unsqueeze(2)).squeeze(2) / (self.attn_dim ** 0.5), 1)
        c = (w.unsqueeze(2) * As).sum(1)                                    # (B,dc)
        return c * has[s].float().unsqueeze(1)

    def set_block(self, BLK):
        """BLK[s, j] = 1 if source screen j is INELIGIBLE for target screen s under this rung.

        One matrix, three call sites (`_retrieve`, `_row_attend`, and the b6 feature builder), used
        for TRAINING rows and TEST rows alike. Previously each site removed only the target screen
        itself, so a rung-3 training query could retrieve its own study and a rung-4 training query
        its own readout -- groups the evaluation deletes entirely. Measured with B6's own weighting,
        the training-style pool scores 0.381/0.383 against a fold-aligned 0.121/0.231 on rungs 3/4:
        a -0.259 / -0.151 shift the model was optimising into.
        """
        dev = next(self.parameters()).device
        self.register_buffer("BLK", torch.as_tensor(BLK, dtype=torch.float32).to(dev),
                             persistent=False)

    def _eligible(self, O_g, s):
        """Directly-observed sources minus everything the rung bars for this target screen."""
        e = O_g.clone()
        e.scatter_(1, s.unsqueeze(1), 0.0)                   # never the target screen
        if getattr(self, "BLK", None) is not None:
            e = e * (1.0 - self.BLK[s])                      # ...nor its rung-mates
        return e

    def set_retrieval(self, REL, SAME_STUDY, YLR=None, COS=None):
        dev = next(self.parameters()).device
        self.register_buffer("REL", torch.as_tensor(REL, dtype=torch.float32).to(dev), persistent=False)
        self.register_buffer("SAME_ST", torch.as_tensor(SAME_STUDY, dtype=torch.float32).to(dev), persistent=False)
        if YLR is not None:
            self.register_buffer("YLR", torch.as_tensor(YLR, dtype=torch.float32).to(dev), persistent=False)
        if COS is not None:
            self.register_buffer("COS", torch.as_tensor(COS, dtype=torch.float32).to(dev), persistent=False)

    def _retrieve(self, u_g, g, s, Z_all):
        """y_hat = sum_s' a(g,s,s') * Y[g,s'] over eligible sources. Returns (y, features, mask)."""
        y = self.YV[g]                                       # (B,S) direct, training-only
        odir = self._eligible(self.OM[g], s)
        src, elig = y, odir
        if self.ret_lowrank:
            # a source screen is eligible if it has ANY training data; where gene g is missing we
            # substitute a TRAINING-ONLY low-rank estimate rather than dropping the screen.
            has = self._eligible(
                (self.OM.sum(0) > 0).float().unsqueeze(0).expand_as(odir).clone(), s)
            nd = self.YLR[g]
            if self.ret_dense:
                nd = nd + self.dense_gate * (self._dense_est(u_g) - nd)
            src = torch.where(odir > 0.5, y, nd)
            elig = has
        qin = Z_all[s]
        if self.ret_gene_cond:
            qin = torch.cat([u_g.detach(), qin], 1)
        q = self.tq(qin)
        qk = (q @ self.tk(Z_all).t()) / (self.attn_dim ** 0.5)
        rel = self.rel(self.REL[s]).squeeze(2)
        if self.ret_warm:
            # B6 plus a gated residual.  `globals` learns only temperature/relationships; `b6`
            # freezes those too; `qk` additionally learns a bounded departure from the B6 logits.
            sc = self.COS[s] / self.log_tau.exp().clamp(min=1e-3) + rel
            sc = sc + torch.tanh(self.ret_gate) * qk
        else:
            sc = rel + qk
        sc = sc.masked_fill(elig < 0.5, float("-inf"))
        m = (elig.sum(1) > 0)
        sc = torch.where(m.unsqueeze(1), sc, torch.zeros_like(sc))
        a = torch.softmax(sc, 1) * elig
        a = a / a.sum(1, keepdim=True).clamp(min=1e-9)
        y_ret = (a * src).sum(1)
        if getattr(self, "ret_dump", False):
            # (weights, eligibility, direct-mask, target screen) for retrieval_collapse_diag.py.
            # Detached and off the graph; only enabled by the diagnostic, never during training.
            # NOT `_last_ret` -- forward() overwrites that attribute with (y_ret, retf) three lines
            # after this returns, which silently emptied the dump.
            self._last_ret_w = (a.detach(), elig.detach(), odir.detach(), s.detach())
        ss = self.SAME_ST[s]
        feats = torch.stack([y_ret,
                             odir.sum(1),                                    # n direct sources
                             -(a * (a + 1e-9).log()).sum(1),                 # attention entropy
                             (a * (src - y_ret.unsqueeze(1)) ** 2).sum(1),   # neighbour variance
                             (a * ss).sum(1),                                # weight on same study
                             (odir * ss).sum(1)], 1)                         # n same-study direct
        return y_ret * m.float(), feats, m.float()

    def _dense_est(self, u_g):
        """Gene-neighbourhood estimate for EVERY source screen (exp 5)."""
        A, _ = self._induced()
        qd = self.cq(u_g)
        sc = torch.einsum("bd,smd->bsm", qd, A) / (self.attn_dim ** 0.5)
        ct = torch.einsum("bsm,smd->bsd", torch.softmax(sc, 2), A)
        return ct.mean(2)                                    # (B,S) scalar estimate

    def set_context(self, Y, O):
        """Install the value/mask matrices for THIS fold. Built from TRAINING rows only.

        Because Y/O are constructed from the training indices alone, every leakage case is handled
        by construction rather than by a per-rung blocked list: a held entry has O=0 (rung 1/1b), a
        held column is all-zero (rungs 2/3/4), and a barred study is all-zero (rung 1c). The
        assertion in train_funcmap2 checks this rather than trusting it.
        """
        # set_context is called AFTER .to(DEV), so a plain register_buffer leaves these on CPU
        # while the gene indices are on GPU. Pin them to the device the model already lives on.
        dev = next(self.parameters()).device
        self.register_buffer("YV", torch.as_tensor(Y, dtype=torch.float32).to(dev), persistent=False)
        self.register_buffer("OM", torch.as_tensor(O, dtype=torch.float32).to(dev), persistent=False)

    def _screen_desc(self, W_all):
        """Per-screen descriptor used as the attention query/key."""
        if self.attn_key == "pheno":
            return W_all
        return torch.cat([W_all,
                          self.b_mode(self.s_mode_id), self.b_cell(self.s_cell_id),
                          self.b_airr(self.s_airr_id),
                          self.cal_pressure(self.s_pressure_id), self.cal_stat(self.s_stat_id),
                          self.cal_comp(self.s_compartment_id), self.cal_harv(self.s_harv_id),
                          self.s_invivo_f], 1)

    def _row_attend(self, Z_all, s_desc, g, s, u_g=None, c_col=None, A=None, has=None):
        """Row attention over other screens for this gene. Returns (B, da).

        Shapes: B = batch, S = n_screen (146), da = attention width.

        MEMORY. The gene-conditioned, interaction and message variants all need per-(gene, source)
        tensors of shape (B, S, da). At B=32,768, S=146, da=32 that is 1.5e8 floats = 612 MB EACH in
        fp32, and several are live at once plus their autograd saves -- which OOMs a 10.75 GB GPU.
        Source screens are therefore processed in CHUNKS with gradient checkpointing, so activation
        memory is bounded by one chunk instead of all 146. The training batch is NOT reduced: doing
        that silently would change the objective (batch composition determines how many screens the
        within-screen ranking loss can see) while appearing to be a memory fix.
        """
        CH = int(os.environ.get("FM_ATTN_CHUNK", 16))
        yrow = self.YV[g]                                    # (B, S) measured values, train-only
        odir = self._eligible(self.OM[g], s)                 # (B, S) observed AND rung-eligible
        if self.attn_dense:
            # a source screen is now usable if it has ANY training data, not only if it happens to
            # contain gene g -- that is the whole point of densifying along the gene axis.
            orow = self._eligible(
                has.float().unsqueeze(0).expand(odir.shape[0], -1).clone(), s)
        else:
            orow = odir
        B, S = yrow.shape
        m_row = (orow.sum(1) > 0).float().unsqueeze(1)

        # ---- pass 1: scores. (B,S) is only ~19 MB, but the KEYS are (B,S,da) when gene-
        # conditioned, so build them a chunk at a time and keep only the scores.
        qsrc = u_g if c_col is None else u_g + self.cq_to_d(c_col)         # column output enriches
        if self.attn_gene_cond:
            q = self.rq(torch.cat([qsrc, s_desc], 1))                      # (B, da)
            parts = []
            for c0 in range(0, S, CH):
                Zc = Z_all[c0:c0 + CH]                                     # (C, kd)
                C = Zc.shape[0]
                kc = self.rk(torch.cat([u_g.unsqueeze(1).expand(B, C, u_g.shape[1]),
                                        Zc.unsqueeze(0).expand(B, C, Zc.shape[1])], 2))
                parts.append((kc @ q.unsqueeze(2)).squeeze(2))
            sc = torch.cat(parts, 1) / (self.attn_dim ** 0.5)              # (B, S)
        else:
            q = self.rq(s_desc)
            sc = (q @ self.rk(Z_all).t()) / (self.attn_dim ** 0.5)

        n_ctx = orow.sum(1, keepdim=True).clamp(min=1.0)
        sc = sc * (1.0 + self.ss_gain * torch.log(n_ctx))    # scalable softmax
        sc = sc.masked_fill(orow < 0.5, float("-inf"))
        sc = torch.where(m_row > 0, sc, torch.zeros_like(sc))
        att = torch.softmax(sc, dim=1) * orow                # (B, S)
        self._last_attn = att.detach()                       # for the gene-variation diagnostic

        # ---- pass 2: values, accumulated chunk by chunk so (B,S,da) is never materialised.
        qd = self.cq(u_g) if self.attn_dense else None
        def _chunk_value(Zc, yc, ac, Ac=None, oc=None):
            yj = yc.unsqueeze(2)                                           # (B, C, 1)
            Zb = Zc.unsqueeze(0).expand(yj.shape[0], Zc.shape[0], Zc.shape[1])
            if self.attn_value == "concat":
                V = self.v_mlp(torch.cat([Zb, yj], 2))
            elif self.attn_value == "multiply":
                V = yj * self.v_proj(Zc).unsqueeze(0)
            elif self.attn_value == "interaction":
                zv = self.v_proj(Zc).unsqueeze(0).expand(Zb.shape[0], Zc.shape[0], self.attn_dim)
                V = self.v_mlp(torch.cat([Zb, yj, yj * zv], 2))
            else:
                V = self.rv_w(Zc).unsqueeze(0) + self.rv_y(yj)
            if self.attn_target_message:
                zv = self.v_proj(Zc).unsqueeze(0).expand(Zb.shape[0], Zc.shape[0], self.attn_dim)
                tgt = s_desc.unsqueeze(1).expand(Zb.shape[0], Zc.shape[0], s_desc.shape[1])
                ug = u_g.unsqueeze(1).expand(Zb.shape[0], Zc.shape[0], u_g.shape[1])
                V = self.msg_mlp(torch.cat([ug, tgt, Zb, yj, yj * zv], 2))
            if self.attn_dense:
                # y~[g,s'] for this chunk of source screens, from their ISAB summaries
                sc2 = torch.einsum("bd,smd->bsm", qd, Ac) / (self.attn_dim ** 0.5)
                ctil = torch.einsum("bsm,smd->bsd", torch.softmax(sc2, 2), Ac)   # (B,C,dc)
                V = self.dense_mlp(torch.cat([Zb, yj, oc.unsqueeze(2), ctil], 2))
            return (ac.unsqueeze(2) * V).sum(1)                            # (B, da)

        r = None
        heavy = (self.attn_value != "additive") or self.attn_target_message or self.attn_gene_cond
        heavy = heavy or bool(self.attn_dense)
        for c0 in range(0, S, CH):
            Zc, yc, ac = Z_all[c0:c0 + CH], yrow[:, c0:c0 + CH], att[:, c0:c0 + CH]
            Ac = A[c0:c0 + CH] if self.attn_dense else None
            oc = odir[:, c0:c0 + CH] if self.attn_dense else None
            if heavy and self.training:
                part = _ckpt(_chunk_value, Zc, yc, ac, Ac, oc, use_reentrant=False)
            else:
                part = _chunk_value(Zc, yc, ac, Ac, oc)
            r = part if r is None else r + part
        return r * m_row

    def _calib(self, phi):
        if self.interact != "dot_cal":
            return super()._calib(phi)
        psi = torch.cat([self.cal_mode(self.s_mode_id), self.cal_cell(self.s_cell_id),
                         self.cal_airr(self.s_airr_id), self.cal_pressure(self.s_pressure_id),
                         self.cal_comp(self.s_compartment_id), self.cal_stat(self.s_stat_id),
                         self.cal_harv(self.s_harv_id), self.s_invivo_f, phi[self.s_pheno_id]], 1)
        cal = self.calibnet(psi) + self.study_resid(self.s_study_id) + self.screen_resid.weight
        base = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0], device=cal.device)
        return cal + base

    def forward(self, b):
        phi, phi_rep = self._phi()
        wp = self._pheno_emb(phi, phi_rep, drop_pheno=getattr(self, "_held", None))
        calib = self._calib(phi)
        g = b["gene"]
        feat = self.FEAT[g]
        if self.training and self.gene_feat_drop > 0:
            feat = feat * (torch.rand(feat.shape[0], 1, device=feat.device)
                           > self.gene_feat_drop).float()
        # THE ONE CHANGE: a gene with no external features contributes no feature term at all,
        # rather than a shared phantom vector.
        fm = self.FEAT_MASK[g]
        lg = self.latent_gene(g)
        if self.zero_unseen:
            lg = lg * self.SEEN_GENE[g]          # unseen gene -> contributes EXACTLY zero
        if self.ablate == "latent_only":
            u_g = lg
        elif self.ablate == "feat_only":
            u_g = self.gene_mlp(feat) * fm
        else:
            u_g = lg + self.gene_mlp(feat) * fm
        wp_obs = wp[b["pheno"]] + self.screen_pheno_delta(b["screen"])
        if self.screen_content:
            sc = torch.cat([self.b_mode(self.s_mode_id), self.b_cell(self.s_cell_id),
                            self.b_airr(self.s_airr_id),
                            self.cal_pressure(self.s_pressure_id), self.cal_stat(self.s_stat_id),
                            self.cal_comp(self.s_compartment_id), self.cal_harv(self.s_harv_id),
                            self.s_invivo_f], 1)
            wp_obs = wp_obs + self.sc_mlp(sc)[b["screen"]]
        ctx = torch.cat([wp_obs, self.b_mode(b["mode"]), self.b_cell(b["cell"]),
                         self.b_airr(b["airr"]), b["dir"].unsqueeze(1)], 1)
        trunk_in = torch.cat([u_g, ctx], 1)
        if self.knn_input:
            trunk_in = torch.cat([trunk_in, self.knn_mlp(b["knn"])], 1)
        if self.interact in ("hadamard", "both"):
            trunk_in = torch.cat([trunk_in, u_g * wp_obs], 1)
        c_col = None; A_ind = has_ind = None
        if self.need_induced:
            A_ind, has_ind = self._induced()
        if self.attn_col:
            # STAGE 1 (column). TabICL chains column -> row and TabPFNv2 alternates them; nobody
            # aggregates the two axes additively, because additive can never express "genes like g
            # behave oddly in screens like s". Here the column output ENRICHES the row query below.
            c_col = self._col_attend(u_g, b["screen"], A_ind, has_ind)
            trunk_in = torch.cat([trunk_in, c_col], 1)

        if self.attn_row:
            W_all = wp[self.s_pheno_id] + self.screen_pheno_delta.weight    # (n_screen, D)
            Z_all = self._screen_desc(W_all)                                # (n_screen, kd)
            trunk_in = torch.cat(
                [trunk_in, self._row_attend(Z_all, Z_all[b["screen"]], g, b["screen"],
                                            u_g, c_col, A_ind, has_ind)], 1)
        if self.b6_base:
            trunk_in = torch.cat([trunk_in, self.b6_mlp(b["b6"])], 1)

        y_ret = None
        if self.retrieval:
            if self.ret_content_only:
                # Fixed metadata/text content.  Unlike screen_pheno_delta, this representation is
                # available in exactly the same form for training and wholly unseen test screens.
                Z2 = self.COS
            else:
                W_all2 = wp[self.s_pheno_id] + self.screen_pheno_delta.weight
                Z2 = self._screen_desc(W_all2)
            y_ret, retf, m_ret = self._retrieve(u_g, g, b["screen"], Z2)
            self._last_ret = (y_ret.detach(), retf.detach())
            # Coverage is part of a retrieval estimator's output.  B6 is undefined when no
            # eligible source measured gene g; treating that case as a numeric zero changes both
            # the gene set and the ranking metric.  The trainer uses this mask for validation/test
            # scoring while retaining finite zero values inside the training graph.
            self._last_ret_mask = m_ret.detach()
            if self.retrieval == "residual":
                trunk_in = torch.cat([trunk_in, self.retfeat_mlp(retf)], 1)

        h = self.trunk(trunk_in)
        f_sig = self.head_sig(h).squeeze(1)
        f_hit = self.head_hit(self.trunk_hit(trunk_in) if self.use_hit_trunk else h).squeeze(1)
        cs = calib[b["screen"]]
        a_raw, bt, gm_raw, dl = cs[:, 0], cs[:, 1], cs[:, 2], cs[:, 3]
        # Alpha/gamma are gains, not signed effects.  Leaving alpha unconstrained allowed an
        # unseen screen's calibration network to emit a negative value and reverse every gene in
        # that screen.  That was the dominant apparent "mask penalty" in the 2x2.  A positive link
        # makes calibration rank-preserving by construction.  The legacy form remains available
        # only for explicit reproduction of old runs.
        if self.positive_calib:
            a = torch.nn.functional.softplus(a_raw) + 1e-4
            gm = torch.nn.functional.softplus(gm_raw) + 1e-4
        else:
            a, gm = a_raw, gm_raw
        dot = (u_g * wp_obs).sum(1)
        if self.interact == "dot_only":
            signed = a * (self.w_int * dot) + bt + self.gb_sig(g).squeeze(1)
        elif self.interact == "dot_in":
            signed = a * (f_sig + self.w_int * dot) + bt + self.gb_sig(g).squeeze(1)
        elif self.interact == "dot_cal":
            signed = a * (f_sig + cs[:, 4] * dot) + bt + self.gb_sig(g).squeeze(1)
        else:
            signed = a * f_sig + bt + self.gb_sig(g).squeeze(1)
            if self.interact in ("dot", "both"):
                signed = signed + self.w_int * dot
        if self.b6_base:
            # delta = a*f_sig + beta + gb_sig + w_int*dot, with f_sig zero at init
            signed = b["b6"][:, 0] + signed
        if self.study_gene:
            signed = signed + (u_g * self.study_emb(self.s_study_id[b["screen"]])).sum(1)
        if self.retrieval == "pure":
            # For within-screen Spearman, beta is irrelevant and a positive alpha is exactly rank
            # preserving.  The old unconstrained alpha became negative on whole held groups and
            # reversed their rankings.  Pure retrieval is therefore uncalibrated by default.  The
            # opt-in calibrated form constrains alpha positive and can never reverse a ranking.
            signed = (a * y_ret + bt) if self.ret_calib else y_ret
        elif self.retrieval == "residual":
            signed = y_ret + signed                      # retrieval base + FuncMap correction
        if self.knn_residual:
            signed = self.knn_gate * b["knn"][:, 0] + signed
        hit = gm * f_hit + dl + self.gb_hit(g).squeeze(1)
        return signed, hit
