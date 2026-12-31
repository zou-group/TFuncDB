"""Residual gene attention augmented with training-only functional gene latents."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedGeneScreenFactor(nn.Module):
    """Small masked matrix factorizer used for the cross-fitted residual representation."""

    def __init__(self, n_gene: int, n_screen: int, rank: int = 16) -> None:
        super().__init__()
        self.gene = nn.Embedding(n_gene, rank)
        self.screen = nn.Embedding(n_screen, rank)
        self.gene_bias = nn.Embedding(n_gene, 1)
        self.screen_bias = nn.Embedding(n_screen, 1)
        nn.init.normal_(self.gene.weight, std=.05)
        nn.init.normal_(self.screen.weight, std=.05)
        nn.init.zeros_(self.gene_bias.weight); nn.init.zeros_(self.screen_bias.weight)

    def forward(self, gene, screen):
        dot = (self.gene(gene) * self.screen(screen)).sum(1) / math.sqrt(
            self.gene.embedding_dim)
        return dot + self.gene_bias(gene).squeeze(1) + self.screen_bias(screen).squeeze(1)


def fit_residual_factor(gene: np.ndarray, screen: np.ndarray, residual: np.ndarray,
                        n_gene: int, n_screen: int, *, rank: int = 16,
                        steps: int = 800, batch: int = 8192, seed: int = 0,
                        device: str = "cpu") -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit a free rank-``rank`` factor to cross-fitted source residuals and freeze its gene side."""
    gene = np.asarray(gene, np.int64); screen = np.asarray(screen, np.int64)
    residual = np.asarray(residual, np.float32)
    ok = np.isfinite(residual) & (gene >= 0) & (gene < n_gene)
    gene, screen, residual = gene[ok], screen[ok], residual[ok]
    if not len(gene):
        raise ValueError("no finite cross-fitted residuals for factorization")
    count = np.bincount(gene, minlength=n_gene)
    mask = count >= 3
    torch.manual_seed(int(seed)); rng = np.random.RandomState(seed)
    model = MaskedGeneScreenFactor(n_gene, n_screen, rank).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    last = float("nan")
    for _ in range(int(steps)):
        ix = rng.randint(0, len(gene), min(int(batch), len(gene)))
        g = torch.as_tensor(gene[ix], dtype=torch.long, device=device)
        s = torch.as_tensor(screen[ix], dtype=torch.long, device=device)
        y = torch.as_tensor(residual[ix], device=device)
        pred = model(g, s); loss = F.smooth_l1_loss(pred, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step(); last = float(loss.detach())
    latent = model.gene.weight.detach().cpu().numpy().astype(np.float32)
    latent[~mask] = 0.
    audit = {"rank": int(rank), "steps": int(steps), "n_residual": int(len(gene)),
             "n_genes": int(mask.sum()), "last_loss": last,
             "global_rmse": float(np.sqrt(np.mean(residual ** 2)))}
    return latent, mask, audit


class FunctionalLatentResidualAttention(nn.Module):
    """Current biological attention plus optional functional-gene and gene-screen logits.

    Every augmentation is behind a zero-initialized K-specific gate.  Consequently every arm is
    exactly the current correlation-rerouted residual-attention estimator at step zero.
    """

    def __init__(self, gene_features, feature_mask, functional_latent, latent_mask,
                 screen_coordinates, *, n_k: int = 3, use_gene_latent: bool = False,
                 use_screen_latent: bool = False, screen_rank: int = 16,
                 tau: float = .10, second_latent=None, second_mask=None,
                 use_second_gene_latent: bool = False) -> None:
        super().__init__()
        feat = torch.as_tensor(gene_features, dtype=torch.float32)
        latent = torch.as_tensor(functional_latent, dtype=torch.float32)
        if feat.shape[0] != latent.shape[0]:
            raise ValueError("feature and functional-latent gene axes differ")
        self.register_buffer("gene_feat", feat)
        self.register_buffer("gene_mask", torch.as_tensor(
            feature_mask, dtype=torch.float32).reshape(-1))
        self.register_buffer("functional_latent", latent)
        self.register_buffer("latent_mask", torch.as_tensor(
            latent_mask, dtype=torch.float32).reshape(-1))
        self.register_buffer("screen_x", F.normalize(torch.as_tensor(
            screen_coordinates, dtype=torch.float32), dim=1))
        self.use_gene_latent = bool(use_gene_latent)
        self.use_screen_latent = bool(use_screen_latent)

        # A second gene-latent block carries an independently-derived representation (e.g. the old
        # 96-D outcome-trained latent alongside the rank-16 residual factor).  It is kept as its own
        # block rather than concatenated so each keeps its own coverage mask and its own gate; a
        # concatenated cosine would let the wider block dominate purely by dimension count.
        self.use_second_gene_latent = bool(use_second_gene_latent)
        if second_latent is None:
            second = torch.zeros((feat.shape[0], 1), dtype=torch.float32)
            second_m = torch.zeros(feat.shape[0], dtype=torch.float32)
        else:
            second = torch.as_tensor(second_latent, dtype=torch.float32)
            second_m = torch.as_tensor(second_mask, dtype=torch.float32).reshape(-1)
            if second.shape[0] != feat.shape[0] or second_m.numel() != feat.shape[0]:
                raise ValueError("second-latent gene axis differs from the feature gene axis")
        self.register_buffer("second_latent", second)
        self.register_buffer("second_mask", second_m)

        self.log_feature_scale = nn.Parameter(torch.zeros(feat.shape[1]))
        self.no_feature = nn.Parameter(torch.zeros(feat.shape[1]))
        self.log_tau = nn.Parameter(torch.tensor(float(math.log(tau))))
        self.residual_gate = nn.Parameter(torch.zeros(int(n_k)))
        self.gene_latent_gate = nn.Parameter(torch.zeros(int(n_k)))
        self.screen_latent_gate = nn.Parameter(torch.zeros(int(n_k)))
        self.second_gene_latent_gate = nn.Parameter(torch.zeros(int(n_k)))
        if not self.use_gene_latent:
            self.gene_latent_gate.requires_grad_(False)
        if not self.use_screen_latent:
            self.screen_latent_gate.requires_grad_(False)
        if not self.use_second_gene_latent:
            self.second_gene_latent_gate.requires_grad_(False)
        if self.use_screen_latent:
            self.gene_to_screen_query = nn.Linear(latent.shape[1], screen_rank, bias=False)
            self.screen_to_key = nn.Linear(self.screen_x.shape[1], screen_rank, bias=False)

    def biological_keys(self, gene):
        mask = self.gene_mask[gene].unsqueeze(1)
        x = self.gene_feat[gene] * mask + self.no_feature.unsqueeze(0) * (1. - mask)
        return F.normalize(x * self.log_feature_scale.clamp(-3., 3.).exp(), dim=1)

    def latent_keys(self, gene):
        return F.normalize(self.functional_latent[gene], dim=1) * self.latent_mask[gene].unsqueeze(1)

    def second_latent_keys(self, gene):
        return F.normalize(self.second_latent[gene], dim=1) * self.second_mask[gene].unsqueeze(1)

    def gene_attention(self, query_gene, support_gene, support_residual, k_slot: int,
                       return_attention: bool = False):
        q, k = self.biological_keys(query_gene), self.biological_keys(support_gene)
        tau = self.log_tau.clamp(math.log(.02), math.log(1.)).exp()
        logits = (q @ k.T) / tau
        if self.use_gene_latent:
            ql, kl = self.latent_keys(query_gene), self.latent_keys(support_gene)
            valid = (self.latent_mask[query_gene].unsqueeze(1) *
                     self.latent_mask[support_gene].unsqueeze(0))
            latent_score = (ql @ kl.T) / .10
            logits = logits + torch.tanh(self.gene_latent_gate[int(k_slot)]) * latent_score * valid
        if self.use_second_gene_latent:
            q2, k2 = self.second_latent_keys(query_gene), self.second_latent_keys(support_gene)
            valid2 = (self.second_mask[query_gene].unsqueeze(1) *
                      self.second_mask[support_gene].unsqueeze(0))
            second_score = (q2 @ k2.T) / .10
            logits = logits + torch.tanh(
                self.second_gene_latent_gate[int(k_slot)]) * second_score * valid2
        valid_residual = torch.isfinite(support_residual).reshape(-1)
        logits = logits.masked_fill(~valid_residual.unsqueeze(0), float("-inf"))
        if bool(valid_residual.any()):
            weight = torch.softmax(logits, 1)
            correction = weight @ torch.nan_to_num(support_residual.reshape(-1))
        else:
            weight = torch.zeros_like(logits)
            correction = torch.zeros(len(query_gene), dtype=logits.dtype, device=logits.device)
        return (correction, weight) if return_attention else correction

    def screen_predict(self, rerouter, query_gene, screen: int, support_gene,
                       support_value, beta: float, k_slot: int,
                       return_attention: bool = False):
        """Correlation-rerouted same-gene retrieval plus an optional gene×donor logit."""
        if not self.use_screen_latent:
            return rerouter.predict(query_gene, screen, support_gene, support_value, beta,
                                    return_attention=return_attention)
        query_gene = query_gene.to(self.gene_feat.device, torch.long)
        with torch.no_grad():
            concordance, count = rerouter.donor_concordance(
                int(screen), support_gene, support_value)
            meta = rerouter.model.screen_x
            shared = (meta[int(screen)] @ meta.T) / .10 + float(beta) * concordance
            eligible = (rerouter.model.O[query_gene] &
                        ~rerouter.model.BLOCK[int(screen)].unsqueeze(0))
        q = self.gene_to_screen_query(self.latent_keys(query_gene))
        key = self.screen_to_key(self.screen_x)
        score = (q @ key.T) / math.sqrt(key.shape[1])
        score = score * self.latent_mask[query_gene].unsqueeze(1)
        logits = shared.unsqueeze(0) + torch.tanh(
            self.screen_latent_gate[int(k_slot)]) * score
        covered = eligible.any(1)
        logits = logits.masked_fill(~eligible, float("-inf"))
        logits = torch.where(covered.unsqueeze(1), logits, torch.zeros_like(logits))
        weight = torch.softmax(logits, 1) * eligible
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-9)
        pred = (weight * rerouter.model.Y[query_gene]).sum(1)
        pred = torch.where(covered, pred, torch.full_like(pred, float("nan")))
        if return_attention:
            return pred, covered, weight, concordance, count
        return pred, covered

    def forward(self, query_gene, support_gene, support_residual, query_base,
                k_slot: int, return_attention: bool = False):
        out = self.gene_attention(query_gene, support_gene, support_residual,
                                  k_slot, return_attention)
        correction, weight = out if return_attention else (out, None)
        pred = query_base + torch.tanh(self.residual_gate[int(k_slot)]) * correction
        pred = torch.where(torch.isfinite(query_base), pred,
                           torch.full_like(pred, float("nan")))
        return (pred, weight) if return_attention else pred

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
