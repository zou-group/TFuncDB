"""Leakage-safe gene-anchor adaptation for a held-out screen.

The module has two deliberately separate estimators.

``GeneAnchorAttention`` is a classical key/value memory: gene features address the
revealed genes and the values are *only* their measured effects.  At initialization it
is exactly cosine soft-kNN (temperature 0.1), so learning cannot be credited with a
capability that the architecture did not contain.

``HBAnchorAdapter`` learns low-rank gene loadings on source screens.  A new screen has
no free embedding; its latent deviation is inferred in closed form from the revealed
gene residuals.  Gene IDs are never model inputs in either estimator.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneAnchorAttention(nn.Module):
    """Shared-metric attention whose values are target-screen anchor labels only."""

    def __init__(self, gene_features, gene_feature_mask, tau: float = 0.10) -> None:
        super().__init__()
        feat = torch.as_tensor(gene_features, dtype=torch.float32)
        mask = torch.as_tensor(gene_feature_mask, dtype=torch.float32).reshape(-1)
        self.register_buffer("gene_feat", feat)
        self.register_buffer("gene_feat_mask", mask)
        # A shared diagonal Q/K metric has one parameter per external feature and remains
        # symmetric PSD.  Zero is exact raw-feature cosine attention.
        self.log_feature_scale = nn.Parameter(torch.zeros(feat.shape[1]))
        self.no_feature = nn.Parameter(torch.zeros(feat.shape[1]))
        self.log_tau = nn.Parameter(torch.tensor(float(math.log(tau))))

    def keys(self, gene: torch.Tensor) -> torch.Tensor:
        mask = self.gene_feat_mask[gene].unsqueeze(1)
        x = self.gene_feat[gene] * mask + self.no_feature.unsqueeze(0) * (1.0 - mask)
        scale = self.log_feature_scale.clamp(-3.0, 3.0).exp()
        return F.normalize(x * scale, dim=1)

    def forward(self, query_gene: torch.Tensor, support_gene: torch.Tensor,
                support_value: torch.Tensor, return_attention: bool = False):
        if support_gene.numel() == 0:
            raise ValueError("gene-anchor attention requires at least one revealed gene")
        q, k = self.keys(query_gene), self.keys(support_gene)
        tau = self.log_tau.clamp(math.log(0.02), math.log(1.0)).exp()
        weight = torch.softmax((q @ k.T) / tau, dim=1)
        pred = weight @ support_value
        return (pred, weight) if return_attention else pred

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class HBAnchorAdapter(nn.Module):
    """Low-rank hierarchical residual adapter with conjugate test-time inference."""

    def __init__(self, n_screen: int, n_group: int, gene_features,
                 gene_feature_mask, rank: int = 12, hidden: int = 64) -> None:
        super().__init__()
        feat = torch.as_tensor(gene_features, dtype=torch.float32)
        mask = torch.as_tensor(gene_feature_mask, dtype=torch.float32).reshape(-1)
        self.register_buffer("gene_feat", feat)
        self.register_buffer("gene_feat_mask", mask)
        self.rank = int(rank)

        self.phi = nn.Sequential(
            nn.Linear(feat.shape[1], hidden), nn.GELU(), nn.Linear(hidden, rank),
            nn.LayerNorm(rank, elementwise_affine=False),
        )
        # Exact base-model containment at step 0.  Only the final loading layer is zeroed:
        # its gradient is live because the free source-screen z values are nonzero, unlike
        # the old q=0 AND k=0 selector saddle.
        nn.init.zeros_(self.phi[2].weight)
        nn.init.zeros_(self.phi[2].bias)
        self.no_feature_loading = nn.Parameter(torch.zeros(rank))
        self.screen_z = nn.Embedding(n_screen, rank)
        nn.init.normal_(self.screen_z.weight, std=0.05)
        self.group_mu = nn.Embedding(n_group, rank)
        self.group_log_sd = nn.Embedding(n_group, rank)
        nn.init.zeros_(self.group_mu.weight)
        nn.init.zeros_(self.group_log_sd.weight)
        self.log_sigma = nn.Parameter(torch.tensor(0.0))

    def loadings(self, gene: torch.Tensor) -> torch.Tensor:
        mask = self.gene_feat_mask[gene].unsqueeze(1)
        # Do not send the standardized all-zero placeholder through a biased MLP as if it
        # were a biological feature vector.  Featureless genes share one auditable loading.
        return self.phi(self.gene_feat[gene]) * mask + self.no_feature_loading * (1.0 - mask)

    def forward(self, gene: torch.Tensor, screen: torch.Tensor,
                base: torch.Tensor) -> torch.Tensor:
        return base + (self.loadings(gene) * self.screen_z(screen)).sum(1)

    def prior(self, group: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.as_tensor([group], dtype=torch.long, device=self.group_mu.weight.device)
        mu = self.group_mu(idx).squeeze(0)
        # Clamping prevents the Gaussian variance MLE from collapsing for tiny groups.
        var = (2.0 * self.group_log_sd(idx).squeeze(0).clamp(-2.0, 2.0)).exp()
        return mu, var

    def pooling_penalty(self, screen: torch.Tensor,
                        group_of_screen: torch.Tensor) -> torch.Tensor:
        z = self.screen_z(screen)
        group = group_of_screen[screen]
        mu = self.group_mu(group)
        log_sd = self.group_log_sd(group).clamp(-2.0, 2.0)
        var = (2.0 * log_sd).exp()
        return (((z - mu) ** 2) / var + 2.0 * log_sd).sum(1).mean()

    @property
    def sigma2(self) -> torch.Tensor:
        return self.log_sigma.clamp(math.log(0.05), math.log(5.0)).mul(2.0).exp()

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def gaussian_posterior(loadings: torch.Tensor, residual: torch.Tensor,
                       prior_mu: torch.Tensor, prior_var: torch.Tensor,
                       sigma2: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
    """Posterior ``(mean, covariance)`` for one target screen.

    Only finite revealed residuals contribute.  With no usable anchors this returns the
    prior exactly; callers use the unchanged zero-shot base at K=0 to match Figure 3e.
    """
    ok = torch.isfinite(residual)
    p0 = torch.diag(1.0 / prior_var.clamp_min(1e-6))
    precision = p0
    rhs = p0 @ prior_mu
    if bool(ok.any()):
        a, b = loadings[ok], residual[ok]
        noise = torch.as_tensor(sigma2, dtype=a.dtype, device=a.device).clamp_min(1e-6)
        precision = precision + (a.T @ a) / noise
        rhs = rhs + (a.T @ b) / noise
    # Cholesky solve is stable and keeps the operation differentiable for validation tests.
    chol = torch.linalg.cholesky(precision)
    cov = torch.cholesky_inverse(chol)
    return torch.cholesky_solve(rhs.unsqueeze(1), chol).squeeze(1), cov


def hb_predict(base: torch.Tensor, loadings: torch.Tensor,
               posterior_mean: torch.Tensor) -> torch.Tensor:
    return base + loadings @ posterior_mean
