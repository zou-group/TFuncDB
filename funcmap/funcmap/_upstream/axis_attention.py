"""Small, leakage-safe row/column attention for whole-screen prediction.

This module deliberately does not inherit from FuncMap.  The predicted value is the row-attention
weighted mean of the same gene's measurements in eligible source screens; there is no kNN input,
prediction residual, gene-ID embedding, MLP trunk, calibration head, or hit head.

The screen coordinates supplied by the trainer factor the exact metadata cosine Gram matrix.  With
the column branch at its zero-output initialization, ``log_feature_scale == 0`` and ``tau == .1``,
the model is exactly the B6 softmax attention estimator.  This is an architectural containment
test, not a B6 prediction fed as a feature: the model itself computes query/key attention and the
weighted value aggregation.  Validation may therefore retain epoch 0 if learning is harmful.

Column attention is source-only.  It summarizes training measurements inside each source screen
and enriches that screen's row-attention key.  The target query never consumes a target-column
summary, because rungs 2b/3/4 have no target values at inference time.  This avoids the train/test
shift in the old ``ATTN_COL`` branch, which was nonzero for training targets and exactly zero for
held target screens.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SourceColumnEncoder(nn.Module):
    """Attention-pool sampled genes within every source screen.

    This is the useful part of the row/column pattern in ``repos/stack``: self-attention over one
    table axis, residual + LayerNorm, then the other axis.  Learnable seed tokens keep cost linear
    in the number of sampled context genes rather than quadratic in all 26,590 genes.
    """

    def __init__(self, gene_feat_dim: int, d_model: int = 32, n_heads: int = 4,
                 n_seeds: int = 2, dropout: float = 0.10) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.gene_proj = nn.Linear(gene_feat_dim, d_model, bias=False)
        self.value_proj = nn.Linear(1, d_model)
        self.no_feature = nn.Parameter(torch.zeros(d_model))
        self.seeds = nn.Parameter(torch.randn(n_seeds, d_model) / math.sqrt(d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model), nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, feat: torch.Tensor, feat_mask: torch.Tensor, gene_id: torch.Tensor,
                value: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(screen_summary, has_context)`` for context arrays shaped ``(S, K)``."""
        gf = feat[gene_id]
        fm = feat_mask[gene_id].unsqueeze(-1)
        token = self.gene_proj(gf) * fm + self.no_feature * (1.0 - fm)
        token = token + self.value_proj(value.unsqueeze(-1))

        has = observed.any(dim=1)
        # MultiheadAttention returns NaN if every key is masked.  Give empty/held screens one
        # harmless zero token, then explicitly zero their summaries afterward.
        safe_observed = observed.clone()
        safe_observed[~has, 0] = True
        token = token * safe_observed.unsqueeze(-1)
        q = self.seeds.unsqueeze(0).expand(token.shape[0], -1, -1)
        a, _ = self.attn(q, token, token, key_padding_mask=~safe_observed,
                         need_weights=False)
        x = self.norm1(q + a)
        x = self.norm2(x + self.ffn(x)).mean(dim=1)
        return x * has.unsqueeze(-1), has


class AxisAttention(nn.Module):
    """Attention-only predictor: source-column attention followed by screen-row attention."""

    def __init__(self, screen_coordinates, gene_features, gene_feature_mask, *,
                 column_dim: int = 32, column_heads: int = 4, column_seeds: int = 2,
                 dropout: float = 0.10, tau: float = 0.10) -> None:
        super().__init__()
        x = torch.as_tensor(screen_coordinates, dtype=torch.float32)
        f = torch.as_tensor(gene_features, dtype=torch.float32)
        fm = torch.as_tensor(gene_feature_mask, dtype=torch.float32).reshape(-1)
        self.register_buffer("screen_x", F.normalize(x, dim=1))
        self.register_buffer("gene_feat", f)
        self.register_buffer("gene_feat_mask", fm)

        # A diagonal shared Q/K metric is intentionally used instead of independent dense q and k
        # towers.  It has O(d), not O(d^2), selector degrees of freedom and remains symmetric PSD.
        self.log_feature_scale = nn.Parameter(torch.zeros(x.shape[1]))
        self.log_tau = nn.Parameter(torch.tensor(float(math.log(tau))))
        self.column = SourceColumnEncoder(
            f.shape[1], d_model=column_dim, n_heads=column_heads,
            n_seeds=column_seeds, dropout=dropout)
        self.column_to_key = nn.Linear(column_dim, x.shape[1], bias=False)
        # Residual in representation space, not prediction space.  Epoch 0 stays the exact row
        # attention control and gradients into this projection are live on the first update.
        nn.init.zeros_(self.column_to_key.weight)

    def set_context(self, values, observed, ctx_gene, ctx_value, ctx_observed) -> None:
        dev = self.screen_x.device
        for name, value, dtype in (
            ("Y", values, torch.float32), ("O", observed, torch.bool),
            ("CTX_G", ctx_gene, torch.long), ("CTX_Y", ctx_value, torch.float32),
            ("CTX_O", ctx_observed, torch.bool),
        ):
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=dev),
                                 persistent=False)

    def set_block(self, block) -> None:
        self.register_buffer("BLOCK", torch.as_tensor(block, dtype=torch.bool,
                                                      device=self.screen_x.device),
                             persistent=False)

    def forward(self, gene: torch.Tensor, screen: torch.Tensor,
                return_attention: bool = False):
        scale = self.log_feature_scale.clamp(-3.0, 3.0).exp()
        base = F.normalize(self.screen_x * scale, dim=1)
        col, has_col = self.column(self.gene_feat, self.gene_feat_mask, self.CTX_G,
                                   self.CTX_Y, self.CTX_O)
        source_key = F.normalize(base + self.column_to_key(col), dim=1)
        query = base[screen]
        tau = self.log_tau.clamp(math.log(0.02), math.log(1.0)).exp()
        score = (query @ source_key.T) / tau

        eligible = self.O[gene] & ~self.BLOCK[screen]
        # A screen without column context cannot have direct observations, but retaining this
        # explicit condition makes the source-only information contract auditable.
        eligible = eligible & has_col.unsqueeze(0)
        covered = eligible.any(dim=1)
        score = score.masked_fill(~eligible, float("-inf"))
        score = torch.where(covered.unsqueeze(1), score, torch.zeros_like(score))
        weight = torch.softmax(score, dim=1) * eligible
        weight = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-9)
        pred = (weight * self.Y[gene]).sum(dim=1)
        if return_attention:
            return pred, covered, weight
        return pred, covered

    def parameter_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, p in self.named_parameters():
            if p.requires_grad:
                key = name.split(".")[0]
                out[key] = out.get(key, 0) + p.numel()
        return out
