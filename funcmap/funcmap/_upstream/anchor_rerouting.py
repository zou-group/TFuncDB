"""Anchor-calibrated same-gene screen retrieval.

The zero-shot prior is exactly the epoch-0 AxisAttention/B6 estimator.  Revealed
target genes do not become values for query genes.  They only score how faithfully
each eligible source screen reproduces the target anchor profile, and that score is
added to the fixed metadata retrieval logit.

For target screen ``s`` and source screen ``j``::

    logit(s, j) = cosine(metadata_s, metadata_j) / tau
                  + beta_K * shrunk_corr(anchor_s, anchor_j)

The final value remains the same gene measured in source screens.  Thus beta=0 is
bit-identical to B6 and missing anchor measurements are neutral rather than being
mistaken for agreement.
"""
from __future__ import annotations

import torch


class AnchorScreenRerouter:
    """Inference-only adapter around an untrained ``AxisAttention`` instance."""

    def __init__(self, axis_model, prior_count: float = 10.0, tau: float = 0.10) -> None:
        self.model = axis_model
        self.prior_count = float(prior_count)
        # Donor-softmax temperature. 0.10 is the published default and every finalized result used
        # it; it is exposed only so it can be swept on inner-validation folds.
        self.tau = float(tau)
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        # This experiment is deliberately tied to exact epoch-0 B6.  A learned key
        # or temperature would confound anchor rerouting with the failed live selector.
        if not torch.equal(axis_model.log_feature_scale.detach(),
                           torch.zeros_like(axis_model.log_feature_scale)):
            raise ValueError("anchor rerouting requires the exact B6 feature metric")
        if not torch.equal(axis_model.column_to_key.weight.detach(),
                           torch.zeros_like(axis_model.column_to_key.weight)):
            raise ValueError("anchor rerouting requires the exact B6 source keys")

    @torch.no_grad()
    def donor_concordance(self, screen: int, support_gene: torch.Tensor,
                          support_value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reliability-shrunk Pearson concordance and anchor overlap per donor.

        Pearson correlation is computed separately for every source screen on only
        the revealed genes observed in that source.  Fewer than three shared anchors
        yields the neutral score zero.  ``n/(n+prior_count)`` shrinks noisy small-K
        correlations toward the metadata prior.
        """
        n_screen = self.model.Y.shape[1]
        if support_gene.numel() == 0:
            z = torch.zeros(n_screen, dtype=self.model.Y.dtype,
                            device=self.model.Y.device)
            return z, z.to(torch.long)
        gene = support_gene.to(device=self.model.Y.device, dtype=torch.long)
        target = support_value.to(device=self.model.Y.device,
                                  dtype=self.model.Y.dtype).reshape(-1, 1)
        if gene.numel() != target.shape[0]:
            raise ValueError("support genes and values have different lengths")
        finite = torch.isfinite(target)
        observed = self.model.O[gene] & finite
        observed = observed & ~self.model.BLOCK[int(screen)].unsqueeze(0)
        mask = observed.to(self.model.Y.dtype)
        count = observed.sum(0)
        denom = count.clamp_min(1).to(self.model.Y.dtype)
        source = self.model.Y[gene]

        mean_t = (target * mask).sum(0) / denom
        mean_s = (source * mask).sum(0) / denom
        dt = (target - mean_t.unsqueeze(0)) * mask
        ds = (source - mean_s.unsqueeze(0)) * mask
        cov = (dt * ds).sum(0)
        scale = torch.sqrt((dt.square().sum(0) * ds.square().sum(0)).clamp_min(1e-12))
        corr = cov / scale
        reliable = count >= 3
        corr = torch.where(reliable, corr, torch.zeros_like(corr))
        shrink = count.to(corr.dtype) / (count.to(corr.dtype) + self.prior_count)
        return corr.clamp(-1.0, 1.0) * shrink, count

    @torch.no_grad()
    def predict(self, query_gene: torch.Tensor, screen: int,
                support_gene: torch.Tensor, support_value: torch.Tensor,
                beta: float, return_attention: bool = False):
        """Predict query genes from same-gene source values with calibrated donors."""
        query_gene = query_gene.to(device=self.model.Y.device, dtype=torch.long)
        concordance, count = self.donor_concordance(
            int(screen), support_gene, support_value)
        base = self.model.screen_x
        meta_logit = (base[int(screen)] @ base.T) / self.tau
        score = meta_logit + float(beta) * concordance

        eligible = self.model.O[query_gene] & ~self.model.BLOCK[int(screen)].unsqueeze(0)
        covered = eligible.any(1)
        logits = score.unsqueeze(0).expand(query_gene.numel(), -1)
        logits = logits.masked_fill(~eligible, float("-inf"))
        logits = torch.where(covered.unsqueeze(1), logits, torch.zeros_like(logits))
        weight = torch.softmax(logits, 1) * eligible
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-9)
        pred = (weight * self.model.Y[query_gene]).sum(1)
        pred = torch.where(covered, pred, torch.full_like(pred, float("nan")))
        if return_attention:
            return pred, covered, weight, concordance, count
        return pred, covered
