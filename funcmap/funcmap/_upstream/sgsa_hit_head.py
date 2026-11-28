"""A minimal hit head over same-gene screen retrieval.

The bi-axial hit experiment established two facts this head is built around:

* hit labels are close to a monotone consequence of effect magnitude (oracle AUROC 0.903 from
  ``|effect|`` alone on non-trivial screens), so a magnitude term must be present; and
* a *direct* significance term still helps, because not all of a screen's calling rule is
  explained by magnitude.

So the logit is a three-parameter combination of a retrieval term and a magnitude term:

    hit_logit(g, s) = w_h * logit(p_retrieved(g, s)) + w_m * (|signed(g, s)| - thr) + b

``p_retrieved`` reuses the *same donor weights* the signed prediction used, applied to source hit
labels instead of source effects, so the two channels cannot disagree about which screens to trust.
Only ``w_h``, ``w_m`` and ``b`` are fitted, on inner-fit rows only.  ``thr`` is a fixed per-screen
quantile of predicted magnitude, not a free parameter, so a screen with no positives cannot drag
the shared coefficients.

Fitting is plain IRLS on at most three columns.  With this few parameters there is no checkpoint to
select and no opportunity to overfit a held study.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def retrieved_hit_probability(weight: np.ndarray, hit: np.ndarray,
                              hit_observed: np.ndarray) -> np.ndarray:
    """Donor-weighted mean of source hit labels, renormalized over donors that HAVE a label.

    A donor that never reported a hit call for this gene must not be read as reporting zero, so the
    weights are renormalized over labelled donors only.  Genes with no labelled donor return NaN.
    """
    weight = np.asarray(weight, np.float64)
    known = np.asarray(hit_observed, bool)
    w = weight * known
    total = w.sum(1)
    out = np.full(len(w), np.nan, np.float64)
    ok = total > 1e-12
    out[ok] = (w[ok] * np.nan_to_num(np.asarray(hit, np.float64))[ok]).sum(1) / total[ok]
    return out


def design_matrix(p_retrieved: np.ndarray, signed_pred: np.ndarray,
                  threshold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the [n, 3] design and a mask of rows where every term is defined."""
    p = np.asarray(p_retrieved, np.float64)
    z = np.asarray(signed_pred, np.float64)
    thr = np.asarray(threshold, np.float64)
    ok = np.isfinite(z) & np.isfinite(thr)
    # A missing retrieval probability is neutral evidence (logit 0), not evidence of absence; the
    # magnitude term still carries the row, which is why those rows are kept rather than dropped.
    lg = np.where(np.isfinite(p), _logit(np.where(np.isfinite(p), p, 0.5)), 0.0)
    X = np.column_stack([lg, np.abs(z) - thr, np.ones(len(z))])
    return X, ok


def screen_threshold(signed_pred: np.ndarray, screen: np.ndarray,
                     quantile: float = 0.9) -> np.ndarray:
    """Per-screen magnitude threshold: a fixed quantile of |predicted effect| in that screen."""
    z = np.abs(np.asarray(signed_pred, np.float64))
    s = np.asarray(screen, np.int64)
    out = np.zeros(len(z), np.float64)
    for value in np.unique(s):
        m = s == value
        x = z[m][np.isfinite(z[m])]
        out[m] = float(np.quantile(x, quantile)) if len(x) else 0.0
    return out


def fit(X: np.ndarray, y: np.ndarray, *, iters: int = 50, ridge: float = 1e-3) -> np.ndarray:
    """Ridge-penalised IRLS logistic fit. Returns the 3-vector of coefficients."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("design and label lengths differ")
    if not np.isin(y[np.isfinite(y)], [0.0, 1.0]).all():
        raise ValueError("hit labels must be binary")
    beta = np.zeros(X.shape[1])
    if len(y) == 0 or len(np.unique(y)) < 2:
        return beta
    penalty = ridge * np.eye(X.shape[1])
    penalty[-1, -1] = 0.0  # never shrink the intercept toward zero prevalence
    for _ in range(int(iters)):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-6, None)
        z = eta + (y - mu) / w
        A = X.T @ (X * w[:, None]) + penalty
        b = X.T @ (w * z)
        try:
            step = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        if np.max(np.abs(step - beta)) < 1e-8:
            beta = step
            break
        beta = step
    return beta


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(X, np.float64) @ np.asarray(beta, np.float64), -30.0, 30.0)


__all__ = ["retrieved_hit_probability", "design_matrix", "screen_threshold", "fit", "predict"]
