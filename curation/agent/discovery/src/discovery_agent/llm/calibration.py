"""Calibrated relevance ranking (Option C).

Both the deterministic lexical score and the LLM screen-relevance verdict are folded into a
single calibrated probability::

    P(hit) = sigmoid(intercept + w_det*det_score + w_confirm*llm_confirm
                     + w_reject*llm_reject + w_confidence*signed_confidence)

This puts examined and *unexamined* candidates on one comparable scale: a candidate the LLM never
read simply carries ``llm_confirm = llm_reject = 0``, so it ranks on its calibrated deterministic
score alone. Consequences (the merge semantics):

- Deterministic-high papers (never examined, since the LLM only reads the ambiguity band) keep a
  high P(hit) from ``w_det`` and are *not* perturbed by any arbitrary additive constant.
- An LLM-confirmed ambiguity-band paper gains ``w_confirm`` logits and can rise above an
  unexamined high paper *to the extent the calibration says reading-confirmation is worth it* —
  not by a hand-picked +5.
- An LLM-rejected paper loses ``w_reject`` logits and sinks.

Default coefficients are hand-set to be monotonic and sensible before any fitting. The
``discovery-agent calibrate`` command learns them from a labelled run (gold set) and writes
``config/relevance_calibration.json``; this module loads that file when present.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

# Feature order is fixed and shared by predict + fit.
FEATURE_NAMES = ("det_score", "llm_confirm", "llm_reject", "signed_confidence")


@dataclass
class CalibrationModel:
    """Logistic coefficients for the calibrated P(hit) ranking."""

    intercept: float = -1.386
    w_det: float = 0.277
    w_confirm: float = 3.0
    w_reject: float = -4.0
    w_confidence: float = 0.0

    @classmethod
    def from_mapping(cls, m: dict[str, Any]) -> "CalibrationModel":
        known = {k: float(m[k]) for k in cls().__dict__ if k in m}
        return cls(**known)

    def logit(self, det_score: float, confirm: float, reject: float, signed_conf: float) -> float:
        return (
            self.intercept
            + self.w_det * det_score
            + self.w_confirm * confirm
            + self.w_reject * reject
            + self.w_confidence * signed_conf
        )

    def probability(self, det_score: float, confirm: float, reject: float, signed_conf: float) -> float:
        return _sigmoid(self.logit(det_score, confirm, reject, signed_conf))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def verdict(judgment: Optional[dict]) -> Optional[bool]:
    """Map an LLM judgment dict to True (screen) / False (not) / None (uncertain / unexamined)."""
    if not judgment:
        return None
    rel = judgment.get("relevant")
    if isinstance(rel, str):
        rel = rel.strip().lower()
    if rel in ("yes", "true", True) or judgment.get("is_screen") in (True, "true"):
        return True
    if rel in ("no", "false", False):
        return False
    return None


def candidate_features(candidate) -> tuple[float, float, float, float]:
    """(det_score, llm_confirm, llm_reject, signed_confidence) for a scored candidate.

    A candidate the LLM never examined has confirm = reject = signed_confidence = 0.
    """
    det = float(getattr(candidate, "relevance_score", 0.0) or 0.0)
    is_screen = getattr(candidate, "llm_is_screen", None)
    rel = getattr(candidate, "llm_relevant", None)
    conf = getattr(candidate, "llm_confidence", None)
    v = verdict({"relevant": rel, "is_screen": is_screen}) if (rel is not None or is_screen is not None) else None
    confirm = 1.0 if v is True else 0.0
    reject = 1.0 if v is False else 0.0
    signed = 0.0
    if conf is not None and v is not None:
        signed = float(conf) * (1.0 if v else -1.0)
    return det, confirm, reject, signed


def predict(model: CalibrationModel, candidate) -> float:
    return model.probability(*candidate_features(candidate))


def load_model(cfg) -> CalibrationModel:
    """Load fitted coefficients from disk if present, else fall back to config defaults."""
    feat = (cfg.llm.get("features", {}) or {}).get("relevance_classifier", {}) or {}
    cal = feat.get("calibration", {}) or {}
    path_name = cal.get("coefficients_path")
    if path_name:
        path = Path(cfg.base_dir) / "config" / path_name if not Path(path_name).is_absolute() else Path(path_name)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return CalibrationModel.from_mapping(data.get("coefficients", data))
            except (json.JSONDecodeError, OSError, ValueError):
                pass
    return CalibrationModel.from_mapping(cal.get("defaults", {}) or {})


def save_model(path: Path, model: CalibrationModel, metadata: Optional[dict] = None) -> None:
    payload: dict[str, Any] = {"coefficients": asdict(model)}
    if metadata:
        payload["metadata"] = metadata
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def fit(
    rows: list[tuple[float, float, float, float]],
    labels: list[int],
    *,
    l2: float = 1.0,
    iterations: int = 500,
    lr: float = 0.05,
) -> CalibrationModel:
    """Fit logistic coefficients (numpy gradient descent, L2-regularized).

    ``rows`` are ``(det_score, llm_confirm, llm_reject, signed_confidence)`` feature tuples;
    ``labels`` are 0/1. ``det_score`` is standardized internally for stable optimization and the
    learned weight is de-standardized back to raw-score units before returning.
    """
    import numpy as np

    if not rows or len(rows) != len(labels):
        raise ValueError("fit requires matching non-empty rows and labels")
    X = np.asarray(rows, dtype=float)
    y = np.asarray(labels, dtype=float)
    # Standardize det_score (column 0) for conditioning; binary columns left as-is.
    mu = X[:, 0].mean()
    sigma = X[:, 0].std() or 1.0
    Xs = X.copy()
    Xs[:, 0] = (Xs[:, 0] - mu) / sigma
    Xd = np.hstack([np.ones((Xs.shape[0], 1)), Xs])  # prepend bias column
    w = np.zeros(Xd.shape[1])
    n = len(y)
    for _ in range(iterations):
        z = Xd @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad = Xd.T @ (p - y) / n
        grad[1:] += (l2 / n) * w[1:]  # do not regularize the bias
        w -= lr * grad
    # De-standardize: det weight and intercept absorb the (x-mu)/sigma transform.
    b0, w_det_s, w_conf, w_rej, w_signed = w
    w_det = w_det_s / sigma
    intercept = b0 - w_det_s * mu / sigma
    return CalibrationModel(
        intercept=float(intercept),
        w_det=float(w_det),
        w_confirm=float(w_conf),
        w_reject=float(w_rej),
        w_confidence=float(w_signed),
    )
