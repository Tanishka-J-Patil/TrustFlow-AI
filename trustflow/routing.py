"""Shared confidence routing and probability calibration helpers."""

from __future__ import annotations

from typing import Any, Tuple
import numpy as np


def route_probability(
    prob: float,
    low_threshold: float,
    high_threshold: float,
) -> Tuple[str, str]:
    """Map an attack probability to (routing_decision, predicted_label)."""
    if prob < low_threshold:
        return "AUTO_CLEAR", "Normal"
    if prob > high_threshold:
        return "AUTO_ESCALATE", "Attack"
    return "HUMAN_REVIEW", "Uncertain"


def apply_calibrator_probs(
    raw_probs: np.ndarray,
    calibrator: Any = None,
    method: str = "raw",
) -> np.ndarray:
    """Apply a fitted validation calibrator ('raw', 'platt', or 'isotonic') to probabilities."""
    probs = np.clip(np.asarray(raw_probs, dtype=float), 1e-7, 1.0 - 1e-7)
    if calibrator is None or method == "raw":
        return probs
    if method == "platt":
        logits = np.log(probs / (1.0 - probs)).reshape(-1, 1)
        return np.clip(calibrator.predict_proba(logits)[:, 1], 0.0, 1.0)
    if method == "isotonic":
        return np.clip(calibrator.predict(probs), 0.0, 1.0)
    raise ValueError(f"Unknown calibration method: {method}")
