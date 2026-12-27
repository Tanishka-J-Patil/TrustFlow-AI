"""Shared confidence routing, probability calibration, and threshold selection helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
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


def select_thresholds_or_human_review(
    sweep_results: List[Dict[str, Any]],
    max_error_rate: float = 0.02,
) -> Tuple[float, float, Dict[str, Any], bool]:
    """Pick validation thresholds maximizing automation under max_error_rate.

    If no threshold pair meets the error target with >0 automation, return (0.0, 1.0)
    so every event is safely routed to HUMAN_REVIEW.
    """
    err_key = "automated_error_rate" if (sweep_results and "automated_error_rate" in sweep_results[0]) else "error_rate"
    safe = [
        r for r in sweep_results
        if r.get("automation_rate", 0.0) > 0.0 and r.get(err_key, 1.0) <= max_error_rate
    ]
    if safe:
        best = max(safe, key=lambda r: (r["automation_rate"], -r[err_key]))
        return float(best["low_threshold"]), float(best["high_threshold"]), best, True

    fallback = {
        "low_threshold": 0.0,
        "high_threshold": 1.0,
        "automation_rate": 0.0,
        "human_review_rate": 1.0,
        err_key: 0.0,
    }
    return 0.0, 1.0, fallback, False
