"""Metrics for paired engine-level estimates in cycles."""

import numpy as np


def regression_metrics(truth, predicted) -> dict[str, float]:
    """Compute pooled MAE, RMSE and signed error, rejecting invalid pairs."""
    y = np.asarray(truth, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.ndim != 1 or not y.size or y.shape != p.shape:
        raise ValueError("Expected two nonempty vectors of equal length")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Expected finite values")
    error = p - y
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
    }
