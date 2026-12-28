"""Metrics for paired engine-level estimates in cycles."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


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


def _pairs(truth, scores):
    y = np.asarray(truth)
    s = np.asarray(scores, dtype=float)
    if not y.size or y.ndim != 1 or y.shape != s.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected paired binary labels and scores")
    if not ((s >= 0) & (s <= 1)).all():
        raise ValueError("Scores must be in [0, 1]")
    return y.astype(bool), s


def ranking_metrics(truth, scores):
    """Report non-interpolated AP and Brier loss for continuous scores."""
    y, s = _pairs(truth, scores)
    return {
        "ap": float(average_precision_score(y, s)) if y.any() and not y.all() else None,
        "brier": float(brier_score_loss(y, s, pos_label=True)),
    }


def alert_metrics(truth, scores, threshold):
    """Compute confusion counts and ratios with explicit undefined denominators."""
    y, s = _pairs(truth, scores)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    alert = s >= threshold
    tp = int((alert & y).sum())
    fp = int((alert & ~y).sum())
    fn = int((~alert & y).sum())
    tn = len(y) - tp - fp - fn

    def ratio(a, b):
        return a / b if b else None

    return dict(
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        f2=ratio(5 * tp, 5 * tp + fp + 4 * fn),
        alert_rate=(tp + fp) / len(y),
    )


def select_threshold(truth, scores):
    """Maximize pooled F2, then precision, then the inclusive cutoff."""
    y, s = _pairs(truth, scores)
    if not y.any():
        raise ValueError("Cannot tune F2 without positives")
    candidates = (alert_metrics(y, s, t) for t in np.unique(s))
    return max(candidates, key=lambda row: (row["f2"], row["precision"], row["threshold"]))
