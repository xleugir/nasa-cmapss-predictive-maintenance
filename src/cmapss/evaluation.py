"""Frozen endpoint evaluation and paired engine-level uncertainty."""

import numpy as np

from cmapss.artifacts import predict_pair
from cmapss.data import test_endpoints
from cmapss.metrics import alert_metrics, ranking_metrics, regression_metrics
from cmapss.modeling import KEYS


def score_endpoints(history, bundle, truth_path, expected=100):
    """Predict before opening labels. Match one terminal cycle per engine."""
    rul, risk, alerts = predict_pair(*bundle, history)
    predictions = history[KEYS].assign(predicted_rul=rul, risk_score_30=risk, alert_30=alerts)
    last = predictions.groupby("engine_id").tail(1)
    if len(last) != expected or not np.array_equal(
        last.alert_30, last.risk_score_30 >= bundle[1]["threshold"]
    ):
        raise ValueError("Unexpected endpoint count or decision rule")
    truth = test_endpoints(history, truth_path)
    pairs = last.merge(truth, on=KEYS, how="outer", validate="one_to_one")
    if len(pairs) != expected or pairs.isna().any().any():
        raise ValueError("Incomplete endpoint alignment")
    return pairs.assign(error=pairs.predicted_rul - pairs.rul)


def measures(rows, threshold):
    """Use the original selection metrics at the frozen operating point."""
    y, scores = rows.failure_30, rows.risk_score_30
    counts = alert_metrics(y, scores, threshold)
    if sum(counts[k] for k in ("tp", "tn", "fp", "fn")) != len(rows):
        raise ValueError("Inconsistent confusion counts")
    return {
        **regression_metrics(rows.rul, rows.predicted_rul),
        **ranking_metrics(y, scores),
        **counts,
    }


def bootstrap(rows, threshold, draws=2000):
    """Percentile intervals conditional on the fitted models and threshold."""
    rng = np.random.default_rng(42)
    names = ("mae", "rmse", "bias", "ap", "brier", "recall", "precision", "f1", "f2", "alert_rate")
    samples = {key: [] for key in names}
    for _ in range(draws):
        sample = rows.iloc[rng.integers(len(rows), size=len(rows))]
        values = measures(sample, threshold)
        for key in names:
            if values[key] is not None:
                samples[key].append(values[key])
    intervals = {}
    for key, values in samples.items():
        intervals[key] = dict(
            ci95=np.quantile(values, [0.025, 0.975]).tolist() if values else None,
            undefined=draws - len(values),
        )
    return dict(method="paired engine percentile", seed=42, draws=draws, intervals=intervals)
