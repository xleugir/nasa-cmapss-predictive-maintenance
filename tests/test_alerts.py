"""Synthetic tests for pooled alert selection and input isolation."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cmapss.classification import SETTINGS, aligned_rul, classify_oof
from cmapss.data import COLUMNS
from cmapss.metrics import alert_metrics, ranking_metrics, select_threshold
from cmapss.validation import make_plan


class AlertTests(unittest.TestCase):
    def test_inclusive_threshold(self):
        row = alert_metrics([1, 0, 1, 0, 0], [0.5, 0.9, 0.4, 0.7, 0.1], 0.5)
        self.assertEqual([row[k] for k in ("tp", "fp", "tn", "fn")], [1, 2, 1, 1])
        self.assertEqual(row["precision"], 1 / 3)
        self.assertEqual(row["recall"], 0.5)
        self.assertEqual(row["f1"], 2 / 5)
        self.assertEqual(row["f2"], 5 / 11)
        self.assertEqual(row["alert_rate"], 0.6)

    def test_undefined_ratios(self):
        empty = alert_metrics([0, 0], [0, 0], 0.5)
        for key in ("precision", "recall", "f1", "f2"):
            self.assertIsNone(empty[key])
        self.assertIsNone(ranking_metrics([0, 0], [0, 0])["ap"])
        self.assertIsNone(ranking_metrics([1, 1], [0.5, 0.5])["ap"])
        self.assertEqual(alert_metrics([1, 0], [0, 0], 0.5)["f2"], 0)
        with self.assertRaises(ValueError):
            select_threshold([0, 0], [0, 0])
        for bad in (np.nan, -0.01, 1.1):
            with self.assertRaises(ValueError):
                alert_metrics([1], [bad], 0.5)

    def test_ap_and_brier(self):
        row = ranking_metrics([1, 0, 1], [0.9, 0.8, 0.2])
        self.assertAlmostEqual(row["ap"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(row["brier"], (0.01 + 0.64 + 0.64) / 3)

    def test_f2_tie_prefers_precision(self):
        # One correct alert or ten alerts catching two positives yield equal F2.
        row = select_threshold([1] + [0] * 8 + [1], np.linspace(1, 0.1, 10))
        self.assertEqual(row["threshold"], 1)
        self.assertEqual(row["precision"], 1)

    def test_alignment_and_end_to_end(self):
        train = pd.DataFrame(
            [[i, t, *([i + t] * 24)] for i in range(1, 11) for t in range(1, 45 + i)],
            columns=COLUMNS,
        )
        plan = make_plan(train)
        regression = (
            plan.rename(columns={"cutoff": "cycle"})
            .assign(xgb_current=[30, 30.1] * 5, rul=-999)
            .iloc[::-1]
        )
        with self.assertRaises(ValueError):
            aligned_rul(plan, regression.iloc[1:])
        small = {name: dict(SETTINGS[name], n_estimators=2, n_jobs=1) for name in ("forest", "xgb")}
        with patch.dict(SETTINGS, small):
            result = classify_oof(train, plan, regression)
        self.assertEqual(result.rul_alert.tolist(), [1, 0] * 5)
        self.assertEqual(
            result.failure_30.tolist(),
            (44 + plan.engine_id - plan.cutoff <= 30).astype(int).tolist(),
        )
        self.assertTrue(result.groupby("fold").prior.nunique().eq(1).all())
        self.assertNotIn("rul", result)
