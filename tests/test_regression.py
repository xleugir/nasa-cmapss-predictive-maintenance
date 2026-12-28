"""Offline checks for continuous regression and pooled endpoint evaluation."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cmapss.data import COLUMNS
from cmapss.metrics import regression_metrics
from cmapss.modeling import PARAMS, benchmark, bounded_rul, leaderboard, prepare_fold
from cmapss.validation import make_plan, split_fold


class RegressionTests(unittest.TestCase):
    def test_signed_errors(self):
        scores = regression_metrics([10, 10], [13, 9])
        self.assertEqual(scores["mae"], 2)
        self.assertAlmostEqual(scores["rmse"], np.sqrt(5))
        self.assertEqual(scores["bias"], 1)
        self.assertEqual(regression_metrics([7], [4])["bias"], -3)

    def test_invalid_pairs(self):
        for y, p in [([], []), ([1], [1, 2]), ([1], [np.inf]), ([np.nan], [1]), ([1], [[1]])]:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                regression_metrics(y, p)

    def test_prediction_floor(self):
        np.testing.assert_array_equal(bounded_rul([-2, 0, 1.25, 300]), [0, 0, 1.25, 300])
        with self.assertRaises(ValueError):
            bounded_rul([np.nan])

    def test_tie_break(self):
        rows = pd.DataFrame(
            dict(
                engine_id=[1, 2],
                cycle=[20, 21],
                fold=[1, 2],
                rul=[5, 5],
                uneven=[5, 9],
                steady=[3, 7],
                worse=[8, 8],
            )
        )
        self.assertEqual(leaderboard(rows).candidate.tolist(), ["steady", "uneven", "worse"])

    def test_small_benchmark(self):
        rows = [[i, t, *([i + t] * 24)] for i in range(1, 11) for t in range(1, 23 + i)]
        train = pd.DataFrame(rows, columns=COLUMNS)
        plan = make_plan(train)
        fit, observed, truth = split_fold(train, plan, 1)
        training, valid, views = prepare_fold(fit, observed, truth.iloc[::-1])
        self.assertEqual(len(training), len(fit) - fit.engine_id.nunique())
        self.assertEqual(valid.sensor_1.tolist(), (valid.engine_id + valid.cycle).tolist())
        for columns in views.values():
            self.assertFalse({"engine_id", "rul", "failure_30", "fold", "cutoff"} & set(columns))
        small = {name: dict(PARAMS[name], n_estimators=2, n_jobs=1) for name in ("forest", "xgb")}
        with patch.dict(PARAMS, small):
            oof, timings = benchmark(train, plan)
        self.assertEqual(len(timings), 30)
        self.assertEqual(len(leaderboard(oof)), 6)
        self.assertEqual(oof.engine_id.tolist(), list(range(1, 11)))
        self.assertTrue(oof.rul.eq(22 + oof.engine_id - oof.cycle).all())
        self.assertTrue(oof.iloc[:, 4:].ge(0).all().all())
        self.assertTrue(oof.groupby("fold")["median"].nunique().eq(1).all())
