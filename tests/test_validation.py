"""Synthetic tests for interrupted validation histories."""

import unittest

import pandas as pd

from cmapss.data import COLUMNS
from cmapss.validation import FOLDS, make_plan, split_fold


class ValidationTests(unittest.TestCase):
    def setUp(self):
        rows = [[i, t, *([t] * 24)] for i in range(1, 11) for t in range(1, 21 + i)]
        self.train = pd.DataFrame(rows, columns=COLUMNS)
        self.plan = make_plan(self.train)

    def test_partition_and_labels(self):
        seen = []
        for fold in FOLDS:
            fit, observed, truth = split_fold(self.train, self.plan, fold)
            self.assertFalse(set(fit.engine_id) & set(observed.engine_id))
            self.assertEqual(
                set(fit.engine_id) | set(observed.engine_id), set(self.train.engine_id)
            )
            self.assertEqual(set(truth.failure_30), {1})
            for row in truth.itertuples():
                seen.append(row.engine_id)
                self.assertEqual(row.rul, 20 + row.engine_id - row.cycle)
                self.assertEqual(
                    observed.loc[observed.engine_id == row.engine_id, "cycle"].tolist(),
                    list(range(1, row.cycle + 1)),
                )
        self.assertCountEqual(seen, range(1, 11))

    def test_seed_and_bounds(self):
        shuffled = self.train.sample(frac=1, random_state=42)
        pd.testing.assert_frame_equal(make_plan(shuffled), self.plan)
        self.assertEqual(self.plan.iloc[0].cutoff, 20)
        with self.assertRaises(ValueError):
            make_plan(self.train[self.train.cycle <= 20])

    def test_future_and_extra_columns_are_hidden(self):
        before = split_fold(self.train, self.plan, 1)
        altered = self.train.assign(rul=99, failure_30=1)
        for row in before[2].itertuples():
            altered.loc[
                (altered.engine_id == row.engine_id) & (altered.cycle > row.cycle), "sensor_2"
            ] = 99999
        for a, b in zip(before, split_fold(altered, self.plan, 1), strict=True):
            pd.testing.assert_frame_equal(a, b)

    def test_reject_modified_plan(self):
        with self.assertRaises(ValueError):
            split_fold(self.train, self.plan.assign(cutoff=0), 1)
        with self.assertRaises(ValueError):
            split_fold(self.train, self.plan, 6)
