"""Check temporal causality and fold-specific calibration on synthetic histories."""

import unittest

import numpy as np
import pandas as pd

from cmapss.data import SENSORS, training_targets
from cmapss.drift import DriftReference, drift_history, fit_reference
from cmapss.features import age_reference, feature_table, predictor_sets, select_sensors


class DriftTests(unittest.TestCase):
    def setUp(self):
        cycles = np.tile(np.arange(1, 31), 2)
        self.fit = pd.DataFrame(
            {"engine_id": np.repeat([1, 2], 30), "cycle": cycles, **dict.fromkeys(SENSORS, 1.0)}
        )
        self.fit["sensor_1"] = cycles.astype(float)
        self.fit["sensor_2"] = (cycles > 20).astype(float)
        self.sensors = select_sensors(self.fit)
        self.ref = fit_reference(self.fit, self.sensors)

    def test_age_reference_uses_only_surviving_engines(self):
        fit = self.fit.loc[(self.fit.engine_id == 1) | (self.fit.cycle <= 24)]
        estimates = age_reference(training_targets(fit), pd.Series([20, 24, 31]))
        self.assertEqual(estimates.tolist(), [7, 6, 1])

    def test_selection_and_age_only(self):
        self.assertEqual(self.sensors, ["sensor_1", "sensor_2"])
        self.assertEqual(self.ref.center.to_dict(), {"sensor_1": 10.5})
        self.assertAlmostEqual(self.ref.scale.iloc[0], np.sqrt(399 / 12))
        sets = predictor_sets(self.sensors)
        table = feature_table(self.fit, self.sensors)
        pd.testing.assert_frame_equal(table[sets["age"]], self.fit[["cycle"]])
        self.assertEqual(sets["current"], ["cycle", "sensor_1", "sensor_2"])
        self.assertEqual(sets["history"], list(table.columns[1:]))
        with self.assertRaises(ValueError):
            fit_reference(self.fit, ["sensor_2"])

    def test_prefix_and_window_parity(self):
        table = feature_table(self.fit, self.sensors)
        scores = drift_history(table, self.ref)
        for t in (1, 2, 5, 10, 20, 25):
            prefix = feature_table(self.fit.iloc[:t], self.sensors)
            pd.testing.assert_frame_equal(table.iloc[:t], prefix)
            pd.testing.assert_frame_equal(scores.iloc[:t], drift_history(prefix, self.ref))
            for w in (5, 10, 20):
                values = np.arange(max(1, t - w + 1), t + 1)
                row = table.iloc[t - 1]
                self.assertAlmostEqual(row[f"sensor_1_mean_{w}"], values.mean())
                self.assertAlmostEqual(row[f"sensor_1_std_{w}"], values.std())
                self.assertAlmostEqual(row[f"sensor_1_slope_{w}"], float(t > 1))
        recent = feature_table(self.fit.iloc[5:25], self.sensors)
        np.testing.assert_allclose(recent.iloc[-1], table.iloc[24])

    def test_future_and_other_engine_independence(self):
        changed = self.fit.copy()
        changed.loc[changed.cycle > 20, "sensor_1"] = 999
        self.assertEqual(self.ref.threshold, fit_reference(changed, self.sensors).threshold)
        changed.loc[changed.engine_id == 2, "sensor_1"] = -999

        def compute(frame):
            return drift_history(feature_table(frame, self.sensors), self.ref)

        pd.testing.assert_frame_equal(compute(self.fit).head(20), compute(changed).head(20))

    def test_strict_threshold_and_reset(self):
        ref = DriftReference(pd.Series({"sensor_1": 2.0}), pd.Series({"sensor_1": 2.0}), 1.0)
        table = pd.DataFrame(
            {
                "engine_id": [1] * 4 + [2] * 5,
                "cycle": [1, 2, 3, 4, 1, 2, 3, 4, 5],
                "sensor_1_mean_10": [6, 6, 6, 6, 6, 4, -2, -2, -2],
            }
        )
        scores = drift_history(table, ref)
        self.assertEqual(
            scores.alert.tolist(), [False, False, True, True, False, False, False, False, True]
        )
        self.assertEqual(scores.drift.iloc[-1], 2.0)
        with self.assertRaises(ValueError):
            drift_history(table.iloc[1:], ref)
