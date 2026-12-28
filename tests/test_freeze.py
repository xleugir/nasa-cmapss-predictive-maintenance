"""Round-trip and SHAP checks on small synthetic training histories."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from cmapss.artifacts import configuration, fit_pair, load_bundle, predict_pair, save_bundle
from cmapss.classification import SETTINGS
from cmapss.explanations import explain_raw
from cmapss.features import feature_table
from cmapss.modeling import PARAMS


class FreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.DataFrame(
            {"engine_id": [1] * 50, "cycle": range(1, 51), "sensor_2": np.arange(50) ** 2}
        )
        table = feature_table(cls.history, ["sensor_2"])
        table["rul"] = 51 - table.cycle
        with (
            patch.dict(PARAMS["xgb"], n_estimators=5, n_jobs=1),
            patch.dict(SETTINGS["xgb"], n_estimators=5, n_jobs=1),
        ):
            cls.config = configuration(["sensor_2"], 0.25, "synthetic")
            cls.models = fit_pair(table, cls.config["columns"])
        cls.table = table

    def test_round_trip(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "test"
            save_bundle(folder, self.models, self.config)
            models, config = load_bundle(folder)
            self.assertEqual(config, self.config)
            before = predict_pair(self.models, self.config, self.history)
            after = predict_pair(models, config, self.history)
            for original, reloaded in zip(before, after, strict=True):
                np.testing.assert_array_equal(original, reloaded)
            np.testing.assert_array_equal(after[2], after[1] >= 0.25)
            with self.assertRaises(FileExistsError):
                save_bundle(folder, self.models, self.config)

    def test_reject_modified_bundle(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "test"
            save_bundle(folder, self.models, self.config)
            meta = folder / "metadata.json"
            content = json.loads(meta.read_text())
            content["config"]["columns"]["risk"].reverse()
            meta.write_text(json.dumps(content))
            with self.assertRaisesRegex(ValueError, "columns"):
                load_bundle(folder)
            (folder / "rul.ubj").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Corrupted"):
                load_bundle(folder)

    def test_decomposition(self):
        for task, model in self.models.items():
            x = self.table[self.config["columns"][task]]
            values, base, margin, residual = explain_raw(model, x, task)
            self.assertEqual(values.shape, x.shape)
            self.assertLess(residual, 1e-4)
            np.testing.assert_allclose(base + values.sum(axis=1), margin, atol=1e-4)
            if task == "risk":
                np.testing.assert_allclose(
                    1 / (1 + np.exp(-margin)), model.predict_proba(x)[:, 1], atol=1e-6
                )
