"""Synthetic checks for the one-time FD001 evaluation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from cmapss.artifacts import MODEL_VERSION
from cmapss.evaluation import bootstrap, score_endpoints
from scripts.evaluate_final import digest, evaluate, main


class FinalTests(unittest.TestCase):
    def test_explicit_opt_in(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main([])

    def test_complete_run_and_overwrite_guard(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            raw = root / "data/raw"
            docs = root / "docs"
            models = root / "artifacts" / MODEL_VERSION
            for folder in (raw, docs, models):
                folder.mkdir(parents=True)
            test = raw / "test_FD001.txt"
            test.write_text(
                "".join(f"{i} {t}" + " 1" * 24 + "\n" for i, t in [(1, 1), (1, 2), (2, 1)])
            )
            truth = raw / "RUL_FD001.txt"
            config = {"threshold": 0.6, "training_sha256": "synthetic"}
            (docs / "model_config.json").write_text(json.dumps(config))
            for name in ("rul.ubj", "risk.ubj"):
                (models / name).write_bytes(b"fixture")

            def predict(models, metadata, history):
                self.assertFalse(truth.exists())
                self.assertEqual(history.cycle.tolist(), [1, 2, 1])
                truth.write_bytes(b"30\n180\n")
                return (
                    np.array([10, 32, 176]),
                    np.array([0, 0.6, 0.2]),
                    np.array([False, True, False]),
                )

            fixture = root / "expected"
            fixture.write_bytes(b"30\n180\n")
            hashes = {
                test.name: digest(test),
                truth.name: digest(fixture),
                "train_FD001.txt": "synthetic",
            }
            (docs / "fd001_manifest.json").write_text(json.dumps({"files_sha256": hashes}))
            with (
                patch("scripts.evaluate_final.load_bundle", return_value=({}, config)),
                patch("cmapss.evaluation.predict_pair", side_effect=predict),
            ):
                evaluate(root, expected=2, draws=20)
            report = json.loads((root / "reports/test_metrics.json").read_text())
            self.assertEqual(report["metrics"]["mae"], 3)
            self.assertEqual(report["metrics"]["bias"], -1)
            self.assertEqual(report["metrics"]["tp"], 1)
            self.assertEqual(report["metrics"]["tn"], 1)
            self.assertGreater(report["bootstrap"]["intervals"]["ap"]["undefined"], 0)
            self.assertTrue((root / "reports/figures/test_results.png").is_file())
            private = pd.read_csv(root / "reports/private/test_predictions.csv")
            self.assertEqual(private.cycle.tolist(), [2, 1])
            self.assertEqual(private.rul.tolist(), [30, 180])
            with self.assertRaises(FileExistsError):
                evaluate(root)

    def test_reject_misaligned_keys(self):
        history = pd.DataFrame(dict(engine_id=[1], cycle=[2]))
        with (
            patch("cmapss.evaluation.predict_pair", return_value=([10], [0.8], [True])),
            patch("cmapss.evaluation.test_endpoints", return_value=history.assign(cycle=1)),
            self.assertRaisesRegex(ValueError, "alignment"),
        ):
            score_endpoints(history, ({}, {"threshold": 0.5}), None, 1)

    def test_undefined_metrics(self):
        rows = pd.DataFrame(dict(rul=[50], predicted_rul=[48], failure_30=[0], risk_score_30=[0.1]))
        ci = bootstrap(rows, 0.5, draws=4)["intervals"]
        self.assertEqual(ci["recall"], dict(ci95=None, undefined=4))
        self.assertEqual(ci["mae"]["ci95"], [2, 2])
