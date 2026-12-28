"""Offline API contract tests using small in-memory XGBoost models."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from cmapss.api import create_app
from cmapss.artifacts import configuration, fit_pair, predict_pair
from cmapss.classification import SETTINGS
from cmapss.data import COLUMNS
from cmapss.features import feature_table
from cmapss.modeling import PARAMS


def payload(end=1):
    return {
        "engine_id": 7,
        "history": [
            {"cycle": t, "settings": [0, 0, 100], "sensors": [float(t + j) for j in range(21)]}
            for t in range(max(1, end - 19), end + 1)
        ],
    }


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.DataFrame(
            [[7, t, 0, 0, 100, *[float(t + j) for j in range(21)]] for t in range(1, 61)],
            columns=COLUMNS,
        )
        sensors = ["sensor_2", "sensor_11"]
        cls.config = configuration(sensors, 0.5, "synthetic")
        table = feature_table(cls.history, sensors)
        table["rul"] = 61 - table.cycle
        with (
            patch.dict(PARAMS["xgb"], n_estimators=5, n_jobs=1),
            patch.dict(SETTINGS["xgb"], n_estimators=5, n_jobs=1),
        ):
            cls.models = fit_pair(table, cls.config["columns"])

    def test_api_matches_full_history_and_loads_once(self):
        loader = Mock(return_value=(self.models, self.config))
        with TestClient(create_app(loader=loader)) as client:
            self.assertEqual(client.get("/health").json()["status"], "ok")
            self.assertEqual(client.get("/docs").status_code, 200)
            for end in (1, 4, 19, 20, 21, 55):
                rul, risk, alert = predict_pair(self.models, self.config, self.history.iloc[:end])
                response = client.post("/predict", json=payload(end))
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(
                    response.json(),
                    dict(
                        engine_id=7,
                        cycle=end,
                        rul_cycles=rul[-1],
                        risk_score_30=risk[-1],
                        threshold=0.5,
                        alert_30=bool(alert[-1]),
                        model_version="fd001-v2",
                    ),
                )
        loader.assert_called_once()

    def test_expired_values_cannot_change_window_statistics(self):
        data = self.history.copy()
        data["sensor_6"] = [21.60, 21.61, 21.59] * 10 + [21.61] * 30
        sensors = ["sensor_6", "sensor_11"]
        full = feature_table(data, sensors)
        for end in (21, 33, 40, 50, 60):
            recent = feature_table(data.iloc[end - 20 : end], sensors)
            pd.testing.assert_series_equal(
                full.iloc[end - 1], recent.iloc[-1], check_names=False, check_exact=True
            )
        self.assertEqual(full.iloc[-1]["sensor_6_std_20"], 0.0)

    def test_exact_threshold(self):
        score = predict_pair(self.models, self.config, self.history)[1][-1]
        for threshold, expected in [(score, True), (np.nextafter(score, 1.0), False)]:
            config = dict(self.config, threshold=float(threshold))
            with TestClient(create_app(loader=lambda _: (self.models, config))) as client:
                self.assertEqual(
                    client.post("/predict", json=payload(60)).json()["alert_30"], expected
                )

    def test_invalid_requests(self):
        cases = [
            {},
            dict(payload(), extra=0),
            dict(payload(), history=[]),
            dict(payload(), history=payload(20)["history"] + payload()["history"]),
        ]
        for bad in (True, 0, -1, "1", 1.0, None):
            cases.append(dict(payload(), engine_id=bad))
            cases.append(dict(payload(), history=[dict(payload()["history"][0], cycle=bad)]))
        for change in (
            dict(settings=[0, 0]),
            dict(settings=[0] * 4),
            dict(sensors=[0] * 20),
            dict(sensors=[0] * 22),
            dict(sensors=[True] * 21),
            dict(settings=["1", 0, 0]),
            dict(rul=2),
            dict(cycle=3),
        ):
            cases.append(dict(payload(), history=[dict(payload()["history"][0], **change)]))
        for cycles in ([1, 1], [2, 1], [1, 3], [2, 3], list(range(3, 22))):
            cases.append(
                dict(payload(), history=[dict(payload()["history"][0], cycle=t) for t in cycles])
            )
        with TestClient(create_app(loader=lambda _: (self.models, self.config))) as client:
            for i, case in enumerate(cases):
                with self.subTest(case=i):
                    self.assertEqual(client.post("/predict", json=case).status_code, 422)
            for bad in ("NaN", "Infinity", "-Infinity", "1e999"):
                raw = json.dumps(payload()).replace("100]", bad + "]")
                self.assertEqual(
                    client.post(
                        "/predict", content=raw, headers={"Content-Type": "application/json"}
                    ).status_code,
                    422,
                )

    def test_unavailable(self):
        with (
            self.assertLogs("cmapss.api", level="ERROR"),
            TestClient(create_app(loader=Mock(side_effect=FileNotFoundError))) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.post("/predict", json=payload()).status_code, 503)
            self.assertEqual(client.post("/predict", json={}).status_code, 422)
