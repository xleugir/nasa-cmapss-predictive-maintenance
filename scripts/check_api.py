"""Check a local HTTP server against full FD001 training histories."""

from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from cmapss.api import DEFAULT_PATH
from cmapss.artifacts import load_bundle, predict_pair
from cmapss.data import SENSORS, SETTINGS, read_trajectories
from cmapss.inference import Prediction


def main():
    train = read_trajectories(Path("data/raw/train_FD001.txt"), require_sorted=True)
    plan = pd.read_csv("reports/folds.csv")
    models, config = load_bundle(DEFAULT_PATH)
    rul, risk, alerts = predict_pair(models, config, train)
    endpoints = [(1, t) for t in (1, 5, 19, 20, 21)]
    endpoints.extend(zip(plan.engine_id, plan.cutoff, strict=True))
    errors = []
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as client:
        client.get("/health").raise_for_status()
        client.get("/docs").raise_for_status()
        for engine, cycle in endpoints:
            rows = train[(train.engine_id == engine) & (train.cycle <= cycle)].tail(20)
            history = [
                dict(
                    cycle=int(row.cycle),
                    settings=row[SETTINGS].tolist(),
                    sensors=row[SENSORS].tolist(),
                )
                for _, row in rows.iterrows()
            ]
            response = client.post("/predict", json=dict(engine_id=engine, history=history))
            result = Prediction.model_validate(response.raise_for_status().json())
            i = rows.index[-1]
            if (
                (result.engine_id, result.cycle) != (engine, cycle)
                or result.model_version != config["model_version"]
                or result.threshold != config["threshold"]
                or result.alert_30 != alerts[i]
            ):
                raise ValueError(f"Prediction mismatch for engine {engine} at cycle {cycle}")
            errors.append([abs(result.rul_cycles - rul[i]), abs(result.risk_score_30 - risk[i])])
            if (engine, cycle) == (1, 21):
                print(result.model_dump_json())
    print(
        f"{len(errors)} requests, maximum absolute errors (cycles, score):", np.max(errors, axis=0)
    )
    np.testing.assert_allclose(errors, 0, atol=1e-6)


if __name__ == "__main__":
    main()
