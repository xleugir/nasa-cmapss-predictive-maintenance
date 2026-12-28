"""Check the validation winners, refit on all eligible cycles and verify a local bundle."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from cmapss.artifacts import configuration, fit_pair, load_bundle, predict_pair, save_bundle
from cmapss.data import read_trajectories, training_targets
from cmapss.features import feature_table, select_sensors
from cmapss.modeling import KEYS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def inputs():
    path = ROOT / "data/raw/train_FD001.txt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((ROOT / "docs/fd001_manifest.json").read_text(encoding="utf-8"))
    if digest != manifest["files_sha256"][path.name]:
        raise ValueError("Training fingerprint mismatch")
    regression = pd.read_csv(REPORTS / "rul_comparison_v2.csv").sort_values(["mae", "rmse"])
    alerts = json.loads((REPORTS / "alerts.json").read_text(encoding="utf-8"))
    if regression.iloc[0].candidate != "xgb_current" or alerts["winner"] != "xgb_history":
        raise ValueError("Review model choices before refitting")
    return read_trajectories(path, require_sorted=True), digest, regression, alerts


def validation_table(regression, alerts):
    rows = [
        dict(
            task="rul",
            candidate=r.candidate,
            engines=int(r.engines),
            mae=r.mae,
            rmse=r.rmse,
            bias=r.bias,
        )
        for r in regression.itertuples()
    ]
    for name, result in sorted(alerts["classifiers"].items(), key=lambda item: -item[1]["ap"]):
        rows.append(
            dict(
                task="risk",
                candidate=name,
                engines=alerts["engines"],
                ap=result["ap"],
                brier=result["brier"],
            )
        )
    return pd.DataFrame(rows)


def main():
    train, digest, regression, alerts = inputs()
    eligible = training_targets(train)
    sensors = select_sensors(eligible)
    config = configuration(sensors, alerts["selected"]["threshold"], digest)
    table = feature_table(eligible, sensors).merge(
        eligible[KEYS + ["rul"]], on=KEYS, validate="one_to_one"
    )
    if len(table) != len(train) - 100 or table.rul.min() != 1 or table.engine_id.nunique() != 100:
        raise ValueError("Unexpected fitting population")
    models = fit_pair(table, config["columns"])
    expected = predict_pair(models, config, eligible)
    root = ROOT / "artifacts"
    root.mkdir(exist_ok=True)
    target = root / config["model_version"]
    with TemporaryDirectory(dir=root) as work:
        staged = Path(work) / "bundle"
        save_bundle(staged, models, config)
        restored, metadata = load_bundle(staged)
        if metadata != config:
            raise ValueError("Metadata mismatch")
        for before, after in zip(expected, predict_pair(restored, metadata, eligible), strict=True):
            np.testing.assert_array_equal(before, after)
        if target.exists():
            if any((target / f.name).read_bytes() != f.read_bytes() for f in staged.iterdir()):
                raise FileExistsError("Different bundle exists. Review the model version.")
        else:
            staged.rename(target)
    (ROOT / "docs/model_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    validation_table(regression, alerts).to_csv(
        REPORTS / "validation_models.csv", index=False, float_format="%.10g"
    )
    print(f"Verified {len(table)} rows across {table.engine_id.nunique()} engines at {target}")


if __name__ == "__main__":
    main()
