"""Audit fold-specific predictors and illustrate persistent sensor drift."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cmapss.data import SENSORS, read_trajectories, training_targets
from cmapss.drift import drift_history, fit_reference
from cmapss.features import age_reference, feature_table, predictor_sets, select_sensors
from cmapss.validation import FOLDS, split_fold

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def plot_example(history: pd.DataFrame, threshold: float) -> dict:
    """Choose the longest observed fold-one prefix, breaking ties by lowest ID."""
    engine = int(history.groupby("engine_id").size().idxmax())
    rows = history.loc[history.engine_id == engine]
    alerts = rows.loc[rows.alert]
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    ax.plot(rows.cycle, rows.drift, color="#006D77", lw=2, label="Drift index")
    ax.axhline(threshold, color="#354762", ls="--", label=f"Training P95 = {threshold:.3f}")
    ax.scatter(
        alerts.cycle, alerts.drift, color="#BB4118", s=18, zorder=3, label="Persistent exceedance"
    )
    ax.set_title(
        f"FD001   /   Fold 1 validation   •   Engine {engine} through cycle {len(rows)}",
        loc="left",
        weight="bold",
        pad=16,
    )
    ax.set(
        xlabel="Observed cycle",
        ylabel="Mean absolute standardized deviation",
        xlim=(0, len(rows) + 2),
    )
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, frameon=False)
    fig.savefig(REPORTS / "figures/drift.png", dpi=140)
    plt.close(fig)
    return dict(
        engine_id=engine,
        cutoff=len(rows),
        alert_cycles=len(alerts),
        first_alert=int(alerts.cycle.iloc[0]) if len(alerts) else None,
    )


def main() -> None:
    path = ROOT / "data/raw/train_FD001.txt"
    manifest = json.loads((ROOT / "docs/fd001_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files_sha256"][path.name]:
        raise ValueError("Training fingerprint mismatch")
    train = read_trajectories(path, require_sorted=True)
    plan = pd.read_csv(REPORTS / "folds.csv")
    summary = []
    errors = []
    for fold in FOLDS:
        fit, observed, truth = split_fold(train, plan, fold)
        eligible = training_targets(fit)
        sensors = select_sensors(eligible)
        sets = predictor_sets(sensors)
        reference = fit_reference(eligible, sensors)
        training = feature_table(eligible, sensors)
        validation = feature_table(observed, sensors)
        for table in (training, validation):
            if (
                list(table.columns[1:]) != sets["history"]
                or not np.isfinite(table.to_numpy()).all()
            ):
                raise ValueError("Unexpected feature schema or non-finite value")
        scores = drift_history(validation, reference)
        endpoints = scores.groupby("engine_id").tail(1)
        predicted = age_reference(eligible, truth.cycle)
        errors.extend((predicted - truth.rul).abs().tolist())
        record = dict(
            fold=fold,
            excluded=[s for s in SENSORS if s not in sensors],
            sensors=sensors,
            drift_sensors=reference.center.index.tolist(),
            dimensions={k: len(v) for k, v in sets.items()},
            threshold=reference.threshold,
            engines=len(endpoints),
            alert_at_cutoff=int(endpoints.alert.sum()),
        )
        if fold == 1:
            (REPORTS / "figures").mkdir(exist_ok=True)
            record["example"] = plot_example(scores, reference.threshold)
        summary.append(record)
        print(
            fold,
            record["dimensions"],
            record["excluded"],
            reference.threshold,
            record["alert_at_cutoff"],
            record.get("example"),
        )
    if len(errors) != len(plan):
        raise ValueError("Incomplete age-only coverage")
    report = dict(folds=summary, age_only_mae_cycles=float(np.mean(errors)))
    print("Pooled age-only MAE:", report["age_only_mae_cycles"])
    (REPORTS / "drift.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
