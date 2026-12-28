"""Compare FD001 classifiers and select the pooled F2 operating point."""

import hashlib
import json
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cmapss.classification import SCORES, SETTINGS, classify_oof
from cmapss.data import read_trajectories, training_targets
from cmapss.metrics import alert_metrics, ranking_metrics, select_threshold

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def evaluate(oof):
    """Select by AP before tuning a single classifier's threshold."""
    y = oof.failure_30
    if y.nunique() != 2:
        raise ValueError("Pooled AP selection requires both classes")
    comparisons = {}
    for name in SCORES:
        comparisons[name] = {
            **ranking_metrics(y, oof[name]),
            "default": alert_metrics(y, oof[name], 0.5),
        }
    winner = min(SCORES, key=lambda name: (-comparisons[name]["ap"], name))
    rule = alert_metrics(y, oof.rul_alert, 1)
    del rule["threshold"]
    return dict(
        engines=len(y),
        positives=int(y.sum()),
        prevalence=float(y.mean()),
        classifiers=comparisons,
        rul_le_30=rule,
        winner=winner,
        selected=select_threshold(y, oof[winner]),
    )


def plot_pr(oof, report, path):
    """Display operating points and empirical precision-recall steps."""
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    colors = ["#798390", "#007669", "#87B700", "#224E9B", "#A75AA6"]
    for name, color in zip(SCORES, colors, strict=True):
        precision, recall, _ = precision_recall_curve(oof.failure_30, oof[name])
        ap = report["classifiers"][name]["ap"]
        ax.step(
            recall,
            precision,
            where="post",
            color=color,
            lw=2.7 if name == report["winner"] else 1.6,
            label=f"{name.replace('_', ' ')}   AP {ap:.3f}",
        )
    ax.axhline(report["prevalence"], color="#64748B", ls=":", label="Endpoint prevalence")
    for point, marker, label in [
        (report["selected"], "o", "Selected F2 threshold"),
        (report["rul_le_30"], "D", "Predicted RUL ≤ 30"),
    ]:
        if point["precision"] is not None:
            ax.scatter(
                point["recall"],
                point["precision"],
                marker=marker,
                color="#DB5728",
                s=85,
                edgecolor="white",
                zorder=4,
                label=label,
            )
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(-0.01, 1.02), ylim=(0, 1.03))
    ax.set_title(
        "FD001   /   30-cycle alerts   •   Pooled validation", loc="left", weight="bold", pad=14
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_results(train, oof):
    report = evaluate(oof)
    labels = training_targets(train).failure_30
    report["training"] = dict(
        rows=len(labels), positives=int(labels.sum()), prevalence=float(labels.mean())
    )
    report["parameters"] = SETTINGS
    (REPORTS / "figures").mkdir(exist_ok=True)
    plot_pr(oof, report, REPORTS / "figures/precision_recall.png")
    (REPORTS / "alerts.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(report["winner"], report["selected"])


def main():
    path = ROOT / "data/raw/train_FD001.txt"
    manifest = json.loads((ROOT / "docs/fd001_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files_sha256"][path.name]:
        raise ValueError("Training fingerprint mismatch")
    train = read_trajectories(path, require_sorted=True)
    source = REPORTS / "private/rul_oof.csv"
    if not source.exists():
        raise FileNotFoundError("Run scripts/benchmark_rul.py first")
    oof = classify_oof(train, pd.read_csv(REPORTS / "folds.csv"), pd.read_csv(source))
    oof.to_csv(REPORTS / "private/alerts_oof.csv", index=False)
    save_results(train, oof)


if __name__ == "__main__":
    main()
