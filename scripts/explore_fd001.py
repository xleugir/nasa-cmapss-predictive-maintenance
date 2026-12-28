"""Reproduce the fixed FD001 splits and first-fold training figures."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cmapss.data import SENSORS, read_trajectories
from cmapss.validation import FOLDS, make_plan, split_fold

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def plot_histories(fit: pd.DataFrame, output: Path) -> None:
    """Plot only the fitting engines supplied by the caller."""
    ink, teal, orange = "#172F4B", "#007F79", "#C75720"
    lengths = fit.groupby("engine_id").size()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.82, bottom=0.10, hspace=0.60, wspace=0.23)
    fig.text(0.08, 0.93, "FD001   /   Engine histories", size=21, weight="bold", color=ink)
    fig.text(
        0.08,
        0.885,
        f"Fold 1   •   {len(lengths)} fitting engines   •   Complete trajectories",
        color=teal,
        size=12,
    )
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color="#DEE6EC")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=ink)
    ax = axes[0, 0]
    ax.hist(lengths, bins=np.arange(100, 401, 25), color=teal, rwidth=0.9)
    ax.axvline(lengths.median(), color=orange, ls="--", label=f"Median  {lengths.median():g}")
    ax.legend(frameon=False)
    ax.set(xlabel="Cycles to failure", ylabel="Engines")
    ax = axes[0, 1]
    spread = fit[SENSORS].std(ddof=0)
    varying = fit[SENSORS].nunique().gt(1)
    ids = np.arange(1, 22)
    ax.scatter(ids[varying], spread[varying], color=teal, s=44)
    ax.set_yscale("log")
    ax.set_xticks(ids)
    ax.set_xlim(0.4, 21.6)
    ax.set_ylim(bottom=0.0004)
    ax.tick_params(axis="x", labelsize=8)
    ax.scatter(
        ids[~varying],
        np.full((~varying).sum(), 0.03),
        transform=ax.get_xaxis_transform(),
        marker="x",
        color=orange,
    )
    ax.set(xlabel="Sensor ID   /   crosses indicate constant readings", ylabel="Raw SD (log scale)")
    for ax, sensor in zip(axes[1], ["sensor_2", "sensor_11"], strict=True):
        for engine, color in zip(lengths.index[:3], [teal, orange, ink], strict=True):
            rows = fit.loc[fit.engine_id == engine]
            ax.plot(
                rows.cycle, rows[sensor], lw=1, alpha=0.85, color=color, label=f"Engine {engine}"
            )
        ax.set(xlabel="Cycle", ylabel="Raw reading")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    for ax, title in zip(
        axes.flat,
        ["Lifetime distribution", "Sensor dispersion", "Sensor 2", "Sensor 11"],
        strict=True,
    ):
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=10)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main() -> None:
    manifest = json.loads((ROOT / "docs/fd001_manifest.json").read_text(encoding="utf-8"))
    path = ROOT / "data/raw/train_FD001.txt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files_sha256"][path.name]:
        raise ValueError("Training fingerprint mismatch")
    train = read_trajectories(path, require_sorted=True)
    plan = make_plan(train)
    target = REPORTS / "folds.csv"
    if target.exists() and not pd.read_csv(target).equals(plan):
        raise ValueError("Refusing to replace different reference folds")
    counts = []
    for fold in FOLDS:
        fit, observed, truth = split_fold(train, plan, fold)
        if fold == 1:
            plot_histories(fit, REPORTS / "figures/fold1.png")
        counts.append(
            dict(
                fold=fold,
                fit_engines=fit.engine_id.nunique(),
                validation_engines=len(truth),
                observed_cycles=len(observed),
                positives=int(truth.failure_30.sum()),
                both_classes=truth.failure_30.nunique() == 2,
            )
        )
    report = dict(
        folds=counts, engines=len(plan), positives=sum(row["positives"] for row in counts)
    )
    plan.to_csv(target, index=False, lineterminator="\n")
    content = json.dumps(report, indent=2)
    (REPORTS / "validation.json").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
