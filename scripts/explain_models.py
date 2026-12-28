"""Explain the two fold-two winners on the same held-out engines."""

import json

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cmapss.artifacts import VIEWS, fit_pair
from cmapss.explanations import explain_raw
from cmapss.modeling import KEYS, bounded_rul, prepare_fold
from cmapss.validation import split_fold
from scripts.freeze_models import REPORTS, inputs

FOLD = 2


def examples(task, valid, margin):
    """Use deterministic extremes, including the default-threshold miss."""
    if task == "rul":
        error = np.abs(bounded_rul(margin) - valid.rul.to_numpy())
        return [("Smallest error", int(error.argmin())), ("Largest error", int(error.argmax()))]
    positive = valid.rul.between(1, 30).to_numpy()
    scores = expit(margin)
    hits = np.flatnonzero(positive & (scores >= 0.5))
    misses = np.flatnonzero(positive & (scores < 0.5))
    cases = []
    if hits.size:
        cases.append(("Detected at 0.5", int(hits[scores[hits].argmax()])))
    if misses.size:
        i = int(misses[scores[misses].argmin()])
        cases.append(("Missed at 0.5", i))
    return cases


def display(name):
    return name.replace("sensor_", "S").replace("_", " ")


def draw(task, valid, values, base, margin, cases, threshold):
    """Display absolute global magnitude and signed local contributions."""
    unit = "cycles" if task == "rul" else "log-odds"
    ink, teal, orange = "#18314A", "#007973", "#C94D26"
    fig, axes = plt.subplots(1, 1 + len(cases), figsize=(15, 5.6))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.72, bottom=0.20, wspace=0.75)
    title = "Remaining life" if task == "rul" else "Failure within 30 cycles"
    fig.text(0.04, 0.91, title + "   /   Tree SHAP", fontsize=19, weight="bold", color=ink)
    subtitle = f"FD001    •    Fold {FOLD}    •    {len(valid)} held-out engines    •    {unit}"
    if task == "risk":
        subtitle += f"    •    Selected score threshold {threshold:.6f}"
    fig.text(0.04, 0.84, subtitle, fontsize=11, color=ink)
    importance = values.abs().mean().nlargest(8)
    axes[0].barh([display(s) for s in importance.index], importance, color=ink)
    axes[0].set_title("Global importance", loc="left", weight="bold", pad=16)
    axes[0].set_xlabel(f"Mean |SHAP| ({unit})")
    for ax, (label, i) in zip(axes[1:], cases, strict=True):
        row = valid.iloc[i]
        phi = values.iloc[i]
        top = phi.loc[phi.abs().nlargest(7).index].copy()
        top["Other features"] = phi.drop(top.index).sum()
        ax.barh(
            [display(s) for s in top.index], top, color=[teal if v >= 0 else orange for v in top]
        )
        ax.axvline(0, color=ink, lw=0.8)
        ax.set_title(f"{label}  /  Engine {int(row.engine_id)}", loc="left", weight="bold", pad=16)
        ax.set_xlabel(f"Contribution ({unit})")
        detail = (
            f"Actual {int(row.rul)} cycles"
            if task == "rul"
            else f"Score {expit(margin[i]):.6f}  |  Actual class {int(row.rul <= 30)}"
        )
        ax.text(
            0,
            -0.29,
            f"Base {base[i]:.3f}   →   Raw output {margin[i]:.3f}\n{detail}",
            transform=ax.transAxes,
            color=ink,
            fontsize=10,
        )
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
    fig.text(0.04, 0.045, "Teal raises the output. Orange lowers it.", color=ink)
    fig.savefig(REPORTS / f"figures/shap_{task}.png", dpi=125)
    plt.close(fig)


def main():
    train, _, _, alerts = inputs()
    plan = pd.read_csv(REPORTS / "folds.csv")
    training, valid, views = prepare_fold(*split_fold(train, plan, FOLD))
    columns = {task: views[view] for task, view in VIEWS.items()}
    models = fit_pair(training, columns)
    threshold = alerts["selected"]["threshold"]
    (REPORTS / "figures").mkdir(exist_ok=True)
    summary = {}
    for task, model in models.items():
        values, base, margin, residual = explain_raw(model, valid[columns[task]], task)
        name = "xgb_" + VIEWS[task]
        source = "rul" if task == "rul" else "alerts"
        stored = pd.read_csv(REPORTS / f"private/{source}_oof.csv", converters={name: float})
        expected = valid[KEYS].merge(
            stored.loc[stored.fold == FOLD], on=KEYS, how="left", validate="one_to_one"
        )
        scores = (
            bounded_rul(margin)
            if task == "rul"
            else model.predict_proba(valid[columns[task]])[:, 1].astype(float)
        )
        np.testing.assert_array_equal(scores, expected[name].to_numpy())
        cases = examples(task, valid, margin)
        draw(task, valid, values, base, margin, cases, threshold)
        summary[task] = dict(
            fold=FOLD,
            engines=len(valid),
            max_additivity_error=residual,
            mean_abs_shap=values.abs().mean().nlargest(8).to_dict(),
        )
        print(task, summary[task])
        for label, i in cases:
            phi = values.iloc[i]
            print(
                label,
                valid.iloc[i][KEYS + ["rul"]].to_dict(),
                base[i],
                margin[i],
                scores[i],
                phi.loc[phi.abs().nlargest(3).index].to_dict(),
            )
    (REPORTS / "shap_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
