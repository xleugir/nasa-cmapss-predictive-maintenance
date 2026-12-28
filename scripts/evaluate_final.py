"""One-time evaluation of the frozen FD001 models on official endpoints."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from matplotlib.figure import Figure

from cmapss.artifacts import MODEL_VERSION, load_bundle
from cmapss.data import read_trajectories
from cmapss.evaluation import bootstrap, measures, score_endpoints

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "76c7b17c5bc1cac907dd89941cf5abae2716c78c"


def plot(rows, metrics, output):
    """Show agreement, signed error and confusion without engine identifiers."""
    fig = Figure(figsize=(13, 4.7), layout="constrained")
    a, b, c = fig.subplots(1, 3)
    fig.suptitle("FD001   /   Official test     •     One endpoint per engine", weight="bold")
    limit = max(rows.rul.max(), rows.predicted_rul.max()) * 1.05
    a.plot([0, limit], [0, limit], "--", color="#64748b")
    a.scatter(rows.rul, rows.predicted_rul, alpha=0.75, color="#007669", edgecolors="white")
    a.set(
        xlim=(0, limit),
        ylim=(0, limit),
        xlabel="Observed RUL (cycles)",
        ylabel="Predicted RUL (cycles)",
        title="Remaining life",
    )
    a.set_aspect("equal")
    b.hist(rows.error, bins="auto", color="#224e9b", edgecolor="white")
    b.axvline(0, color="#db5728", linestyle="--")
    b.set(xlabel="Predicted minus observed (cycles)", ylabel="Engines", title="Signed errors")
    counts = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    c.imshow([[0, 1], [1, 0]], cmap="Pastel2", vmin=0, vmax=4)
    for i, labels in enumerate([("TN", "FP"), ("FN", "TP")]):
        for j, label in enumerate(labels):
            c.text(j, i, f"{label}\n{counts[i][j]}", ha="center", va="center", fontsize=16)
    c.set_xticks([0, 1], ["No alert", "Alert"])
    c.set_yticks([0, 1], ["> 30", "1–30"])
    c.set(ylabel="Observed RUL (cycles)", title="30-cycle decisions")
    fig.savefig(output, format="png", dpi=140)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(root, *, expected=100, draws=2000):
    reports = root / "reports"
    result = reports / "test_metrics.json"
    private = reports / "private/test_predictions.csv"
    figure = reports / "figures/test_results.png"
    for path in (result, private, figure):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    docs = root / "docs"
    manifest = json.loads((docs / "fd001_manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["files_sha256"]
    folder = root / "artifacts" / MODEL_VERSION
    bundle = load_bundle(folder)
    config = bundle[1]
    if config != json.loads((docs / "model_config.json").read_text(encoding="utf-8")) or (
        config["training_sha256"] != hashes["train_FD001.txt"]
    ):
        raise ValueError("Frozen configuration mismatch")
    raw = root / "data/raw"
    test, truth = raw / "test_FD001.txt", raw / "RUL_FD001.txt"
    if digest(test) != hashes[test.name]:
        raise ValueError("Unexpected test trajectories")
    history = read_trajectories(test, expected_engines=expected, require_sorted=True)
    rows = score_endpoints(history, bundle, truth, expected)
    if digest(truth) != hashes[truth.name]:
        raise ValueError("Unexpected truth file")
    threshold = config["threshold"]
    metrics = measures(rows, threshold)
    report = dict(
        protocol="FD001 official test, last visible cycle per engine, uncapped RUL, positive at 1-30 cycles, score >= threshold",
        frozen_commit=FROZEN,
        model_version=MODEL_VERSION,
        models={"rul": "xgb_current", "risk": "xgb_history"},
        files_sha256=hashes,
        model_sha256={p.name: digest(p) for p in (folder / "rul.ubj", folder / "risk.ubj")},
        scoring_sha256={
            p.name: digest(p) for p in (Path(__file__), ROOT / "src/cmapss/evaluation.py")
        },
        engines=len(rows),
        observations=len(history),
        positives=int(rows.failure_30.sum()),
        negatives=int((rows.failure_30 == 0).sum()),
        alerts=int(rows.alert_30.sum()),
        metrics=metrics,
        bootstrap=bootstrap(rows, threshold, draws),
    )
    content = json.dumps(report, indent=2, allow_nan=False)
    rows.to_csv(private, index=False, mode="x")
    with figure.open("xb") as stream:
        plot(rows, metrics, stream)
    with result.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
    print(metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--final", action="store_true", required=True, help="Open official labels once"
    )
    parser.parse_args(argv)
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            FROZEN,
            "--",
            "src/cmapss",
            "docs/model_config.json",
            "docs/fd001_manifest.json",
            "uv.lock",
            "reports/validation_models.csv",
            "reports/alerts.json",
            ":(exclude)src/cmapss/evaluation.py",
        ],
        cwd=ROOT,
        check=True,
    )
    evaluate(ROOT)


if __name__ == "__main__":
    main()
