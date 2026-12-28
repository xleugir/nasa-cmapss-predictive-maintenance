"""Run the fixed FD001 regression benchmark without reading official test data."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from cmapss.data import read_trajectories
from cmapss.modeling import PARAMS, benchmark, leaderboard

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    path = ROOT / "data/raw/train_FD001.txt"
    manifest = json.loads((ROOT / "docs/fd001_manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["files_sha256"][path.name]:
        raise ValueError("Training fingerprint mismatch")
    train = read_trajectories(path, require_sorted=True)
    plan = pd.read_csv(REPORTS / "folds.csv")
    oof, timings = benchmark(train, plan)
    scores = leaderboard(oof)
    private = REPORTS / "private"
    private.mkdir(exist_ok=True)
    oof.to_csv(private / "rul_oof.csv", index=False)
    timings.to_csv(private / "rul_timings.csv", index=False)
    scores.to_csv(REPORTS / "rul_comparison_v2.csv", index=False)
    metadata = dict(
        training_sha256=digest,
        parameters=PARAMS,
        fit_predict_seconds=timings.groupby("candidate").seconds.sum().round(6).to_dict(),
    )
    (REPORTS / "rul_run_v2.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
