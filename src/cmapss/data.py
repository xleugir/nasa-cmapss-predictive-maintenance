"""FD001 parsing, per-engine targets and evaluation alignment."""

from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["engine_id", "cycle", *SETTINGS, *SENSORS]


def read_trajectories(
    path: Path, expected_engines: int = 100, *, require_sorted: bool = False
) -> pd.DataFrame:
    """Validate every physical row and return trajectories in engine and cycle order."""
    with path.open(encoding="ascii") as stream:
        for number, line in enumerate(stream, start=1):
            if len(line.split()) != len(COLUMNS) or "\x00" in line:
                raise ValueError(f"Line {number}: expected 26 whitespace-separated fields")
    df = pd.read_csv(path, sep=r"\s+", header=None, dtype=float, keep_default_na=False)
    if df.shape[1] != len(COLUMNS) or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Expected 26 finite numbers per row")
    df.columns = COLUMNS
    for name in ("engine_id", "cycle"):
        if (df[name] < 1).any() or (df[name] % 1 != 0).any():
            raise ValueError(f"Invalid {name}")
        df[name] = df[name].astype("int64")
    if set(df.engine_id) != set(range(1, expected_engines + 1)):
        raise ValueError("Unexpected engine IDs")
    if (
        require_sorted
        and not pd.MultiIndex.from_frame(df[["engine_id", "cycle"]]).is_monotonic_increasing
    ):
        raise ValueError("Input must be ordered by engine and cycle")
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    if not df.cycle.eq(df.groupby("engine_id").cumcount() + 1).all():
        raise ValueError("Duplicate or missing cycles")
    return df


def training_targets(train: pd.DataFrame) -> pd.DataFrame:
    """Only for complete run-to-failure training trajectories. Exclude cycle of failure."""
    rul = train.groupby("engine_id").cycle.transform("max") - train.cycle
    labeled = train.assign(rul=rul, failure_30=rul.between(1, 30).astype("int8"))
    return labeled.loc[rul > 0].copy()


def training_inputs(labeled: pd.DataFrame) -> pd.DataFrame:
    """Select observable raw predictors only. Keep engine IDs separately for grouping."""
    return labeled[["cycle", *SETTINGS, *SENSORS]].copy()


def training_summary(train: pd.DataFrame) -> dict:
    """Summarize validated full trajectories and eligible cycle-level labels."""
    lengths = train.groupby("engine_id").size()
    labeled = training_targets(train)
    if labeled.empty:
        raise ValueError("No pre-failure observations")
    positives = int(labeled.failure_30.sum())
    return {
        "engines": len(lengths),
        "raw_rows": len(train),
        "fields": len(train.columns),
        "settings": len(SETTINGS),
        "sensors": len(SENSORS),
        "cycles_per_engine": {
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "max": int(lengths.max()),
        },
        "excluded_failure_rows": len(train) - len(labeled),
        "supervised_rows": len(labeled),
        "positive_cycles": positives,
        "negative_cycles": len(labeled) - positives,
        "positive_fraction": positives / len(labeled),
    }


def test_endpoints(test: pd.DataFrame, truth_path: Path) -> pd.DataFrame:
    """For final scoring only. Row i of the truth file belongs to engine i, starting at 1."""
    last = test.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1)
    last = last[["engine_id", "cycle"]].reset_index(drop=True)
    truth = pd.read_csv(truth_path, sep=r"\s+", header=None, dtype=float)
    if truth.shape != (len(last), 1) or last.engine_id.tolist() != list(range(1, len(last) + 1)):
        raise ValueError("RUL/engine alignment error")
    values = truth.iloc[:, 0]
    if not np.isfinite(values).all() or (values <= 0).any() or (values % 1 != 0).any():
        raise ValueError("Expected positive integer test RUL values")
    return last.assign(rul=values.astype("int64"), failure_30=values.le(30).astype("int8"))
