"""Causal features for one or more engines. Call before trimming to endpoints."""

import numpy as np
import pandas as pd

from cmapss.data import SENSORS


def feature_table(df: pd.DataFrame, sensors: list[str], windows=(5, 10, 20)) -> pd.DataFrame:
    """Input is a validated history. Warm-up uses available cycles, with zero initial drift."""
    if not sensors or not set(sensors).issubset(SENSORS) or len(set(sensors)) != len(sensors):
        raise ValueError("Pass a unique, non-empty list of sensor names")
    if not windows or any(not isinstance(w, int) or w < 2 for w in windows):
        raise ValueError("Windows must be integers >= 2")
    keys = ["engine_id", "cycle"]
    x = df[keys + sensors].sort_values(keys).reset_index(drop=True)
    if x.duplicated(keys).any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Duplicate key or non-finite value")
    groups = x.groupby("engine_id", sort=False)
    if groups.cycle.diff().dropna().ne(1).any():
        raise ValueError("Non-consecutive cycles")
    # Keep keys for joins. Only cycle and sensor-derived columns may enter a model.
    parts = [x]
    for w in windows:
        roll = groups[sensors].rolling(w, min_periods=1)
        means = roll.mean().droplevel(0)
        stds = roll.std(ddof=0).droplevel(0)
        # Secant slope across the available portion of this window.
        start = groups[sensors].shift(w - 1).fillna(groups[sensors].transform("first"))
        steps = groups.cumcount().clip(lower=1, upper=w - 1)
        slope = (x[sensors] - start).div(steps, axis=0)
        parts.extend(
            [
                means.add_suffix(f"_mean_{w}"),
                stds.add_suffix(f"_std_{w}"),
                slope.add_suffix(f"_slope_{w}"),
            ]
        )
    return pd.concat(parts, axis=1)
