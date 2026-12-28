"""Exploratory sensor drift relative to early training cycles."""

from dataclasses import dataclass

import pandas as pd

from cmapss.features import feature_table


@dataclass(frozen=True)
class DriftReference:
    """Fold-specific parameters, independent of validation measurements."""

    center: pd.Series
    scale: pd.Series
    threshold: float


def _index(table: pd.DataFrame, center: pd.Series, scale: pd.Series) -> pd.Series:
    means = table[[f"{name}_mean_10" for name in center.index]]
    standardized = (means.to_numpy() - center.to_numpy()) / scale.to_numpy()
    return pd.Series(abs(standardized).mean(axis=1), index=table.index)


def fit_reference(fit: pd.DataFrame, sensors: list[str]) -> DriftReference:
    """Use raw early measurements for scaling and early scores for calibration."""
    early = fit.loc[fit.cycle <= 20]
    if (
        not fit.groupby("engine_id").size().index.equals(early.groupby("engine_id").size().index)
        or not early.groupby("engine_id").size().eq(20).all()
    ):
        raise ValueError("Expected the first 20 cycles of every fitting engine")
    active = [s for s in sensors if early[s].nunique() > 1]
    if not active:
        raise ValueError("No varying early-life sensor")
    table = feature_table(early, active, windows=(10,))
    center = table[active].mean()
    scale = table[active].std(ddof=0)
    scores = _index(table, center, scale)
    return DriftReference(center, scale, float(scores.quantile(0.95)))


def drift_history(table: pd.DataFrame, reference: DriftReference) -> pd.DataFrame:
    """Score an ordered feature table starting at cycle one for each engine."""
    result = table[["engine_id", "cycle"]].copy()
    if not result.cycle.eq(result.groupby("engine_id").cumcount() + 1).all():
        raise ValueError("Drift alerts require consecutive histories from cycle one")
    result["drift"] = _index(table, reference.center, reference.scale)
    above = result.drift.gt(reference.threshold)
    groups = above.groupby(result.engine_id)
    result["alert"] = above & groups.shift(1, fill_value=False) & groups.shift(2, fill_value=False)
    return result
