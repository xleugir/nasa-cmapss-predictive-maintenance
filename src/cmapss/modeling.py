"""CPU regressors and fold-local preparation for the FD001 benchmark."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from cmapss.data import training_targets
from cmapss.features import age_reference, feature_table, predictor_sets, select_sensors
from cmapss.metrics import regression_metrics
from cmapss.validation import FOLDS, split_fold

KEYS = ["engine_id", "cycle"]
COMMON = dict(random_state=42, n_jobs=4)
PARAMS = {
    "median": dict(strategy="median"),
    "age": dict(strategy="median_by_cycle", extrapolation="last_available"),
    "forest": dict(
        **COMMON, n_estimators=100, max_depth=16, max_features="sqrt", min_samples_leaf=4
    ),
    "xgb": dict(
        **COMMON,
        objective="reg:squarederror",
        tree_method="hist",
        device="cpu",
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
    ),
}
CANDIDATES = [("median", "age"), ("age", "age")] + [
    (model, view) for model in ("forest", "xgb") for view in ("current", "history")
]


def bounded_rul(values) -> np.ndarray:
    """Apply the shared lower bound without rounding continuous predictions."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected a finite prediction vector")
    return np.maximum(values, 0.0)


def make_regressor(name: str):
    """Build a fresh estimator for each fold."""
    factories = {"median": DummyRegressor, "forest": RandomForestRegressor, "xgb": XGBRegressor}
    return factories[name](**PARAMS[name])


def prepare_fold(fit, observed, truth):
    """Align training targets and held-out endpoints by engine and cycle."""
    eligible = training_targets(fit)
    sensors = select_sensors(eligible)
    training = feature_table(eligible, sensors).merge(
        eligible[KEYS + ["rul"]], on=KEYS, validate="one_to_one", how="left"
    )
    history = feature_table(observed, sensors)
    last = history.groupby("engine_id").tail(1)
    validation = truth[KEYS + ["rul"]].merge(last, on=KEYS, how="left", validate="one_to_one")
    if validation.isna().any().any() or training.rul.isna().any():
        raise ValueError("Unmatched feature and target keys")
    return training, validation, predictor_sets(sensors)


def benchmark(train: pd.DataFrame, plan: pd.DataFrame):
    """Return one row per held-out engine, with a prediction per candidate."""
    parts, timings = [], []
    for fold in FOLDS:
        training, validation, views = prepare_fold(*split_fold(train, plan, fold))
        rows = validation[KEYS + ["rul"]].copy()
        rows["fold"] = fold
        for model, view in CANDIDATES:
            name = model if view == "age" else f"{model}_{view}"
            columns = views[view]
            start = perf_counter()
            if model == "age":
                raw = age_reference(training, validation.cycle)
            else:
                estimator = make_regressor(model)
                estimator.fit(training[columns], training.rul)
                raw = estimator.predict(validation[columns])
            rows[name] = bounded_rul(raw)
            timings.append(
                dict(
                    fold=fold,
                    candidate=name,
                    train_rows=len(training),
                    predictors=0 if model == "median" else len(columns),
                    seconds=round(perf_counter() - start, 6),
                )
            )
        parts.append(rows)
    oof = pd.concat(parts, ignore_index=True).sort_values("engine_id").reset_index(drop=True)
    actual = oof[["engine_id", "fold", "cycle"]].rename(columns={"cycle": "cutoff"})
    if not actual.equals(plan) or not oof.engine_id.is_unique:
        raise ValueError("Out-of-fold predictions do not match the fixed plan")
    return oof, pd.DataFrame(timings)


def leaderboard(oof: pd.DataFrame) -> pd.DataFrame:
    """Rank candidates on pooled predictions using the predeclared tie-break."""
    predictions = oof.drop(columns=[*KEYS, "fold", "rul"])
    scores = [
        dict(candidate=name, engines=len(oof), **regression_metrics(oof.rul, values))
        for name, values in predictions.items()
    ]
    return pd.DataFrame(scores).sort_values(["mae", "rmse"], ignore_index=True)
