"""Native XGBoost bundles for trusted local FD001 training runs."""

import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from cmapss.classification import SETTINGS, make_classifier
from cmapss.features import WINDOWS, feature_table, predictor_sets
from cmapss.modeling import PARAMS, bounded_rul, make_regressor

VIEWS = {"rul": "current", "risk": "history"}
MODEL_VERSION = "fd001-v2"


def configuration(sensors, threshold, digest):
    """Describe the exact transformations, model inputs and training environment."""
    views = predictor_sets(sensors)
    return dict(
        model_version=MODEL_VERSION,
        training_sha256=digest,
        threshold=threshold,
        horizon=30,
        comparison=">=",
        rul_floor=0,
        split_seed=42,
        transform=dict(
            sensors=sensors,
            windows=list(WINDOWS),
            min_periods=1,
            std_ddof=0,
            reduction="independent windows, centered standard deviation",
            slope="endpoint change per elapsed cycle",
            settings=False,
            scaling=False,
        ),
        columns={task: views[view] for task, view in VIEWS.items()},
        parameters={"rul": PARAMS["xgb"], "risk": SETTINGS["xgb"]},
        versions={
            "python": platform.python_version(),
            **{p: version(p) for p in ["numpy", "pandas", "scikit-learn", "xgboost", "shap"]},
        },
    )


def fit_pair(table, columns):
    """Fit the selected estimators on eligible rows with aligned targets."""
    return {
        "rul": make_regressor("xgb").fit(table[columns["rul"]], table.rul),
        "risk": make_classifier("xgb").fit(
            table[columns["risk"]], table.rul.between(1, 30).astype(int)
        ),
    }


def predict_pair(models, config, history):
    """Apply the serialized ordered inputs to a validated history."""
    spec = config["transform"]
    table = feature_table(history, spec["sensors"], windows=spec["windows"])
    columns = config["columns"]
    rul = bounded_rul(models["rul"].predict(table[columns["rul"]]))
    positive = list(models["risk"].classes_).index(1)
    risk = models["risk"].predict_proba(table[columns["risk"]])[:, positive].astype(float)
    if not np.isfinite(risk).all():
        raise ValueError("Non-finite risk score")
    return rul, risk, risk >= config["threshold"]


def save_bundle(folder, models, config):
    """Write native models and JSON metadata only to a new directory."""
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for task, model in models.items():
        path = folder / f"{task}.ubj"
        model.save_model(path)
        hashes[task] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "metadata.json").write_text(
        json.dumps(dict(config=config, sha256=hashes), indent=2), encoding="utf-8"
    )


def load_bundle(folder):
    """Load only a trusted local directory. Checksums detect accidental changes."""
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["config"]
    if config["model_version"] != MODEL_VERSION:
        raise ValueError("Incompatible feature version")
    models = {}
    for task, kind in [("rul", XGBRegressor), ("risk", XGBClassifier)]:
        path = folder / f"{task}.ubj"
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"][task]:
            raise ValueError(f"Corrupted {task} model")
        model = kind(n_jobs=4)
        model.load_model(path)
        if list(model.feature_names_in_) != config["columns"][task]:
            raise ValueError(f"Unexpected {task} columns")
        models[task] = model
    return models, config
