"""Fold-local classifiers for a failure within the next 30 cycles."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from cmapss.modeling import KEYS, PARAMS, prepare_fold
from cmapss.validation import FOLDS, split_fold

SETTINGS = {
    "prior": dict(strategy="prior", random_state=42),
    "forest": dict(PARAMS["forest"], criterion="gini"),
    "xgb": dict(PARAMS["xgb"], objective="binary:logistic"),
}
VIEWS = {"prior": ("age",), "forest": ("current", "history"), "xgb": ("current", "history")}
SCORES = ["prior", "forest_current", "forest_history", "xgb_current", "xgb_history"]


def make_classifier(family):
    """Build an unfitted classifier with the predeclared CPU settings."""
    factories = {"prior": DummyClassifier, "forest": RandomForestClassifier, "xgb": XGBClassifier}
    return factories[family](**SETTINGS[family])


def aligned_rul(plan, regression):
    """Join only the frozen regression winner, never the truth column."""
    keys = [*KEYS, "fold"]
    expected = plan.rename(columns={"cutoff": "cycle"})
    aligned = expected.merge(
        regression[keys + ["xgb_current"]], on=keys, how="left", validate="one_to_one"
    )
    predictions = aligned.xgb_current
    if (
        len(regression) != len(plan)
        or not np.isfinite(predictions).all()
        or (predictions < 0).any()
    ):
        raise ValueError("Invalid or missing regression predictions for the fixed plan")
    return predictions.to_numpy()


def classify_oof(train, plan, regression):
    """Generate one score per engine and candidate, keeping all labels separate."""
    predicted = aligned_rul(plan, regression)
    parts = []
    for fold in FOLDS:
        fit, observed, truth = split_fold(train, plan, fold)
        training, valid, views = prepare_fold(fit, observed, truth)
        y = training.rul.between(1, 30).astype(int)
        if y.nunique() != 2:
            raise ValueError("Training requires both classes")
        rows = truth[KEYS + ["failure_30"]].copy()
        rows["fold"] = fold
        for family, options in VIEWS.items():
            for view in options:
                columns = views[view]
                model = make_classifier(family)
                model.fit(training[columns], y)
                positive = list(model.classes_).index(1)
                name = family if family == "prior" else f"{family}_{view}"
                rows[name] = model.predict_proba(valid[columns])[:, positive].astype(float)
        parts.append(rows)
    oof = pd.concat(parts, ignore_index=True).sort_values("engine_id").reset_index(drop=True)
    if not oof[["engine_id", "fold", "cycle"]].rename(columns={"cycle": "cutoff"}).equals(plan):
        raise ValueError("Unexpected validation endpoints")
    oof["rul_alert"] = (predicted <= 30).astype(int)
    return oof
