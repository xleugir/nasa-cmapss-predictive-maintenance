"""Tree SHAP decompositions for the two selected XGBoost objectives."""

import numpy as np
import pandas as pd
import shap
from scipy.special import expit


def explain_raw(model, x, task):
    """Verify local accuracy against native margins and the positive class."""
    if task not in ("rul", "risk"):
        raise ValueError("Unknown task")
    margin = model.predict(x, output_margin=True).astype(float)
    if task == "risk":
        np.testing.assert_array_equal(model.classes_, [0, 1])
        np.testing.assert_allclose(expit(margin), model.predict_proba(x)[:, 1], atol=1e-6)
    else:
        np.testing.assert_allclose(margin, model.predict(x), atol=1e-6)
    explainer = shap.TreeExplainer(
        model, model_output="raw", feature_perturbation="tree_path_dependent"
    )
    explanation = explainer(x)
    values = pd.DataFrame(explanation.values, columns=x.columns, dtype=float)
    base = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    reconstructed = base + values.sum(axis=1).to_numpy()
    np.testing.assert_allclose(reconstructed, margin, atol=2e-4, rtol=1e-5)
    return values, base, margin, float(np.max(np.abs(reconstructed - margin)))
