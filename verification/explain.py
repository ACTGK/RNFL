"""TreeSHAP explanations of verifier decisions.

Native XGBoost ``pred_contribs=True`` implements exact TreeSHAP in the
positive-class log-odds space: for every sample the contributions plus the
bias term sum to the raw model margin, whose logistic transform is the
predicted RNFL-defect probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb


def shap_contributions(model: xgb.XGBClassifier, matrix: np.ndarray,
                       columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-sample, per-feature SHAP values (log-odds) and the base value."""
    booster = model.get_booster()
    matrix = np.asarray(matrix, dtype=float)
    dm = xgb.DMatrix(matrix, feature_names=list(columns), missing=np.nan)
    contributions = booster.predict(dm, pred_contribs=True).astype(float)
    margin = booster.predict(dm, output_margin=True).astype(float)
    if not np.allclose(contributions.sum(axis=1), margin, atol=1e-5):
        raise AssertionError("SHAP contributions do not reconstruct the model margin")
    base_value = contributions[:, -1]
    frame = pd.DataFrame(contributions[:, :-1], columns=list(columns))
    return frame, base_value


def global_importance(shap_frame: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, descending."""
    importance = shap_frame.abs().mean(axis=0).sort_values(ascending=False)
    return importance.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
