"""RNFL defect verification with an XGBoost classifier.

The classifier receives the aggregated feature vector (``FEATURE_COLUMNS``,
missing entries kept as NaN) and returns the RNFL-defect probability. A
detected region is classified as an RNFL defect when the probability is
greater than or equal to ``PROBABILITY_THRESHOLD``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from .biomarkers import FEATURE_COLUMNS

SEED = 20260916
PROBABILITY_THRESHOLD = 0.5
XGB_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "learning_rate": 0.05,
    "n_estimators": 100,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}


def make_xgb(params: dict[str, Any], scale_pos_weight: float) -> xgb.XGBClassifier:
    """XGBoost classifier with the binary logistic objective and the given hyper-parameters."""
    return xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", tree_method="hist",
        max_depth=int(params["max_depth"]), learning_rate=float(params["learning_rate"]),
        n_estimators=int(params["n_estimators"]), subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        min_child_weight=1, reg_lambda=1.0, scale_pos_weight=scale_pos_weight,
        random_state=SEED, n_jobs=1, verbosity=0,
    )


def feature_matrix(table: pd.DataFrame, columns: list[str] = list(FEATURE_COLUMNS)) -> np.ndarray:
    """Select the feature columns in canonical order as a float matrix (NaN preserved)."""
    missing = [name for name in columns if name not in table.columns]
    if missing:
        raise ValueError(f"Feature table lacks columns: {missing}")
    return table.loc[:, columns].to_numpy(dtype=float)


def fit_verifier(table: pd.DataFrame, label_column: str = "label",
                 columns: list[str] = list(FEATURE_COLUMNS)) -> tuple[xgb.XGBClassifier, dict[str, Any]]:
    """Fit the verifier on an image-level training table.

    ``scale_pos_weight`` is the ratio of defect-negative to defect-positive
    training images.
    """
    labels = table[label_column].to_numpy(dtype=int)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Training table needs both defect-positive and defect-negative images")
    model = make_xgb(XGB_PARAMS, negatives / positives)
    model.fit(feature_matrix(table, columns), labels)
    metadata = {
        "feature_columns": list(columns),
        "probability_threshold": PROBABILITY_THRESHOLD,
        "hyper_parameters": {**XGB_PARAMS, "min_child_weight": 1, "reg_lambda": 1.0,
                             "objective": "binary:logistic", "tree_method": "hist",
                             "random_state": SEED},
        "scale_pos_weight": negatives / positives,
        "training_images": int(len(labels)),
        "training_defect_positive": positives,
        "training_defect_negative": negatives,
        "xgboost_version": xgb.__version__,
    }
    return model, metadata


def save_verifier(model: xgb.XGBClassifier, metadata: dict[str, Any], directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_model(directory / "verifier.json")
    (directory / "model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                   encoding="utf-8")


def load_verifier(directory: Path) -> tuple[xgb.XGBClassifier, dict[str, Any]]:
    """Load a saved verifier (``verifier.json`` booster + ``model_metadata.json``)."""
    directory = Path(directory)
    metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    model = xgb.XGBClassifier()
    model.load_model(directory / "verifier.json")
    return model, metadata


def predict_probability(model: xgb.XGBClassifier, matrix: np.ndarray) -> np.ndarray:
    """RNFL-defect probability for each row of the aggregated feature matrix."""
    return model.predict_proba(np.asarray(matrix, dtype=float))[:, 1]
