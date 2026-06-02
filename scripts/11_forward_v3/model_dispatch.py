"""Dispatch predictions for best v3 ordinal model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ordinal_models_v3 import (
    HAS_MORD,
    HAS_ORDERED,
    predict_mord_at,
    predict_ordered_model,
    predict_xgb_cumulative,
    predict_xgb_standard,
)
from paths import BEST_MODEL_CONFIG, OUT_V3

PRIMARY_V33 = OUT_V3 / "_artifacts" / "primary_predictor_v3_3.json"


def load_best_model_name() -> str:
    if PRIMARY_V33.exists():
        return json.loads(PRIMARY_V33.read_text(encoding="utf-8"))["primary_predictor"]
    if BEST_MODEL_CONFIG.exists():
        return json.loads(BEST_MODEL_CONFIG.read_text(encoding="utf-8"))["model"]
    return "xgboost_softmax"


def predict_best(name: str, X_train, y_train, X_test, **kwargs) -> np.ndarray:
    if name in ("xgboost_softmax", "softmax"):
        return predict_xgb_standard(X_train, y_train, X_test)
    if name in ("xgboost_cumulative_isotonic", "cumulative"):
        return predict_xgb_cumulative(X_train, y_train, X_test, **kwargs)[0]
    if name == "ordered_logit":
        return predict_ordered_model(X_train, y_train, X_test)
    if name == "mord_logistic_at":
        return predict_mord_at(X_train, y_train, X_test)
    raise ValueError(f"Unknown model: {name}")
