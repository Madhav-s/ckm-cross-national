"""Shared data prep for CKD/CVD models."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from common import MedianModeImputer, encode_categoricals
from feature_sets import CATEGORICAL_CKD_CVD


def prep_xy_custom(
    df: pd.DataFrame,
    idx: np.ndarray,
    y: np.ndarray,
    features: list[str],
    imputer: MedianModeImputer | None = None,
) -> tuple[pd.DataFrame, np.ndarray, MedianModeImputer]:
    cont = [c for c in features if c not in CATEGORICAL_CKD_CVD]
    cat = [c for c in features if c in CATEGORICAL_CKD_CVD]
    sub = encode_categoricals(df.iloc[idx][features].copy())
    y_arr = np.asarray(y).astype(int)
    if imputer is None:
        imputer = MedianModeImputer(cont, cat)
        sub = imputer.fit_transform(sub)
    else:
        sub = imputer.transform(sub)
    return sub, y_arr, imputer


def get_outcome_y(outcomes: pd.DataFrame, outcome_key: str) -> np.ndarray:
    if outcome_key not in outcomes.columns:
        raise KeyError(outcome_key)
    return outcomes[outcome_key].fillna(0).astype(int).to_numpy()
