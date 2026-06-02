"""V2-compatible feature preparation (train-only median impute + _missing indicators)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from paths import ORDINAL_MAPS, SET_B_V2_INTERSECTION


def load_set_b_v2() -> list[str]:
    df = pd.read_csv(SET_B_V2_INTERSECTION)
    return df["feature"].tolist()


def encode_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    use = [f for f in features if f in df.columns]
    out = df[use].copy()
    for col in features:
        if col in ORDINAL_MAPS:
            out[col] = out[col].map(ORDINAL_MAPS[col])
    return out


class FeaturePreparer:
    def __init__(self, features: list[str], *, miss_threshold: float = 0.05):
        self.features = features
        self.miss_threshold = miss_threshold
        self.imputer: SimpleImputer | None = None
        self.miss_indicator_cols: list[str] = []

    def fit(self, X: pd.DataFrame) -> "FeaturePreparer":
        self._active_features = [f for f in self.features if f in X.columns]
        Xe = encode_frame(X, self._active_features)
        self.miss_indicator_cols = []
        extra = pd.DataFrame(index=Xe.index)
        for col in self._active_features:
            if Xe[col].isna().mean() > self.miss_threshold:
                ind = f"{col}_missing"
                extra[ind] = Xe[col].isna().astype(int)
                self.miss_indicator_cols.append(ind)
        Xe = pd.concat([Xe, extra], axis=1)
        self.imputer = SimpleImputer(strategy="median")
        self.imputer.fit(Xe)
        self._fit_cols = list(Xe.columns)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xe = encode_frame(X, self._active_features)
        extra = pd.DataFrame(index=Xe.index)
        for ind in self.miss_indicator_cols:
            col = ind.replace("_missing", "")
            extra[ind] = Xe[col].isna().astype(int) if col in Xe.columns else 0
        Xe = pd.concat([Xe, extra], axis=1)
        for c in self._fit_cols:
            if c not in Xe.columns:
                Xe[c] = np.nan
        return self.imputer.transform(Xe[self._fit_cols])

    @property
    def n_features_out(self) -> int:
        return len(self._fit_cols) if hasattr(self, "_fit_cols") else len(self.features)
