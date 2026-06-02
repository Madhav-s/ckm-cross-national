"""Fix 3 feature preparation: cohort-audit missingness + categorical unknown."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from data_io import load_cohort
from paths import CATEGORICAL_V3, ORDINAL_MAPS, OUT_V3, SET_B_V2_INTERSECTION
from prep_features_v2 import encode_frame


def missingness_audit(features: list[str]) -> pd.DataFrame:
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort)
        for feat in features:
            if feat not in df.columns:
                pct = 100.0
            else:
                pct = 100.0 * df[feat].isna().mean()
            rows.append({"cohort": cohort, "feature": feat, "pct_missing": pct})
    wide = pd.DataFrame(rows)
    pivot = wide.pivot(index="feature", columns="cohort", values="pct_missing").reset_index()
    pivot.columns.name = None
    pivot["either_cohort_gt5pct"] = (pivot.get("NHANES", 0) > 5) | (pivot.get("KNHANES", 0) > 5)
    out = OUT_V3 / "missingness_audit.csv"
    pivot.to_csv(out, index=False)
    return pivot


class FeaturePreparerV3:
    def __init__(
        self,
        features: list[str],
        *,
        audit: pd.DataFrame | None = None,
        miss_threshold: float = 0.05,
    ):
        self.features = features
        self.miss_threshold = miss_threshold
        self.audit = audit
        self.imputer: SimpleImputer | None = None
        self.miss_indicator_cols: list[str] = []
        self.categorical_unknown_cols: list[str] = []

    def _needs_indicator(self, col: str) -> bool:
        if self.audit is not None and col in self.audit["feature"].values:
            row = self.audit[self.audit["feature"] == col].iloc[0]
            return bool(row.get("either_cohort_gt5pct", False))
        return False

    def fit(self, X: pd.DataFrame) -> "FeaturePreparerV3":
        self._active_features = [f for f in self.features if f in X.columns]
        raw = X[self._active_features].copy()
        self.miss_indicator_cols = []
        indicators = pd.DataFrame(index=X.index)
        for col in self._active_features:
            if self._needs_indicator(col) or raw[col].isna().mean() > self.miss_threshold:
                ind = f"{col}_is_missing"
                indicators[ind] = raw[col].isna().astype(int)
                self.miss_indicator_cols.append(ind)
        Xe = encode_frame(X, self._active_features)
        for col in self._active_features:
            if col in CATEGORICAL_V3 and (self._needs_indicator(col) or raw[col].isna().mean() > self.miss_threshold):
                Xe.loc[raw[col].isna(), col] = -1
                self.categorical_unknown_cols.append(col)
        Xe = pd.concat([Xe, indicators], axis=1)
        self.imputer = SimpleImputer(strategy="median")
        self.imputer.fit(Xe)
        self._fit_cols = list(Xe.columns)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        raw = X[self._active_features].copy()
        indicators = pd.DataFrame(index=X.index)
        for ind in self.miss_indicator_cols:
            col = ind.replace("_is_missing", "")
            indicators[ind] = raw[col].isna().astype(int) if col in raw.columns else 0
        Xe = encode_frame(X, self._active_features)
        for col in self.categorical_unknown_cols:
            if col in Xe.columns:
                Xe.loc[raw[col].isna(), col] = -1
        Xe = pd.concat([Xe, indicators], axis=1)
        for c in self._fit_cols:
            if c not in Xe.columns:
                Xe[c] = np.nan
        return self.imputer.transform(Xe[self._fit_cols])

    @property
    def n_features_out(self) -> int:
        return len(self._fit_cols) if hasattr(self, "_fit_cols") else len(self.features)


def load_harmonized_features() -> list[str]:
    df = pd.read_csv(SET_B_V2_INTERSECTION)
    return df["feature"].tolist()
