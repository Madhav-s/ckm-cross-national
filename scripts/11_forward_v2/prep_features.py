"""Feature preparation: Set B v2 lock, encoding, imputation with missingness indicators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer

from paths import (
    CATEGORICAL_V2,
    FEATURE_SETS_V2,
    ORDINAL_MAPS,
    OUT_V2,
    SET_B_BASE,
    SET_B_V2_CANDIDATES,
    SET_B_V2_INTERSECTION,
)


def lock_set_b_v2(nhanes: pd.DataFrame, knhanes: pd.DataFrame) -> list[str]:
    """Intersect base Set B + v2 candidates available in both cohorts (<95% missing)."""
    OUT_V2.mkdir(parents=True, exist_ok=True)
    candidates = SET_B_BASE + SET_B_V2_CANDIDATES
    rows = []
    final = []
    for feat in SET_B_BASE:
        in_n = feat in nhanes.columns
        in_k = feat in knhanes.columns
        miss_n = nhanes[feat].isna().mean() if in_n else 1.0
        miss_k = knhanes[feat].isna().mean() if in_k else 1.0
        ok = in_n and in_k and miss_n < 0.95 and miss_k < 0.95
        rows.append(
            {
                "feature": feat,
                "in_nhanes": in_n,
                "in_knhanes": in_k,
                "pct_missing_nhanes": 100 * miss_n if in_n else 100,
                "pct_missing_knhanes": 100 * miss_k if in_k else 100,
                "in_intersection": ok,
            }
        )
        if ok:
            final.append(feat)
    for feat in SET_B_V2_CANDIDATES:
        in_n = feat in nhanes.columns
        in_k = feat in knhanes.columns
        miss_n = nhanes[feat].isna().mean() if in_n else 1.0
        miss_k = knhanes[feat].isna().mean() if in_k else 1.0
        ok = in_n and in_k and miss_n < 0.95 and miss_k < 0.95
        rows.append(
            {
                "feature": feat,
                "in_nhanes": in_n,
                "in_knhanes": in_k,
                "pct_missing_nhanes": 100 * miss_n if in_n else 100,
                "pct_missing_knhanes": 100 * miss_k if in_k else 100,
                "in_intersection": ok,
            }
        )
        if ok:
            final.append(feat)
    pd.DataFrame(rows).to_csv(OUT_V2 / "set_b_v2_candidates.csv", index=False)
    pd.DataFrame({"feature": final}).to_csv(SET_B_V2_INTERSECTION, index=False)
    nhanes_only = [f for f in ("lux_cap", "lux_kpa", "hscrp_mg_l") if f in nhanes.columns]
    pd.DataFrame({"feature": nhanes_only}).to_csv(OUT_V2 / "set_b_v2_nhanes_only.csv", index=False)
    cfg = {
        "set_b_v2_features": final,
        "categorical": [c for c in CATEGORICAL_V2 if c in final],
        "missingness_indicator_threshold": 0.05,
    }
    FEATURE_SETS_V2.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return final


def load_set_b_v2() -> list[str]:
    if SET_B_V2_INTERSECTION.exists():
        df = pd.read_csv(SET_B_V2_INTERSECTION)
        return df["feature"].tolist()
    return list(SET_B_BASE)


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
