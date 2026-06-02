"""Shared utilities for Phase 4 internal validation."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, train_test_split


ROOT = Path(__file__).resolve().parents[2]

LIPID_RATIO_FEATURES = ["tg_hdl_ratio", "ldl_hdl_ratio", "non_hdl"]

SET_B_FEATURES = [
    "bun",
    "bun_creatinine_ratio",
    "tg_hdl_ratio",
    "tc_hdl_ratio",
    "ldl_hdl_ratio",
    "non_hdl",
    "alt",
    "ast",
    "hemoglobin",
    "hematocrit",
    "rbc",
    "wbc",
    "platelets",
    "alcohol_category",
    "pa_met_min_week",
    "pa_category",
    "education_2level",
    "indfmpir",
    "income_quintile_harmonized",
    "uric_acid",
    "mcv",
    "mch",
    "mchc",
]

SET_B_20_FEATURES = [f for f in SET_B_FEATURES if f not in LIPID_RATIO_FEATURES]

CATEGORICAL_FEATURES = ["alcohol_category", "pa_category", "education_2level"]
CONTINUOUS_FEATURES = [c for c in SET_B_FEATURES if c not in CATEGORICAL_FEATURES]
CONTINUOUS_FEATURES_20 = [c for c in SET_B_20_FEATURES if c not in CATEGORICAL_FEATURES]


def save_split_indices(path: Path, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train_idx=train_idx, test_idx=test_idx)


def load_split_indices(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["train_idx"], data["test_idx"]

ORDINAL_MAPS = {
    "alcohol_category": {"none": 0, "moderate": 1, "heavy": 2},
    "pa_category": {"inactive": 0, "meets": 1, "exceeds": 2},
    "education_2level": {"<=HS": 0, "college_plus": 1},
}


def load_seeds() -> dict[str, Any]:
    with (ROOT / "seeds.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def advanced_ckm_outcome(df: pd.DataFrame) -> pd.Series:
    return df["ckm_stage"].isin([3, 4]).astype(int)


def build_stratify_labels(df: pd.DataFrame, y: pd.Series) -> pd.Series:
    age_band = pd.cut(
        pd.to_numeric(df["age"], errors="coerce"),
        bins=[20, 30, 40, 50, 60, 70, 80, 200],
        right=False,
    )
    strat = (
        y.astype(str)
        + "_"
        + df["sex"].astype(str)
        + "_"
        + age_band.astype(str)
    )
    counts = strat.value_counts()
    return strat.where(strat.map(counts) >= 2, other=y.astype(str) + "_pooled")


def split_train_test(
    df: pd.DataFrame,
    y: pd.Series,
    *,
    seed: int,
    test_size: float = 1.0 / 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """67/33 stratified split by outcome class (Stage 3/4 vs 0/1/2).

    One third of each class is assigned to the test set; two thirds to training.
    Uses StratifiedShuffleSplit per professor instruction (2026-05-21).
    """
    idx = np.arange(len(df))
    y_arr = np.asarray(y)
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    train_idx, test_idx = next(splitter.split(idx, y_arr))
    train_rate = float(y_arr[train_idx].mean())
    test_rate = float(y_arr[test_idx].mean())
    if abs(train_rate - test_rate) > 0.02:
        warnings.warn(
            f"Train/test positive rates diverge more than 2 pp: "
            f"train={train_rate:.3f}, test={test_rate:.3f}. "
            "Stratification may be inadequate.",
            UserWarning,
            stacklevel=2,
        )
    return train_idx, test_idx


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, mapping in ORDINAL_MAPS.items():
        out[col] = out[col].map(mapping).astype("float64")
    return out


class MedianModeImputer:
    """Median for continuous, most-frequent for categorical columns."""

    def __init__(self, continuous: list[str], categorical: list[str]):
        self.continuous = continuous
        self.categorical = categorical
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")

    def fit(self, X: pd.DataFrame) -> MedianModeImputer:
        if self.continuous:
            self.num_imputer.fit(X[self.continuous])
        if self.categorical:
            self.cat_imputer.fit(X[self.categorical])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self.continuous:
            out[self.continuous] = self.num_imputer.transform(X[self.continuous])
        if self.categorical:
            out[self.categorical] = self.cat_imputer.transform(X[self.categorical])
        return out

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def calibration_stats(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Return (intercept, slope) from logistic calibration: logit(y) ~ a + b*logit(p)."""
    eps = 1e-6
    p = np.clip(y_prob, eps, 1 - eps)
    logit_p = np.log(p / (1 - p))
    y = y_true.astype(float)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(
        C=1e10, solver="lbfgs", max_iter=1000, tol=1e-6
    )
    lr.fit(logit_p.reshape(-1, 1), y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def point_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"y_true shape {y_true.shape} != y_prob shape {y_prob.shape}"
        )
    y_prob = np.clip(y_prob, 0.0, 1.0)
    intercept, slope = calibration_stats(y_true, y_prob)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    if n_pos == 0 or n_neg == 0:
        nan = (np.nan, np.nan, np.nan)
        return {k: nan for k in ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]}

    # Pre-draw stratified bootstrap indices once.
    boot_idx = np.empty((n_boot, n_pos + n_neg), dtype=int)
    for i in range(n_boot):
        boot_idx[i] = np.concatenate(
            [
                rng.choice(pos_idx, size=n_pos, replace=True),
                rng.choice(neg_idx, size=n_neg, replace=True),
            ]
        )

    boot_vals: dict[str, list[float]] = {
        k: [] for k in ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]
    }
    for idx in boot_idx:
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot_vals["auroc"].append(float(roc_auc_score(yt, yp)))
        boot_vals["auprc"].append(float(average_precision_score(yt, yp)))
        boot_vals["brier"].append(float(brier_score_loss(yt, yp)))
        icpt, slope = calibration_stats(yt, yp)
        boot_vals["calibration_intercept"].append(icpt)
        boot_vals["calibration_slope"].append(slope)

    out: dict[str, tuple[float, float, float]] = {}
    base = point_metrics(y_true, y_prob)
    n_valid = len(boot_vals["auroc"])
    if n_valid < n_boot * 0.5:
        warnings.warn(
            f"bootstrap_metric_cis: only {n_valid}/{n_boot} replicates had both outcome "
            "classes present. CIs are based on fewer replicates than requested.",
            UserWarning,
            stacklevel=2,
        )
    for k in boot_vals:
        arr = np.array(boot_vals[k], dtype=float)
        if arr.size == 0:
            out[k] = (base[k], np.nan, np.nan)
        else:
            out[k] = (base[k], float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    return out


def platt_fit(y_cal: np.ndarray, p_cal: np.ndarray) -> Any:
    from sklearn.linear_model import LogisticRegression

    eps = 1e-6
    p = np.clip(p_cal, eps, 1 - eps)
    logit_p = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    lr.fit(logit_p, y_cal)
    return lr


def platt_apply(platt: Any, p: np.ndarray) -> np.ndarray:
    eps = 1e-6
    p_in = np.clip(p, eps, 1 - eps)
    logit_p = np.log(p_in / (1 - p_in)).reshape(-1, 1)
    return platt.predict_proba(logit_p)[:, 1]


def rubin_pool(scalars: list[float], variances: list[float]) -> tuple[float, float]:
    """Pool m scalar estimates with within-imputation variances (Rubin 1987)."""
    m = len(scalars)
    q_bar = float(np.mean(scalars))
    u_bar = float(np.mean(variances))
    b = float(np.var(scalars, ddof=1)) if m > 1 else 0.0
    t_var = u_bar + (1 + 1 / m) * b
    return q_bar, float(np.sqrt(t_var))


def make_calibration_deciles(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_true, "p": y_prob})
    df["decile"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    out = (
        df.groupby("decile", observed=True)
        .agg(mean_pred=("p", "mean"), obs_rate=("y", "mean"), n=("y", "size"))
        .reset_index()
    )
    out["decile"] = out["decile"].astype(str)
    return out


def resolve_device(prefer: str | None = None) -> str:
    """Return 'cuda' or 'cpu' based on env PHASE4_DEVICE and hardware."""
    import os

    if prefer is None:
        prefer = os.environ.get("PHASE4_DEVICE", "auto").lower()
    if prefer == "cpu":
        return "cpu"
    if prefer in ("cuda", "auto"):
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
    return "cpu"


def booster_gpu_kwargs(model_name: str, *, use_gpu: bool) -> dict[str, Any]:
    """Extra constructor kwargs for GPU-capable boosters."""
    if not use_gpu:
        return {}
    if model_name == "xgboost":
        return {"tree_method": "hist", "device": "cuda"}
    if model_name == "lightgbm":
        return {"device": "gpu", "gpu_use_dp": False}
    if model_name == "catboost":
        return {"task_type": "GPU"}
    return {}
