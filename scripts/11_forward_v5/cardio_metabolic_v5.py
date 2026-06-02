"""Shared cardio-metabolic v5 helpers: labels, data load, training, metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from metrics_v2 import binary_metrics, calibration_stats  # noqa: E402
from outcome_definitions import construct_outcomes  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402

from features_v5 import load_feature_set_v5  # noqa: E402
from paths_v5 import (  # noqa: E402
    CVD_COL,
    DM_COL,
    EGFR_COL,
    KNHANES_V4,
    KNHANES_V5,
    LABEL_COL,
    NHANES_V4,
    NHANES_V5,
    OUT_INTERNAL,
    RAW_KNHANES,
    RAW_NHANES,
    UACR_COL,
)
from seeds_v5 import load_seeds_v5  # noqa: E402

try:
    import xgboost as xgb
except ImportError:
    xgb = None

N_BOOT = 2000
SWEEP_THRESHOLDS = [0.3, 0.4, 0.5]

NHANES_DIQ_PATH = RAW_NHANES / "P_DIQ.XPT"
KNHANES_SAV_PATHS = [
    RAW_KNHANES / "HN19_all.sav",
    RAW_KNHANES / "HN20_all.sav",
    RAW_KNHANES / "HN21_all.sav",
]


def adults_mask(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["age"], errors="coerce") >= 20


def _yes_no_10(series: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[series == 1] = 1.0
    out[series == 0] = 0.0
    return out


def _nhanes_self_report_diabetes() -> pd.DataFrame:
    if not NHANES_DIQ_PATH.exists():
        raise FileNotFoundError(
            f"NHANES raw DIQ file missing: {NHANES_DIQ_PATH}. "
            "Run scripts/01_nhanes_acquisition/download_nhanes.py"
        )
    df, _ = pyreadstat.read_xport(str(NHANES_DIQ_PATH), usecols=["SEQN", "DIQ010"])
    dm = pd.Series(np.nan, index=df.index, dtype="float64")
    dm[df["DIQ010"] == 1] = 1.0
    dm[df["DIQ010"] == 2] = 0.0
    return pd.DataFrame({"SEQN": df["SEQN"], DM_COL: dm})


def _knhanes_self_report_diabetes() -> pd.DataFrame:
    frames = []
    for path in KNHANES_SAV_PATHS:
        if not path.exists():
            raise FileNotFoundError(
                f"KNHANES raw file missing: {path}. Place HN19/20/21_all.sav under data/raw/knhanes/"
            )
        df, _ = pyreadstat.read_sav(str(path), usecols=["ID", "DE1_dg"])
        df["ID"] = df["ID"].astype("string")
        df[DM_COL] = _yes_no_10(pd.to_numeric(df["DE1_dg"], errors="coerce"))
        frames.append(df[["ID", DM_COL]])
    return pd.concat(frames, ignore_index=True)


def merge_self_report_diabetes(df: pd.DataFrame, cohort: str) -> pd.Series:
    if cohort.upper() == "NHANES":
        raw = _nhanes_self_report_diabetes()
        merged = df[["SEQN"]].merge(raw, on="SEQN", how="left")
        return merged[DM_COL]
    raw = _knhanes_self_report_diabetes()
    ids = df["ID"].astype("string")
    merged = pd.DataFrame({"ID": ids}).merge(raw, on="ID", how="left")
    return merged[DM_COL]


def compute_cvd_harmonized(df: pd.DataFrame, cohort: str) -> pd.Series:
    oc = construct_outcomes(df, cohort=cohort)
    return oc[CVD_COL]


def compute_cmd_label(cvd: pd.Series, dm: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=cvd.index, dtype="float64")
    both_nan = cvd.isna() & dm.isna()
    known = ~both_nan
    pos = (cvd == 1) | (dm == 1)
    out[known & pos] = 1.0
    out[known & ~pos] = 0.0
    return out


def add_cmd_columns(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    out = df.copy()
    out[DM_COL] = merge_self_report_diabetes(out, cohort)
    out[CVD_COL] = compute_cvd_harmonized(out, cohort)
    out[LABEL_COL] = compute_cmd_label(out[CVD_COL], out[DM_COL])
    return out


def load_v4_processed(cohort: str) -> pd.DataFrame:
    path = NHANES_V4 if cohort.upper() == "NHANES" else KNHANES_V4
    if not path.exists():
        raise FileNotFoundError(f"v4 processed missing: {path}")
    return pd.read_parquet(path)


def load_v5_processed(cohort: str) -> pd.DataFrame:
    path = NHANES_V5 if cohort.upper() == "NHANES" else KNHANES_V5
    if not path.exists():
        raise FileNotFoundError(f"v5 processed missing: {path}. Run fix v5.0 first.")
    return pd.read_parquet(path)


def valid_cmd_mask(df: pd.DataFrame) -> pd.Series:
    return adults_mask(df) & df[LABEL_COL].notna()


def valid_uacr_mask(df: pd.DataFrame) -> pd.Series:
    return adults_mask(df) & df[UACR_COL].notna()


def cohort_with_valid_indices(
    cohort: str,
    *,
    uacr_subset: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Full v5 frame + train/test indices restricted to valid rows."""
    df = load_v5_processed(cohort).reset_index(drop=True)
    train_idx, test_idx = load_v2_split(cohort)
    valid_fn = valid_uacr_mask if uacr_subset else valid_cmd_mask
    valid = valid_fn(df).to_numpy()
    tr = np.array([i for i in train_idx if valid[i]], dtype=int)
    te = np.array([i for i in test_idx if valid[i]], dtype=int)
    return df, tr, te


def build_xgb_binary():
    if xgb is None:
        raise ImportError("xgboost required")
    seeds = load_seeds_v5()
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=200,
        learning_rate=0.05,
        random_state=seeds["ordinal_model_seed"],
        eval_metric="logloss",
    )


def oof_f1_threshold(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = 5,
) -> tuple[float, np.ndarray]:
    seeds = load_seeds_v5()
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seeds["ordinal_model_seed"],
    )
    oof = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        m = build_xgb_binary()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.unique(np.round(oof, 6)):
        met = binary_metrics(y, oof, threshold=float(thr))
        if met["f1"] > best_f1:
            best_f1 = met["f1"]
            best_thr = float(thr)
    return best_thr, oof


def fit_xgb(X_train: np.ndarray, y_train: np.ndarray):
    m = build_xgb_binary()
    m.fit(X_train, y_train)
    return m


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def boosting_rounds(model) -> int:
    if hasattr(model, "best_iteration") and model.best_iteration is not None:
        return int(model.best_iteration) + 1
    if hasattr(model, "n_estimators"):
        return int(model.n_estimators)
    return 200


def platt_fit(y: np.ndarray, p: np.ndarray) -> LogisticRegression:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=500)
    lr.fit(logit, y)
    return lr


def platt_apply(cal: LogisticRegression, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return cal.predict_proba(logit)[:, 1]


def bootstrap_binary_cis(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    *,
    n_boot: int = N_BOOT,
    metrics: tuple[str, ...] = ("auroc", "f1"),
) -> dict[str, tuple[float, float, float]]:
    seeds = load_seeds_v5()
    rng = np.random.default_rng(seeds["bootstrap_seed"])
    n = len(y)
    metrics_list: dict[str, list[float]] = {k: [] for k in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue
        met = binary_metrics(yb, pb, threshold=threshold)
        for k in metrics_list:
            if k in met and np.isfinite(met[k]):
                metrics_list[k].append(met[k])
    out = {}
    for k, vals in metrics_list.items():
        if not vals:
            out[k] = (np.nan, np.nan, np.nan)
        else:
            arr = np.array(vals)
            out[k] = (float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    return out


def eval_row(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    *,
    cohort: str,
    evaluation: str,
    model: str = "xgboost",
    recalibration: str = "none",
    bootstrap_metrics: tuple[str, ...] = ("auroc", "f1"),
) -> dict:
    met = binary_metrics(y, p, threshold=threshold)
    ic, sl = calibration_stats(y, p)
    row = {
        "cohort": cohort,
        "evaluation": evaluation,
        "model": model,
        "recalibration": recalibration,
        "threshold": threshold,
        "n": len(y),
        "prevalence": met["prevalence"],
        "auroc": met["auroc"],
        "auprc": met["auprc"],
        "auprc_baseline": met["prevalence"],
        "brier": met["brier"],
        "calibration_intercept": ic,
        "calibration_slope": sl,
        "f1": met["f1"],
        "sensitivity": met["sensitivity"],
        "specificity": met["specificity"],
        "precision": met["ppv"],
        "ppv": met["ppv"],
    }
    boot = bootstrap_binary_cis(y, p, threshold, metrics=bootstrap_metrics)
    for k, (pt, lo, hi) in boot.items():
        row[f"{k}_ci_lower"] = lo
        row[f"{k}_ci_upper"] = hi
    return row


def threshold_sweep_rows(
    y: np.ndarray,
    p: np.ndarray,
    *,
    cohort: str,
    evaluation: str,
    locked_threshold: float,
) -> list[dict]:
    rows = []
    for thr in SWEEP_THRESHOLDS + [locked_threshold]:
        met = binary_metrics(y, p, threshold=thr)
        rows.append(
            {
                "cohort": cohort,
                "evaluation": evaluation,
                "model": "xgboost",
                "sweep_threshold": thr,
                "is_locked_oof": thr == locked_threshold,
                "f1": met["f1"],
                "sensitivity": met["sensitivity"],
                "specificity": met["specificity"],
                "precision": met["ppv"],
                "ppv": met["ppv"],
            }
        )
    return rows


def knhanes_cal_eval_split(
    y: np.ndarray,
    *,
    test_fraction: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    seeds = load_seeds_v5()
    idx = np.arange(len(y))
    cal_idx, eval_idx = train_test_split(
        idx,
        test_size=test_fraction,
        random_state=seeds["knhanes_cal_holdout_seed"],
        stratify=y,
    )
    return np.sort(cal_idx), np.sort(eval_idx)


def save_threshold(threshold: float) -> Path:
    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    path = OUT_INTERNAL / "threshold.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump({"xgboost": threshold, "locked_oof_f1_threshold": threshold}, fh, indent=2)
    return path


def load_threshold() -> float:
    path = OUT_INTERNAL / "threshold.json"
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    return float(data.get("locked_oof_f1_threshold", data.get("xgboost")))


def label_leakage_assertion() -> bool:
    label_cols = {LABEL_COL, DM_COL, CVD_COL}
    feature_cols = set(load_feature_set_v5())
    overlap = label_cols & feature_cols
    overlap |= {EGFR_COL, UACR_COL} & label_cols
    return len(overlap) == 0 and EGFR_COL not in label_cols and UACR_COL not in label_cols
