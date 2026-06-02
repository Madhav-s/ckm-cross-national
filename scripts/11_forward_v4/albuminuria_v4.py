"""Shared albuminuria v4 helpers: labels, data load, training, metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from derived_variables import ckd_epi_2009_egfr  # noqa: E402
from metrics_v2 import binary_metrics, calibration_stats  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402

from features_v4 import load_feature_set_v4, load_set_b_v2  # noqa: E402
from paths_v4 import (  # noqa: E402
    DATA_KNHANES,
    DATA_KNHANES_CSV,
    DATA_NHANES,
    DATA_NHANES_CSV,
    EGFR_COL,
    KNHANES_V4,
    LABEL_COL,
    NHANES_V4,
    OUT_INTERNAL,
    UACR_COL,
)
from seeds_v4 import load_seeds_v4  # noqa: E402

try:
    import xgboost as xgb
except ImportError:
    xgb = None

N_BOOT = 2000
SWEEP_THRESHOLDS = [0.05, 0.10, 0.20, 0.30]


def adults_mask(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["age"], errors="coerce") >= 20


def compute_albuminuria_label(uacr: pd.Series) -> pd.Series:
    u = pd.to_numeric(uacr, errors="coerce")
    out = pd.Series(np.nan, index=u.index, dtype=float)
    out[u.notna() & (u >= 30)] = 1.0
    out[u.notna() & (u < 30)] = 0.0
    return out


def load_source_processed(cohort: str) -> pd.DataFrame:
    if cohort.upper() == "NHANES":
        pq, csv = DATA_NHANES, DATA_NHANES_CSV
    else:
        pq, csv = DATA_KNHANES, DATA_KNHANES_CSV
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"No processed data for {cohort}: {pq} or {csv}")


def load_v4_processed(cohort: str) -> pd.DataFrame:
    path = NHANES_V4 if cohort.upper() == "NHANES" else KNHANES_V4
    if not path.exists():
        raise FileNotFoundError(f"v4 processed missing: {path}. Run fix v4.1 first.")
    return pd.read_parquet(path)


def valid_albuminuria_mask(df: pd.DataFrame) -> pd.Series:
    return adults_mask(df) & df[LABEL_COL].notna()


def analytic_frame(df: pd.DataFrame, *, require_label: bool = True) -> pd.DataFrame:
    sub = df.loc[valid_albuminuria_mask(df)].copy()
    return sub.reset_index(drop=True)


def cohort_with_valid_indices(cohort: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Full v4 frame + train/test index lists restricted to valid albuminuria rows."""
    df = load_v4_processed(cohort).reset_index(drop=True)
    train_idx, test_idx = load_v2_split(cohort)
    valid = valid_albuminuria_mask(df).to_numpy()
    tr = np.array([i for i in train_idx if valid[i]], dtype=int)
    te = np.array([i for i in test_idx if valid[i]], dtype=int)
    return df, tr, te


def build_xgb_binary():
    if xgb is None:
        raise ImportError("xgboost required")
    seeds = load_seeds_v4()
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
    model_kind: str,
    n_splits: int = 5,
) -> tuple[float, np.ndarray]:
    """5-fold OOF on train; return locked F1-optimal threshold and OOF probs."""
    seeds = load_seeds_v4()
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seeds["ordinal_model_seed"],
    )
    oof = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        if model_kind == "logistic_regression":
            m = LogisticRegression(max_iter=3000, C=1.0)
        else:
            m = build_xgb_binary()
        m.fit(X[tr], y[tr])
        if hasattr(m, "predict_proba"):
            oof[va] = m.predict_proba(X[va])[:, 1]
        else:
            oof[va] = m.decision_function(X[va])
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.unique(np.round(oof, 6)):
        met = binary_metrics(y, oof, threshold=float(thr))
        if met["f1"] > best_f1:
            best_f1 = met["f1"]
            best_thr = float(thr)
    return best_thr, oof


def fit_model(X_train: np.ndarray, y_train: np.ndarray, model_kind: str):
    if model_kind == "logistic_regression":
        m = LogisticRegression(max_iter=3000, C=1.0)
    else:
        m = build_xgb_binary()
    m.fit(X_train, y_train)
    return m


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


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


def isotonic_fit(y: np.ndarray, p: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p, y)
    return iso


def isotonic_apply(iso, p: np.ndarray) -> np.ndarray:
    return iso.predict(p)


def bootstrap_binary_cis(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    *,
    n_boot: int = N_BOOT,
) -> dict[str, tuple[float, float, float]]:
    seeds = load_seeds_v4()
    rng = np.random.default_rng(seeds["bootstrap_seed"])
    n = len(y)
    metrics_list: dict[str, list[float]] = {
        "auroc": [],
        "auprc": [],
        "f1": [],
        "brier": [],
        "sensitivity": [],
        "specificity": [],
    }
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
    model: str,
    recalibration: str = "none",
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
        "ppv": met["ppv"],
    }
    boot = bootstrap_binary_cis(y, p, threshold)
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
    model: str,
) -> list[dict]:
    rows = []
    for thr in SWEEP_THRESHOLDS:
        met = binary_metrics(y, p, threshold=thr)
        rows.append(
            {
                "cohort": cohort,
                "evaluation": evaluation,
                "model": model,
                "sweep_threshold": thr,
                "f1": met["f1"],
                "sensitivity": met["sensitivity"],
                "specificity": met["specificity"],
                "ppv": met["ppv"],
            }
        )
    return rows


def train_eval_nhanes_internal(
    df: pd.DataFrame,
    features: list[str],
    *,
    model_kind: str,
) -> tuple[dict, object, FeaturePreparer, float, pd.DataFrame, pd.DataFrame]:
    full, train_idx, test_idx = cohort_with_valid_indices("NHANES")
    y_tr = full.iloc[train_idx][LABEL_COL].astype(int).to_numpy()
    y_te = full.iloc[test_idx][LABEL_COL].astype(int).to_numpy()
    prep = FeaturePreparer(features).fit(full.iloc[train_idx])
    X_tr = prep.transform(full.iloc[train_idx])
    X_te = prep.transform(full.iloc[test_idx])

    thr, _ = oof_f1_threshold(X_tr, y_tr, model_kind=model_kind)
    model = fit_model(X_tr, y_tr, model_kind)
    prob_te = predict_proba(model, X_te)

    row = eval_row(
        y_te,
        prob_te,
        thr,
        cohort="NHANES",
        evaluation="internal",
        model=model_kind,
    )
    sweep = pd.DataFrame(
        threshold_sweep_rows(y_te, prob_te, cohort="NHANES", evaluation="internal", model=model_kind)
    )
    return row, model, prep, thr, sweep, full


def save_thresholds(thresholds: dict) -> Path:
    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    path = OUT_INTERNAL / "threshold.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(thresholds, fh, indent=2)
    return path


def load_thresholds() -> dict:
    path = OUT_INTERNAL / "threshold.json"
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def add_race_based_egfr(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    black = False
    if "ridreth3" in out.columns:
        black = pd.to_numeric(out["ridreth3"], errors="coerce") == 4.0
    scr = pd.to_numeric(out["serum_creatinine"], errors="coerce")
    age = pd.to_numeric(out["age"], errors="coerce")
    sex = pd.to_numeric(out["sex"], errors="coerce")
    egfr_2009 = []
    for s, a, sx, b in zip(scr, age, sex, black):
        egfr_2009.append(ckd_epi_2009_egfr(s, a, sx, black=bool(b) if pd.notna(b) else False))
    out["egfr_ckd_epi_2009"] = egfr_2009
    return out


def knhanes_cal_eval_split(
    y: np.ndarray,
    *,
    test_fraction: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 80/20 split on KNHANES for recalibration (v4-only seed)."""
    from sklearn.model_selection import train_test_split

    seeds = load_seeds_v4()
    idx = np.arange(len(y))
    cal_idx, eval_idx = train_test_split(
        idx,
        test_size=test_fraction,
        random_state=seeds["knhanes_cal_holdout_seed"],
        stratify=y,
    )
    return np.sort(cal_idx), np.sort(eval_idx)
