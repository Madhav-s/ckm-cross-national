"""v3.4-compatible 4-class ordinal training and evaluation for forward_v6."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))

from eval_v3 import evaluate_predictions  # noqa: E402
from labels_v3 import load_feature_sets_v3_2  # noqa: E402
from metrics_v2 import binary_metrics, calibration_stats  # noqa: E402
from ordinal_decode_v3 import decode_with_thresholds, distance_weights, tune_thresholds_oof  # noqa: E402
from ordinal_models_v3 import cumulative_ge_cum, decode_cumulative  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402

from labels_v6 import build_v6_frame  # noqa: E402
from paths_v6 import (  # noqa: E402
    LABEL_4,
    N_BOOT,
    NUM_CLASS,
    OUT_INTERNAL,
    UACR_COL,
    V34_ALPHA,
)
from seeds_v6 import load_seeds_v6  # noqa: E402

STAGES_4 = [0, 1, 2, 3]
CUTS = (1, 2, 3)


def feature_list() -> list[str]:
    return load_feature_sets_v3_2()["harmonized_26_with_prevent"]


def adults_uacr_mask(df: pd.DataFrame) -> pd.Series:
    age = pd.to_numeric(df["age"], errors="coerce")
    uacr = pd.to_numeric(df[UACR_COL], errors="coerce")
    return (age >= 20) & uacr.notna()


def load_analytic(cohort: str, *, uacr_subset: bool = False) -> pd.DataFrame:
    df = build_v6_frame(cohort)
    if uacr_subset:
        df = df.loc[adults_uacr_mask(df)].reset_index(drop=True)
    return df


def cohort_indices(cohort: str, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    train_idx, test_idx = load_v2_split(cohort)
    n = len(df)
    tr = np.array([i for i in train_idx if i < n], dtype=int)
    te = np.array([i for i in test_idx if i < n], dtype=int)
    return tr, te


def fit_baseline_xgb(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    features: list[str] | None = None,
    tune_thr: bool = True,
    thresholds: np.ndarray | None = None,
) -> dict:
    feats = features or feature_list()
    prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
    X_tr = prep.transform(df.iloc[train_idx])
    y_tr = df.iloc[train_idx][LABEL_4].astype(int).to_numpy()
    sw = distance_weights(y_tr, alpha=V34_ALPHA)
    model = build_xgb_classifier(num_class=NUM_CLASS)
    model.fit(X_tr, y_tr, sample_weight=sw)
    if thresholds is not None:
        thr = np.asarray(thresholds, dtype=float)
    elif tune_thr:
        thr, oof_qwk = tune_thresholds_oof(
            X_tr, y_tr, sample_weight=sw, num_class=NUM_CLASS
        )
    else:
        thr = np.full(NUM_CLASS - 1, 0.5)
        oof_qwk = np.nan
    return {
        "prep": prep,
        "model": model,
        "thresholds": thr,
        "features": feats,
        "alpha": V34_ALPHA,
        "model_kind": "xgboost_baseline",
        "oof_qwk": oof_qwk if tune_thr else np.nan,
    }


def predict_from_artifact(artifact: dict, df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = artifact["prep"].transform(df.iloc[idx])
    proba = artifact["model"].predict_proba(X)
    pred, cum, ge = decode_cumulative(proba, thresholds=artifact["thresholds"])
    return pred, cum, proba


def cut_metrics(y_true: np.ndarray, cum: np.ndarray) -> dict:
    yt = np.asarray(y_true).astype(int)
    out = {}
    for k in CUTS:
        j = k - 1
        if j >= cum.shape[1]:
            continue
        p = cum[:, j]
        binary = (yt >= k).astype(int)
        if len(np.unique(binary)) < 2:
            out[f"auroc_ge{k}"] = np.nan
            out[f"auprc_ge{k}"] = np.nan
            out[f"brier_ge{k}"] = np.nan
            out[f"cal_intercept_ge{k}"] = np.nan
            out[f"cal_slope_ge{k}"] = np.nan
            continue
        out[f"auroc_ge{k}"] = float(roc_auc_score(binary, p))
        met = binary_metrics(binary, p, threshold=0.5)
        out[f"auprc_ge{k}"] = met["auprc"]
        out[f"brier_ge{k}"] = met["brier"]
        ic, sl = calibration_stats(binary, p)
        out[f"cal_intercept_ge{k}"] = ic
        out[f"cal_slope_ge{k}"] = sl
    return out


def bootstrap_qwk_ci(y_true: np.ndarray, y_pred: np.ndarray, *, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    seeds = load_seeds_v6()
    rng = np.random.default_rng(seeds["bootstrap_seed"])
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    n = len(yt)
    qwks = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = yt[idx], yp[idx]
        if len(np.unique(yb)) < 2:
            continue
        qwks.append(cohen_kappa_score(yb, pb, weights="quadratic"))
    if not qwks:
        return np.nan, np.nan, np.nan
    arr = np.array(qwks)
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def eval_ordinal_row(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cum: np.ndarray,
    *,
    cohort: str,
    evaluation: str,
    model_kind: str,
    recalibration: str = "none",
) -> dict:
    met = evaluate_predictions(y_true, y_pred, cohort=cohort, label=evaluation, stages=STAGES_4)
    row = {k: v for k, v in met.items() if not k.startswith("_")}
    row.update(cut_metrics(y_true, cum))
    row["model"] = model_kind
    row["recalibration"] = recalibration
    row["evaluation"] = evaluation
    qwk_pt, qwk_lo, qwk_hi = bootstrap_qwk_ci(y_true, y_pred)
    row["qwk_ci_lower"] = qwk_lo
    row["qwk_ci_upper"] = qwk_hi
    return row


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


def recalibrate_cumulative_platt(
    y_cal: np.ndarray,
    cum_cal: np.ndarray,
    cum_eval: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Platt per margin P(Y>=k); enforce non-increasing cumulative probs."""
    cal_cum = cum_eval.copy()
    n_m = cum_cal.shape[1]
    for j in range(n_m):
        y_bin = (y_cal >= j + 1).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        platt = platt_fit(y_bin, cum_cal[:, j])
        cal_cum[:, j] = platt_apply(platt, cum_eval[:, j])
    for i in range(cal_cum.shape[0]):
        for j in range(1, n_m):
            cal_cum[i, j] = min(cal_cum[i, j], cal_cum[i, j - 1])
    pred = decode_with_thresholds(cal_cum, thresholds)
    return pred, cal_cum


def knhanes_cal_eval_split(y: np.ndarray, *, test_fraction: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    seeds = load_seeds_v6()
    idx = np.arange(len(y))
    cal_idx, eval_idx = train_test_split(
        idx,
        test_size=test_fraction,
        random_state=seeds["knhanes_cal_holdout_seed"],
        stratify=y,
    )
    return np.sort(cal_idx), np.sort(eval_idx)


def save_thresholds(thresholds: np.ndarray, oof_qwk: float, path: Path | None = None) -> Path:
    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    path = path or OUT_INTERNAL / "thresholds.json"
    payload = {
        "thresholds": thresholds.tolist(),
        "oof_qwk_nhanes": oof_qwk,
        "alpha": V34_ALPHA,
        "num_class": NUM_CLASS,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_thresholds(path: Path | None = None) -> np.ndarray:
    path = path or OUT_INTERNAL / "thresholds.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(data["thresholds"], dtype=float)


def load_baseline_qwk() -> float:
    path = OUT_INTERNAL / "baseline_metrics.csv"
    df = pd.read_csv(path)
    row = df[(df["cohort"] == "NHANES") & (df["evaluation"] == "internal")].iloc[0]
    return float(row["qwk"])


# ---------------------------------------------------------------------------
# CORN-style fallback: K-1 binary XGBoost classifiers for Y >= k
# ---------------------------------------------------------------------------
def _build_xgb_binary():
    seeds = load_seeds_v6()
    import xgboost as xgb

    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=200,
        learning_rate=0.05,
        random_state=seeds["ordinal_model_seed"],
        eval_metric="logloss",
    )


def fit_corn_fallback(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    features: list[str] | None = None,
    tune_thr: bool = True,
) -> dict:
    feats = features or feature_list()
    prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
    X_tr = prep.transform(df.iloc[train_idx])
    y_tr = df.iloc[train_idx][LABEL_4].astype(int).to_numpy()
    sw = distance_weights(y_tr, alpha=V34_ALPHA)

    # Train multi-class baseline for OOF threshold tuning reference
    base = fit_baseline_xgb(df, train_idx, features=feats, tune_thr=tune_thr)
    models = []
    for k in CUTS:
        y_bin = (y_tr >= k).astype(int)
        m = _build_xgb_binary()
        m.fit(X_tr, y_bin, sample_weight=sw)
        models.append(m)

    return {
        "prep": prep,
        "models": models,
        "thresholds": base["thresholds"],
        "features": feats,
        "alpha": V34_ALPHA,
        "model_kind": "corn_xgb_fallback",
        "oof_qwk": base.get("oof_qwk", np.nan),
    }


def predict_corn_fallback(artifact: dict, df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = artifact["prep"].transform(df.iloc[idx])
    n = X.shape[0]
    n_thresh = len(CUTS)
    cum = np.zeros((n, n_thresh))
    for j, m in enumerate(artifact["models"]):
        cum[:, j] = m.predict_proba(X)[:, 1]
    for i in range(n):
        for j in range(1, n_thresh):
            cum[i, j] = min(cum[i, j], cum[i, j - 1])
    pred = decode_with_thresholds(cum, artifact["thresholds"])
    violations = int(np.sum(np.diff(cum, axis=1) > 1e-9))
    return pred, cum


def corn_available() -> bool:
    try:
        import coral_pytorch  # noqa: F401

        return True
    except ImportError:
        return False
