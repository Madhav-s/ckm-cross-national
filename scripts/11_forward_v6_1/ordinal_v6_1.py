"""v6.1 ordinal training, tuning, ensemble, and evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))

from eval_v3 import evaluate_predictions  # noqa: E402
from metrics_v2 import binary_metrics, calibration_stats  # noqa: E402
from ordinal_decode_v3 import decode_with_thresholds, distance_weights  # noqa: E402
from ordinal_models_v3 import cumulative_ge_cum, decode_cumulative  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402

from feature_set_v6_1 import feature_set_v6_1  # noqa: E402
from paths_v6_1 import (  # noqa: E402
    KNHANES_V6_1,
    LABEL_4,
    N_BOOT,
    NHANES_V6_1,
    NUM_CLASS,
    OUT_INTERNAL,
    UACR_COL,
)
from seeds_v6_1 import load_seeds_v6_1  # noqa: E402
from tuning_v6_1 import tune_alpha_thresholds_joint  # noqa: E402

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

STAGES_4 = [0, 1, 2, 3]
CUTS = (1, 2, 3)
TUNED_CONFIG_JSON = OUT_INTERNAL / "tuned_config.json"


def feature_list() -> list[str]:
    return feature_set_v6_1()


def adults_uacr_mask(df: pd.DataFrame) -> pd.Series:
    age = pd.to_numeric(df["age"], errors="coerce")
    uacr = pd.to_numeric(df[UACR_COL], errors="coerce")
    return (age >= 20) & uacr.notna()


def load_analytic(cohort: str, *, uacr_subset: bool = False) -> pd.DataFrame:
    path = NHANES_V6_1 if cohort.upper() == "NHANES" else KNHANES_V6_1
    if not path.exists():
        raise FileNotFoundError(f"v6.1 processed missing: {path}. Run fix v6.1.1 first.")
    df = pd.read_parquet(path)
    if uacr_subset:
        df = df.loc[adults_uacr_mask(df)].reset_index(drop=True)
    return df


def cohort_indices(cohort: str, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    train_idx, test_idx = load_v2_split(cohort)
    n = len(df)
    tr = np.array([i for i in train_idx if i < n], dtype=int)
    te = np.array([i for i in test_idx if i < n], dtype=int)
    return tr, te


def build_lgb_classifier(*, num_class: int = NUM_CLASS):
    if lgb is None:
        raise ImportError("lightgbm not installed")
    seeds = load_seeds_v6_1()
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=num_class,
        boosting_type="gbdt",
        num_leaves=31,
        learning_rate=0.05,
        n_estimators=200,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seeds["ordinal_model_seed"],
        verbose=-1,
    )


def fit_tuned_xgb(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    features: list[str] | None = None,
    tune: bool = True,
    alpha: float | None = None,
    thresholds: np.ndarray | None = None,
) -> dict:
    feats = features or feature_list()
    prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
    X_tr = prep.transform(df.iloc[train_idx])
    y_tr = df.iloc[train_idx][LABEL_4].astype(int).to_numpy()

    if tune:
        tuned = tune_alpha_thresholds_joint(X_tr, y_tr)
        alpha = tuned["alpha"]
        thresholds = tuned["thresholds"]
        oof_qwk = tuned["oof_qwk"]
    else:
        seeds_cfg = load_tuned_config() if alpha is None or thresholds is None else None
        alpha = alpha if alpha is not None else seeds_cfg["alpha"]
        thresholds = (
            np.asarray(thresholds, dtype=float)
            if thresholds is not None
            else np.asarray(seeds_cfg["thresholds"], dtype=float)
        )
        oof_qwk = seeds_cfg.get("oof_qwk", np.nan) if seeds_cfg else np.nan

    sw = distance_weights(y_tr, alpha=alpha)
    model = build_xgb_classifier(num_class=NUM_CLASS)
    model.fit(X_tr, y_tr, sample_weight=sw)
    return {
        "prep": prep,
        "model": model,
        "model_kind": "xgboost_tuned",
        "thresholds": np.asarray(thresholds, dtype=float),
        "alpha": alpha,
        "features": feats,
        "oof_qwk": oof_qwk,
    }


def fit_lightgbm(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    features: list[str] | None = None,
    alpha: float | None = None,
    thresholds: np.ndarray | None = None,
) -> dict:
    cfg = load_tuned_config()
    alpha = alpha if alpha is not None else cfg["alpha"]
    thresholds = np.asarray(thresholds if thresholds is not None else cfg["thresholds"], dtype=float)
    feats = features or feature_list()
    prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
    X_tr = prep.transform(df.iloc[train_idx])
    y_tr = df.iloc[train_idx][LABEL_4].astype(int).to_numpy()
    sw = distance_weights(y_tr, alpha=alpha)
    model = build_lgb_classifier(num_class=NUM_CLASS)
    model.fit(X_tr, y_tr, sample_weight=sw)
    return {
        "prep": prep,
        "model": model,
        "model_kind": "lightgbm",
        "thresholds": thresholds,
        "alpha": alpha,
        "features": feats,
        "oof_qwk": np.nan,
    }


def predict_cumulative(artifact: dict, df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = artifact["prep"].transform(df.iloc[idx])
    proba = artifact["model"].predict_proba(X)
    pred, cum, ge = decode_cumulative(proba, thresholds=artifact["thresholds"])
    return pred, cum, proba


def ensemble_cumulative(artifacts: list[dict], df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average cumulative P(Y>=k) across models; decode with locked thresholds."""
    cum_list = []
    for art in artifacts:
        _, cum, _ = predict_cumulative(art, df, idx)
        cum_list.append(cum)
    avg_cum = np.mean(np.stack(cum_list, axis=0), axis=0)
    thr = artifacts[0]["thresholds"]
    pred = decode_with_thresholds(avg_cum, thr)
    return pred, avg_cum


def fit_ensemble(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    features: list[str] | None = None,
) -> dict:
    xgb_art = fit_tuned_xgb(df, train_idx, features=features, tune=False)
    lgb_art = fit_lightgbm(
        df,
        train_idx,
        features=features,
        alpha=xgb_art["alpha"],
        thresholds=xgb_art["thresholds"],
    )
    return {
        "artifacts": [xgb_art, lgb_art],
        "thresholds": xgb_art["thresholds"],
        "alpha": xgb_art["alpha"],
        "features": xgb_art["features"],
        "model_kind": "ensemble_xgb_lgb",
        "oof_qwk": xgb_art["oof_qwk"],
    }


def predict_ensemble(artifact: dict, df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return ensemble_cumulative(artifact["artifacts"], df, idx)


def save_tuned_config(artifact: dict, path: Path | None = None) -> Path:
    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    path = path or TUNED_CONFIG_JSON
    payload = {
        "alpha": float(artifact["alpha"]),
        "thresholds": artifact["thresholds"].tolist(),
        "oof_qwk": float(artifact["oof_qwk"]) if artifact.get("oof_qwk") is not None else None,
        "features": artifact["features"],
        "num_class": NUM_CLASS,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_tuned_config(path: Path | None = None) -> dict:
    path = path or TUNED_CONFIG_JSON
    if not path.exists():
        raise FileNotFoundError(f"Tuned config missing: {path}. Run fix v6.1.2 first.")
    return json.loads(path.read_text(encoding="utf-8"))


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
    seeds = load_seeds_v6_1()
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
    seeds = load_seeds_v6_1()
    idx = np.arange(len(y))
    cal_idx, eval_idx = train_test_split(
        idx,
        test_size=test_fraction,
        random_state=seeds["knhanes_cal_holdout_seed"],
        stratify=y,
    )
    return np.sort(cal_idx), np.sort(eval_idx)


def load_best_model_kind() -> str:
    path = OUT_INTERNAL / "best_model.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["model_kind"]
    return "xgboost_tuned"


def save_best_model(model_kind: str, qwk: float) -> Path:
    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    path = OUT_INTERNAL / "best_model.json"
    path.write_text(json.dumps({"model_kind": model_kind, "qwk": qwk}, indent=2), encoding="utf-8")
    return path
