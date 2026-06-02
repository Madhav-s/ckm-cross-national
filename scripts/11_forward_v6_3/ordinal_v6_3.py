"""v6.3 ordinal training, tuning, ensemble, and evaluation (ECG-augmented label)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))

from eval_v3 import evaluate_predictions  # noqa: E402
from metrics_v2 import binary_metrics, calibration_stats  # noqa: E402
from ordinal_decode_v3 import decode_with_thresholds, distance_weights  # noqa: E402
from ordinal_models_v3 import decode_cumulative  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402

from feature_set_v6_3 import feature_set_v6_3  # noqa: E402
from paths_v6_3 import (  # noqa: E402
    KNHANES_V6_3,
    LABEL_4,
    LABEL_4_ECG,
    N_BOOT,
    NHANES_V6_3,
    NUM_CLASS,
    OUT_INTERNAL,
    UACR_COL,
)
from seeds_v6_3 import load_seeds_v6_3  # noqa: E402
from tuning_v6_3 import best_thresholds_for_cum, threshold_grid, tune_alpha_thresholds_joint  # noqa: E402

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

STAGES_4 = [0, 1, 2, 3]
CUTS = (1, 2, 3)
TUNED_CONFIG_JSON = OUT_INTERNAL / "tuned_config.json"
PRIMARY_LABEL = LABEL_4_ECG


def feature_list() -> list[str]:
    return feature_set_v6_3()


def adults_uacr_mask(df: pd.DataFrame) -> pd.Series:
    age = pd.to_numeric(df["age"], errors="coerce")
    uacr = pd.to_numeric(df[UACR_COL], errors="coerce")
    return (age >= 20) & uacr.notna()


def load_analytic(cohort: str, *, uacr_subset: bool = False) -> pd.DataFrame:
    path = NHANES_V6_3 if cohort.upper() == "NHANES" else KNHANES_V6_3
    if not path.exists():
        raise FileNotFoundError(f"v6.3 processed missing: {path}. Run fix v6.3.1 first.")
    return pd.read_parquet(path)


def cohort_indices(
    cohort: str,
    df: pd.DataFrame,
    *,
    uacr_subset: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    train_idx, test_idx = load_v2_split(cohort)
    if uacr_subset:
        valid = adults_uacr_mask(df).to_numpy()
        tr = np.array([i for i in train_idx if valid[i]], dtype=int)
        te = np.array([i for i in test_idx if valid[i]], dtype=int)
    else:
        tr = np.array(train_idx, dtype=int)
        te = np.array(test_idx, dtype=int)
    return tr, te


def build_lgb_classifier(*, num_class: int = NUM_CLASS):
    if lgb is None:
        raise ImportError("lightgbm not installed")
    seeds = load_seeds_v6_3()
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
    label_col: str = PRIMARY_LABEL,
) -> dict:
    feats = features or feature_list()
    prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
    X_tr = prep.transform(df.iloc[train_idx])
    y_tr = df.iloc[train_idx][label_col].astype(int).to_numpy()

    if tune:
        tuned = tune_alpha_thresholds_joint(X_tr, y_tr)
        alpha = tuned["alpha"]
        thresholds = tuned["thresholds"]
        oof_qwk = tuned["oof_qwk"]
    else:
        cfg = load_tuned_config() if alpha is None or thresholds is None else None
        alpha = alpha if alpha is not None else cfg["alpha"]
        thresholds = (
            np.asarray(thresholds, dtype=float)
            if thresholds is not None
            else np.asarray(cfg["thresholds"], dtype=float)
        )
        oof_qwk = cfg.get("oof_qwk", np.nan) if cfg else np.nan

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
        "label_col": label_col,
    }


def fit_lightgbm(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    features: list[str] | None = None,
    alpha: float | None = None,
    thresholds: np.ndarray | None = None,
    label_col: str = PRIMARY_LABEL,
) -> dict:
    cfg = load_tuned_config() if alpha is None or thresholds is None else None
    alpha = alpha if alpha is not None else cfg["alpha"]
    thresholds = np.asarray(thresholds if thresholds is not None else cfg["thresholds"], dtype=float)
    feats = features or feature_list()
    prep = FeaturePreparer(feats).fit(df.iloc[train_idx])
    X_tr = prep.transform(df.iloc[train_idx])
    y_tr = df.iloc[train_idx][label_col].astype(int).to_numpy()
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
        "label_col": label_col,
    }


def predict_cumulative(artifact: dict, df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = artifact["prep"].transform(df.iloc[idx])
    proba = artifact["model"].predict_proba(X)
    pred, cum, ge = decode_cumulative(proba, thresholds=artifact["thresholds"])
    return pred, cum, proba


def ensemble_cumulative(artifacts: list[dict], df: pd.DataFrame, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    tune: bool = False,
    alpha: float | None = None,
    thresholds: np.ndarray | None = None,
    label_col: str = PRIMARY_LABEL,
) -> dict:
    xgb_art = fit_tuned_xgb(
        df, train_idx, features=features, tune=tune, alpha=alpha, thresholds=thresholds, label_col=label_col
    )
    lgb_art = fit_lightgbm(
        df,
        train_idx,
        features=features,
        alpha=xgb_art["alpha"],
        thresholds=xgb_art["thresholds"],
        label_col=label_col,
    )
    return {
        "artifacts": [xgb_art, lgb_art],
        "thresholds": xgb_art["thresholds"],
        "alpha": xgb_art["alpha"],
        "features": xgb_art["features"],
        "model_kind": "ensemble_xgb_lgb",
        "oof_qwk": xgb_art["oof_qwk"],
        "label_col": label_col,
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
        "label_col": artifact.get("label_col", PRIMARY_LABEL),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_tuned_config(path: Path | None = None) -> dict:
    path = path or TUNED_CONFIG_JSON
    if not path.exists():
        raise FileNotFoundError(f"Tuned config missing: {path}. Run fix v6.3.2 first.")
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap_qwk_ci(y_true: np.ndarray, y_pred: np.ndarray, *, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    seeds = load_seeds_v6_3()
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
    row["model"] = model_kind
    row["recalibration"] = recalibration
    row["evaluation"] = evaluation
    _, qwk_lo, qwk_hi = bootstrap_qwk_ci(y_true, y_pred)
    row["qwk_ci_lower"] = qwk_lo
    row["qwk_ci_upper"] = qwk_hi
    return row


def eval_binary_cuts(
    y_true: np.ndarray,
    cum: np.ndarray,
    *,
    cohort: str,
    evaluation: str,
    model_kind: str,
) -> list[dict]:
    rows = []
    yt = np.asarray(y_true).astype(int)
    for cut in CUTS:
        j = cut - 1
        y_bin = (yt >= cut).astype(int)
        p = cum[:, j]
        bm = binary_metrics(y_bin, p, threshold=0.5)
        intercept, slope = calibration_stats(y_bin, p)
        rows.append(
            {
                "cohort": cohort,
                "evaluation": evaluation,
                "model": model_kind,
                "binary_cut": f"stage_ge{cut}",
                "auroc": bm["auroc"],
                "auprc": bm["auprc"],
                "brier": bm["brier"],
                "calibration_intercept": intercept,
                "calibration_slope": slope,
                "prevalence": bm["prevalence"],
                "n_test": len(yt),
            }
        )
    return rows


def knhanes_cal_eval_split(y: np.ndarray, *, test_fraction: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    seeds = load_seeds_v6_3()
    idx = np.arange(len(y))
    cal_idx, eval_idx = train_test_split(
        idx,
        test_size=test_fraction,
        random_state=seeds["knhanes_cal_holdout_seed"],
        stratify=y,
    )
    return np.sort(cal_idx), np.sort(eval_idx)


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


def enforce_monotonic_cum(cum: np.ndarray) -> np.ndarray:
    out = cum.copy()
    for i in range(out.shape[0]):
        for j in range(1, out.shape[1]):
            out[i, j] = min(out[i, j], out[i, j - 1])
    return out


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
    cal_cum = enforce_monotonic_cum(cal_cum)
    pred = decode_with_thresholds(cal_cum, thresholds)
    return pred, cal_cum


def apply_temperature_cum(cum: np.ndarray, temperature: float) -> np.ndarray:
    """Single temperature on cumulative-margin logits."""
    p = np.clip(cum, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    scaled = 1.0 / (1.0 + np.exp(-logit / max(temperature, 1e-3)))
    return enforce_monotonic_cum(scaled)


def platt_calibrate_cumulative(y_cal: np.ndarray, cum_cal: np.ndarray, cum_target: np.ndarray) -> np.ndarray:
    out = cum_target.copy()
    for j in range(cum_cal.shape[1]):
        y_bin = (y_cal >= j + 1).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        platt = platt_fit(y_bin, cum_cal[:, j])
        out[:, j] = platt_apply(platt, cum_target[:, j])
    return enforce_monotonic_cum(out)


def recalibrate_platt_rethreshold(
    y_cal: np.ndarray,
    cum_cal_raw: np.ndarray,
    cum_eval_raw: np.ndarray,
    source_thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Platt on cal holdout, retune cumulative thresholds on cal (M22 transport fix)."""
    cum_cal = platt_calibrate_cumulative(y_cal, cum_cal_raw, cum_cal_raw)
    cum_eval = platt_calibrate_cumulative(y_cal, cum_cal_raw, cum_eval_raw)
    grids = threshold_grid(locked=source_thresholds.tolist())
    thr, _ = best_thresholds_for_cum(y_cal, cum_cal, grids)
    pred_eval = decode_with_thresholds(cum_eval, thr)
    return pred_eval, cum_eval, thr, np.nan


def recalibrate_with_temperature_fallback(
    y_cal: np.ndarray,
    cum_cal_raw: np.ndarray,
    cum_eval_raw: np.ndarray,
    source_thresholds: np.ndarray,
    *,
    temperatures: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
    force_temperature: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, str]:
    """Platt + cal-holdout threshold retune; optional temperature search on cal."""
    pred, cum_eval, thr, _ = recalibrate_platt_rethreshold(
        y_cal, cum_cal_raw, cum_eval_raw, source_thresholds
    )

    def _cal_recall3(thresholds: np.ndarray, cum_cal_adj: np.ndarray) -> float:
        y_pred_cal = decode_with_thresholds(cum_cal_adj, thresholds)
        met = evaluate_predictions(y_cal, y_pred_cal, cohort="KNHANES", stages=STAGES_4)
        return float(met.get("recall_stage3", 0) or 0)

    cum_cal_base = platt_calibrate_cumulative(y_cal, cum_cal_raw, cum_cal_raw)
    if not force_temperature and _cal_recall3(thr, cum_cal_base) >= 0.15:
        return pred, cum_eval, thr, np.nan, "platt_rethreshold"

    best = {
        "pred": pred,
        "cum_eval": cum_eval,
        "thr": thr,
        "temp": np.nan,
        "method": "platt_rethreshold",
        "recall3": _cal_recall3(thr, cum_cal_base),
        "qwk": float(
            evaluate_predictions(
                y_cal, decode_with_thresholds(cum_cal_base, thr), cohort="KNHANES", stages=STAGES_4
            )["qwk"]
        ),
    }
    grids = threshold_grid(locked=source_thresholds.tolist())
    cum_eval_platt = platt_calibrate_cumulative(y_cal, cum_cal_raw, cum_eval_raw)
    for temp in temperatures:
        cum_cal_t = apply_temperature_cum(cum_cal_base, temp)
        cum_eval_t = apply_temperature_cum(cum_eval_platt, temp)
        thr_t, _ = best_thresholds_for_cum(y_cal, cum_cal_t, grids)
        y_pred_cal_t = decode_with_thresholds(cum_cal_t, thr_t)
        met_t = evaluate_predictions(y_cal, y_pred_cal_t, cohort="KNHANES", stages=STAGES_4)
        r3 = float(met_t.get("recall_stage3", 0) or 0)
        qwk = float(met_t["qwk"])
        score = (r3 >= 0.15, r3, qwk)
        best_score = (best["recall3"] >= 0.15, best["recall3"], best["qwk"])
        if score > best_score:
            best = {
                "pred": decode_with_thresholds(cum_eval_t, thr_t),
                "cum_eval": cum_eval_t,
                "thr": thr_t,
                "temp": temp,
                "method": "platt_temperature_rethreshold",
                "recall3": r3,
                "qwk": qwk,
            }
    return best["pred"], best["cum_eval"], best["thr"], best["temp"], best["method"]
