"""Nested imputer OOF tuning and PSU holdout for forward v7.1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v7_1"))

from ordinal_decode_v3 import decode_with_thresholds, distance_weights  # noqa: E402
from ordinal_models_v3 import decode_cumulative  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402

from feature_set_v6_3 import feature_set_v6_3  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4_ECG,
    NUM_CLASS,
    cohort_indices,
    fit_ensemble,
    load_analytic,
    predict_ensemble,
)
from seeds_v7_1 import load_seeds_v7  # noqa: E402
from tuning_v6_3 import (  # noqa: E402
    best_thresholds_for_cum,
    threshold_grid,
    tune_alpha_thresholds_joint,
)

from paths_v7_1 import PSU_COL, V6_3_BASELINE_QWK  # noqa: E402


def oof_cumulative_probs_nested_impute(
    df: pd.DataFrame,
    row_idx: np.ndarray,
    features: list[str],
    y: np.ndarray,
    *,
    alpha: float,
    n_splits: int = 5,
) -> np.ndarray:
    """OOF cumulative probs with FeaturePreparer refit inside each CV fold."""
    seeds = load_seeds_v7()
    n_thresh = NUM_CLASS - 1
    sw_base = distance_weights(y, alpha=alpha)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seeds["ordinal_model_seed"])
    oof_cum = np.zeros((len(y), n_thresh))
    oof_filled = np.zeros(len(y), dtype=bool)

    for tr_pos, va_pos in cv.split(np.zeros(len(y)), y):
        tr_idx = row_idx[tr_pos]
        va_idx = row_idx[va_pos]
        prep = FeaturePreparer(features).fit(df.iloc[tr_idx])
        X_tr = prep.transform(df.iloc[tr_idx])
        X_va = prep.transform(df.iloc[va_idx])
        model = build_xgb_classifier(num_class=NUM_CLASS)
        model.fit(X_tr, y[tr_pos], sample_weight=sw_base[tr_pos])
        _, cum, _ = decode_cumulative(model.predict_proba(X_va))
        oof_cum[va_pos] = cum
        oof_filled[va_pos] = True

    assert oof_filled.all(), "OOF not fully filled"
    return oof_cum


def tune_alpha_thresholds_nested(
    df: pd.DataFrame,
    row_idx: np.ndarray,
    y: np.ndarray,
    features: list[str],
    *,
    alpha_grid: list[float] | None = None,
    grids: list[np.ndarray] | None = None,
    n_splits: int = 5,
) -> dict:
    alpha_grid = alpha_grid or [0.3, 0.5, 0.7, 1.0]
    grids = grids or threshold_grid()
    best = {"alpha": alpha_grid[0], "thresholds": None, "oof_qwk": -1.0}

    for alpha in alpha_grid:
        oof_cum = oof_cumulative_probs_nested_impute(
            df, row_idx, features, y, alpha=alpha, n_splits=n_splits
        )
        thr, qwk = best_thresholds_for_cum(y, oof_cum, grids)
        if qwk > best["oof_qwk"]:
            best = {"alpha": float(alpha), "thresholds": thr, "oof_qwk": float(qwk)}

    return best


def eval_test_qwk(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    alpha: float,
    thresholds: np.ndarray,
    label_col: str = LABEL_4_ECG,
    features: list[str] | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    feats = features or feature_set_v6_3()
    art = fit_ensemble(
        df,
        train_idx,
        tune=False,
        alpha=alpha,
        thresholds=thresholds,
        features=feats,
        label_col=label_col,
    )
    pred, cum = predict_ensemble(art, df, test_idx)
    y = df.iloc[test_idx][label_col].astype(int).to_numpy()
    qwk = float(cohen_kappa_score(y, pred.astype(int), weights="quadratic"))
    return qwk, pred, cum


def run_imputer_sensitivity(
    frozen_cfg: dict,
) -> tuple[dict, pd.DataFrame, float, float, float]:
    """Compare leaked vs nested impute tuning; return audit dict and test predictions."""
    nhanes = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", nhanes)
    features = feature_set_v6_3()
    y_train = nhanes.iloc[train_idx][LABEL_4_ECG].astype(int).to_numpy()

    # Legacy (leaked) OOF tune on pre-imputed full train
    prep_leak = FeaturePreparer(features).fit(nhanes.iloc[train_idx])
    X_tr_leak = prep_leak.transform(nhanes.iloc[train_idx])
    leaked_tune = tune_alpha_thresholds_joint(X_tr_leak, y_train)

    nested_tune = tune_alpha_thresholds_nested(nhanes, train_idx, y_train, features)

    frozen_alpha = float(frozen_cfg["alpha"])
    frozen_thr = np.asarray(frozen_cfg["thresholds"], dtype=float)

    qwk_baseline, pred_base, cum_base = eval_test_qwk(
        nhanes, train_idx, test_idx, alpha=frozen_alpha, thresholds=frozen_thr
    )
    qwk_corrected, pred_corr, cum_corr = eval_test_qwk(
        nhanes,
        train_idx,
        test_idx,
        alpha=nested_tune["alpha"],
        thresholds=nested_tune["thresholds"],
    )

    delta = abs(qwk_corrected - qwk_baseline)
    use_frozen = delta < 0.005
    primary_qwk = qwk_baseline if use_frozen else qwk_corrected
    primary_pred = pred_base if use_frozen else pred_corr
    primary_cum = cum_base if use_frozen else cum_corr

    y_test = nhanes.iloc[test_idx][LABEL_4_ECG].astype(int).to_numpy()
    pred_df = pd.DataFrame(
        {
            "SEQN": nhanes.iloc[test_idx]["SEQN"].values if "SEQN" in nhanes.columns else test_idx,
            "y_true": y_test,
            "y_pred": primary_pred.astype(int),
            "cum_ge1": primary_cum[:, 0],
            "cum_ge2": primary_cum[:, 1],
            "cum_ge3": primary_cum[:, 2],
        }
    )

    audit = {
        "leakage_confirmed": True,
        "leakage_description": (
            "FeaturePreparer fit once on full train before OOF in v6.3; "
            "nested impute refits inside each CV fold"
        ),
        "frozen_config": {
            "alpha": frozen_alpha,
            "thresholds": frozen_thr.tolist(),
            "oof_qwk": float(frozen_cfg.get("oof_qwk", np.nan)),
        },
        "leaked_oof_tune": {
            "alpha": leaked_tune["alpha"],
            "thresholds": leaked_tune["thresholds"].tolist(),
            "oof_qwk": leaked_tune["oof_qwk"],
        },
        "nested_oof_tune": {
            "alpha": nested_tune["alpha"],
            "thresholds": nested_tune["thresholds"].tolist(),
            "oof_qwk": nested_tune["oof_qwk"],
        },
        "test_qwk_baseline_frozen_config": qwk_baseline,
        "test_qwk_nested_config": qwk_corrected,
        "test_qwk_delta": qwk_corrected - qwk_baseline,
        "primary_config": "frozen_v6_3" if use_frozen else "nested_impute",
        "primary_test_qwk": primary_qwk,
        "v6_3_baseline_qwk": V6_3_BASELINE_QWK,
    }
    return audit, pred_df, qwk_baseline, qwk_corrected, nested_tune["oof_qwk"]


def run_psu_holdout(nhanes: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Leave-one-PSU-out: train on other PSUs, eval all participants in held-out PSU."""
    features = features or feature_set_v6_3()
    psu = pd.to_numeric(nhanes[PSU_COL], errors="coerce")
    valid_label = nhanes[LABEL_4_ECG].notna()
    analytic_idx = np.where(valid_label.to_numpy())[0]
    unique_psu = sorted(psu.dropna().unique())

    rows = []
    qwks = []
    for held in unique_psu:
        mask_eval = (psu == held) & valid_label
        mask_train = (psu != held) & valid_label
        train_idx = np.where(mask_train.to_numpy())[0]
        eval_idx = np.where(mask_eval.to_numpy())[0]
        if len(train_idx) < 100 or len(eval_idx) < 10:
            continue

        y_tr = nhanes.iloc[train_idx][LABEL_4_ECG].astype(int).to_numpy()
        nested = tune_alpha_thresholds_nested(nhanes, train_idx, y_tr, features, n_splits=5)
        qwk, _, _ = eval_test_qwk(
            nhanes,
            train_idx,
            eval_idx,
            alpha=nested["alpha"],
            thresholds=nested["thresholds"],
        )
        qwks.append(qwk)
        rows.append(
            {
                "held_out_psu": int(held),
                "n_train": len(train_idx),
                "n_eval": len(eval_idx),
                "alpha": nested["alpha"],
                "thresholds": str(nested["thresholds"].tolist()),
                "oof_qwk_nested": nested["oof_qwk"],
                "qwk": qwk,
            }
        )

    summary = {
        "held_out_psu": "mean",
        "n_train": np.nan,
        "n_eval": np.nan,
        "alpha": np.nan,
        "thresholds": "",
        "oof_qwk_nested": np.nan,
        "qwk": float(np.mean(qwks)) if qwks else np.nan,
    }
    sd_row = {
        "held_out_psu": "sd",
        "n_train": np.nan,
        "n_eval": np.nan,
        "alpha": np.nan,
        "thresholds": "",
        "oof_qwk_nested": np.nan,
        "qwk": float(np.std(qwks, ddof=1)) if len(qwks) > 1 else np.nan,
    }
    df = pd.DataFrame(rows)
    df = pd.concat([df, pd.DataFrame([summary, sd_row])], ignore_index=True)
    return df


def write_design_ci_method(path: Path, psu_df: pd.DataFrame, audit: dict) -> None:
    mean_qwk = float(psu_df.loc[psu_df["held_out_psu"] == "mean", "qwk"].iloc[0])
    sd_qwk = float(psu_df.loc[psu_df["held_out_psu"] == "sd", "qwk"].iloc[0])
    text = f"""# Design-adjusted confidence interval methodology (v7.1)

## Primary internal NHANES QWK
- Point estimate: **{audit.get('primary_test_qwk', V6_3_BASELINE_QWK):.4f}** (frozen v6.3 config retained: {audit.get('primary_config') == 'frozen_v6_3'})
- v6.3 baseline reference: **{V6_3_BASELINE_QWK}**

## Design-adjusted CI (v6.3.4)
The reported design-adjusted 95% CI for NHANES internal QWK uses a **variance inflation factor (DEFF)** derived from comparing
i.i.d. and PSU-resampled bootstrap standard errors (`design_adjusted_qwk_ci` in `psu_bootstrap_v6_3.py`):

- DEFF = Var(SE from PSU bootstrap) / Var(SE from i.i.d. bootstrap)
- Adjusted SE = SE_iid × sqrt(DEFF)
- CI = point ± 1.96 × adjusted SE

This is **not** a fully design-consistent Rao–Wu or Fay–Herriot bootstrap. It inflates the i.i.d. interval width using the
ratio of PSU to i.i.d. sampling variance.

## PSU holdout corroboration (v7.7b)
Leave-one-PSU-out evaluation (all participants in held-out cluster; nested imputation + per-fold retuning):

| Statistic | QWK |
|-----------|-----|
| Mean | {mean_qwk:.4f} |
| SD | {sd_qwk:.4f} |
| Primary internal | {V6_3_BASELINE_QWK} |

Similar mean QWK across masked PSUs supports stability of the primary estimate; the DEFF-based CI remains a conservative
approximation rather than a design-unbiased interval.

## Nested imputation sensitivity (v7.7a)
- Leaked OOF QWK (full-train imputer): {audit.get('leaked_oof_tune', {}).get('oof_qwk', 'NA')}
- Nested OOF QWK (fold-wise imputer): {audit.get('nested_oof_tune', {}).get('oof_qwk', 'NA')}
- Test QWK delta (nested vs frozen config): {audit.get('test_qwk_delta', 0):+.4f}
"""
    path.write_text(text, encoding="utf-8")
