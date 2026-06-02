"""Strategy 1: two-stage cascaded classifier (LR screener + XGB confirmer)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from common import resolve_device  # noqa: E402
from feature_sets import feature_list_for_outcome  # noqa: E402
from model_runner import build_model  # noqa: E402
from phase4_runner import TUNERS, _fit_sklearn_model, _predict  # noqa: E402
from prep_data import prep_xy_custom  # noqa: E402

from f1_push.constants import CASCADE_STAGE1_THRESHOLD, CELLS, SEED  # noqa: E402
from f1_push.load_data import get_cell_bundle, load_cohorts  # noqa: E402
from f1_push.metrics_helper import assess_win, evaluate_probs  # noqa: E402


def _fit_lr_xgb_cascade(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y: np.ndarray,
    features: list[str],
    *,
    use_gpu: bool,
) -> tuple[np.ndarray, np.ndarray]:
    X_tr_df, y_tr, imp = prep_xy_custom(df, train_idx, y[train_idx], features)
    X_te_df, y_te, _ = prep_xy_custom(df, test_idx, y[test_idx], features, imp)
    X_tr = X_tr_df.to_numpy(dtype=float)
    X_te = X_te_df.to_numpy(dtype=float)

    lr_params = TUNERS["logistic_regression"](X_tr, y_tr, None, SEED)
    lr = build_model("logistic_regression", lr_params, SEED, weighted=False, use_gpu=False)
    lr_fit, lr_platt = _fit_sklearn_model(
        "logistic_regression", lr, X_tr, y_tr, None, SEED,
        params=lr_params, weighted=False, use_gpu=False,
    )
    p1_tr = _predict(lr_fit, lr_platt, X_tr)
    p1_te = _predict(lr_fit, lr_platt, X_te)

    s1_tr = p1_tr >= CASCADE_STAGE1_THRESHOLD
    s1_te = p1_te >= CASCADE_STAGE1_THRESHOLD

    p2_tr = np.zeros(len(y_tr))
    p2_te = np.zeros(len(y_te))

    if s1_tr.sum() >= 10 and len(np.unique(y_tr[s1_tr])) == 2:
        X_s1 = X_tr[s1_tr]
        y_s1 = y_tr[s1_tr]
        xgb_params = TUNERS["xgboost"](X_s1, y_s1, None, SEED, use_gpu=use_gpu)
        xgb = build_model("xgboost", xgb_params, SEED, weighted=False, use_gpu=use_gpu)
        xgb_fit, xgb_platt = _fit_sklearn_model(
            "xgboost", xgb, X_s1, y_s1, None, SEED,
            params=xgb_params, weighted=False, use_gpu=use_gpu,
        )
        p2_tr[s1_tr] = _predict(xgb_fit, xgb_platt, X_s1)
        if s1_te.any():
            p2_te[s1_te] = _predict(xgb_fit, xgb_platt, X_te[s1_te])

    # Combined score: product (0 if stage1 negative)
    p_cascade_tr = p1_tr * p2_tr
    p_cascade_te = p1_te * p2_te
    return p_cascade_tr, p_cascade_te


def run_cascaded(cohorts: dict | None = None) -> pd.DataFrame:
    if cohorts is None:
        cohorts = load_cohorts()
    use_gpu = resolve_device() == "cuda"
    summary_rows: list[dict[str, Any]] = []

    for cohort, outcome in CELLS:
        bundle = get_cell_bundle(cohorts, cohort, outcome)
        features = feature_list_for_outcome(outcome)
        p_tr, p_te = _fit_lr_xgb_cascade(
            bundle["df"],
            bundle["train_idx"],
            bundle["test_idx"],
            bundle["y"],
            features,
            use_gpu=use_gpu,
        )
        y_tr = bundle["y"][bundle["train_idx"]]
        y_te = bundle["y"][bundle["test_idx"]]
        m = evaluate_probs(
            y_tr,
            p_tr,
            y_te,
            p_te,
            cfg=bundle["cfg"],
            df=bundle["df"],
            test_idx=bundle["test_idx"],
        )
        win = assess_win(cohort, outcome, "cascaded", m["f1"], m["auroc"])
        summary_rows.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "strategy": "cascaded",
                "stage1_threshold": CASCADE_STAGE1_THRESHOLD,
                **{k: m[k] for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                **{f"{k}_ci_lower": m.get(f"{k}_ci_lower") for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                **{f"{k}_ci_upper": m.get(f"{k}_ci_upper") for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                "threshold_value": m["threshold_value"],
                **win,
            }
        )
        print(
            f"  cascaded {cohort}/{outcome}: AUROC={m['auroc']:.4f} F1={m['f1']:.4f} "
            f"dF1={win['delta_f1']:+.4f} works={win['strategy_works']}",
            flush=True,
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        ROOT / "outputs" / "ckd_cvd" / "f1_push" / "cascaded_metrics.csv", index=False
    )
    return summary_df
