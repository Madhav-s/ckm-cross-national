"""Strategy 3: stacked ensemble (LR + RF + shallow NN meta-LR)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from common import resolve_device  # noqa: E402
from feature_sets import feature_list_for_outcome  # noqa: E402
from model_runner import build_model, fit_torch_probs  # noqa: E402
from phase4_runner import TUNERS, _fit_sklearn_model, _predict  # noqa: E402
from prep_data import prep_xy_custom  # noqa: E402

from f1_push.constants import CELLS, SEED  # noqa: E402
from f1_push.load_data import get_cell_bundle, load_cohorts  # noqa: E402
from f1_push.metrics_helper import assess_win, evaluate_probs  # noqa: E402

BASE_MODELS = ["logistic_regression", "random_forest", "neural_network_shallow"]
N_FOLDS = 5


def _oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    *,
    use_gpu: bool,
    device_name: str | None,
) -> np.ndarray:
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        if model_name == "neural_network_shallow":
            p_tr, p_va = fit_torch_probs(
                model_name,
                X[tr],
                y[tr],
                X[va],
                SEED + fold,
                device_name,
                balanced=True,
            )
            oof[va] = p_va
            continue
        if model_name == "xgboost":
            params = TUNERS[model_name](X[tr], y[tr], None, SEED + fold, use_gpu=use_gpu)
        else:
            params = TUNERS[model_name](X[tr], y[tr], None, SEED + fold)
        model = build_model(model_name, params, SEED + fold, weighted=False, use_gpu=use_gpu)
        fitted, platt = _fit_sklearn_model(
            model_name,
            model,
            X[tr],
            y[tr],
            None,
            SEED + fold,
            params=params,
            weighted=False,
            use_gpu=use_gpu,
        )
        oof[va] = _predict(fitted, platt, X[va])
    return oof


def _fit_base_full(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    model_name: str,
    *,
    use_gpu: bool,
    device_name: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    if model_name == "neural_network_shallow":
        return fit_torch_probs(
            model_name, X_tr, y_tr, X_te, SEED, device_name, balanced=True
        )
    if model_name == "xgboost":
        params = TUNERS[model_name](X_tr, y_tr, None, SEED, use_gpu=use_gpu)
    else:
        params = TUNERS[model_name](X_tr, y_tr, None, SEED)
    model = build_model(model_name, params, SEED, weighted=False, use_gpu=use_gpu)
    fitted, platt = _fit_sklearn_model(
        model_name,
        model,
        X_tr,
        y_tr,
        None,
        SEED,
        params=params,
        weighted=False,
        use_gpu=use_gpu,
    )
    return _predict(fitted, platt, X_tr), _predict(fitted, platt, X_te)


def run_stacked(cohorts: dict | None = None) -> pd.DataFrame:
    if cohorts is None:
        cohorts = load_cohorts()
    device = resolve_device()
    use_gpu = device == "cuda"
    summary_rows: list[dict[str, Any]] = []

    for cohort, outcome in CELLS:
        bundle = get_cell_bundle(cohorts, cohort, outcome)
        features = feature_list_for_outcome(outcome)
        df = bundle["df"]
        train_idx = bundle["train_idx"]
        test_idx = bundle["test_idx"]
        y = bundle["y"]

        X_tr_df, y_tr, imp = prep_xy_custom(df, train_idx, y[train_idx], features)
        X_te_df, y_te, _ = prep_xy_custom(df, test_idx, y[test_idx], features, imp)
        X_tr = X_tr_df.to_numpy(dtype=float)
        X_te = X_te_df.to_numpy(dtype=float)

        oof_cols = []
        test_cols = []
        for model_name in BASE_MODELS:
            oof_cols.append(_oof_predictions(X_tr, y_tr, model_name, use_gpu=use_gpu, device_name=device))
            p_tr, p_te = _fit_base_full(
                X_tr, y_tr, X_te, model_name, use_gpu=use_gpu, device_name=device
            )
            test_cols.append(p_te)

        X_oof = np.column_stack(oof_cols)
        X_meta_te = np.column_stack(test_cols)

        meta = LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=SEED,
        )
        meta.fit(X_oof, y_tr)
        p_meta_tr = meta.predict_proba(X_oof)[:, 1]
        p_meta_te = meta.predict_proba(X_meta_te)[:, 1]

        m = evaluate_probs(
            y_tr,
            p_meta_tr,
            y_te,
            p_meta_te,
            cfg=bundle["cfg"],
            df=df,
            test_idx=test_idx,
        )
        win = assess_win(cohort, outcome, "stacked", m["f1"], m["auroc"])
        summary_rows.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "strategy": "stacked",
                "base_models": ",".join(BASE_MODELS),
                **{k: m[k] for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                **{f"{k}_ci_lower": m.get(f"{k}_ci_lower") for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                **{f"{k}_ci_upper": m.get(f"{k}_ci_upper") for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv"]},
                "threshold_value": m["threshold_value"],
                **win,
            }
        )
        print(
            f"  stacked {cohort}/{outcome}: AUROC={m['auroc']:.4f} F1={m['f1']:.4f} "
            f"dF1={win['delta_f1']:+.4f} works={win['strategy_works']}",
            flush=True,
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        ROOT / "outputs" / "ckd_cvd" / "f1_push" / "stacked_metrics.csv", index=False
    )
    return summary_df
