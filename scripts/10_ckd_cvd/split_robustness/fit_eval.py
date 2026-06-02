"""Fit LR/RF/XGB on reversed splits; evaluate on held-out test only."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from common import resolve_device  # noqa: E402
from feature_sets import feature_list_for_outcome  # noqa: E402
from f1_threshold_utils import f1_optimal_threshold  # noqa: E402
from metrics_utils import (  # noqa: E402
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
    plot_confusion_matrix,
)
from model_runner import build_model  # noqa: E402
from phase4_runner import (  # noqa: E402
    TUNERS,
    _fit_sklearn_model,
    _predict,
    _weights,
)
from prep_data import prep_xy_custom  # noqa: E402

from split_robustness.constants import (  # noqa: E402
    MODELS,
    N_BOOT,
    OUT_ROOT,
    OUTCOMES,
    SEED,
    WEIGHT_SPECS,
)


def _tune_params(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sw_train: np.ndarray | None,
    *,
    use_gpu: bool,
) -> dict[str, Any]:
    tuner = TUNERS[model_name]
    if model_name == "xgboost":
        return tuner(X_train, y_train, sw_train, SEED, use_gpu=use_gpu)
    return tuner(X_train, y_train, sw_train, SEED)


def _fit_sklearn_probs(
    model_name: str,
    params: dict,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y: np.ndarray,
    features: list[str],
    cfg,
    *,
    weighted: bool,
    use_gpu: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train sklearn model; return y_train, p_train, y_test, p_test."""
    X_train_df, y_train, imputer = prep_xy_custom(
        df, train_idx, y[train_idx], features
    )
    X_test_df, y_test, _ = prep_xy_custom(
        df, test_idx, y[test_idx], features, imputer
    )
    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)
    sw_train = _weights(cfg, df, train_idx, weighted=weighted)

    model = build_model(model_name, params, SEED, weighted=weighted, use_gpu=use_gpu)
    fitted, platt = _fit_sklearn_model(
        model_name,
        model,
        X_train,
        y_train,
        sw_train,
        SEED,
        params=params,
        weighted=weighted,
        use_gpu=use_gpu,
    )
    return (
        y_train,
        _predict(fitted, platt, X_train),
        y_test,
        _predict(fitted, platt, X_test),
    )


def run_model_fits(
    cohorts: dict[str, dict[str, Any]],
    splits: dict[tuple[str, str], dict[str, Any]],
) -> pd.DataFrame:
    """Run all model fits; return long-format metrics_reversed_split."""
    device_name = resolve_device()
    use_gpu = device_name == "cuda"
    print(
        f"  XGBoost training device: {device_name} "
        f"(LR/RF/grid-search/bootstrap remain CPU-bound)",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    cm_dir = OUT_ROOT / "confusion_matrices"

    for prefix, bundle in cohorts.items():
        cfg = bundle["cfg"]
        df = bundle["df"]
        for outcome in OUTCOMES:
            key = (prefix, outcome)
            if key not in splits:
                continue
            split = splits[key]
            train_idx = split["train_idx"]
            test_idx = split["test_idx"]
            y = split["y"]
            features = feature_list_for_outcome(outcome)
            sw_test = _weights(cfg, df, test_idx, weighted=True)
            if sw_test is None:
                sw_test = np.ones(len(test_idx))

            for model_name in MODELS:
                # Tune on unweighted protocol (matches primary hp selection)
                X_tr_df, y_tr, imp = prep_xy_custom(
                    df, train_idx, y[train_idx], features
                )
                X_tr = X_tr_df.to_numpy(dtype=float)
                params = _tune_params(
                    model_name, X_tr, y_tr, None, use_gpu=use_gpu
                )

                for weight_spec, weighted in [
                    ("unweighted", False),
                    ("weighted", True),
                ]:
                    if model_name in {
                        "logistic_regression",
                        "random_forest",
                        "xgboost",
                    }:
                        y_tr, p_tr, y_te, p_te = _fit_sklearn_probs(
                            model_name,
                            params,
                            df,
                            train_idx,
                            test_idx,
                            y,
                            features,
                            cfg,
                            weighted=weighted,
                            use_gpu=use_gpu,
                        )
                    else:
                        raise ValueError(model_name)

                    sw_tr_w = _weights(cfg, df, train_idx, weighted=True)
                    if sw_tr_w is None:
                        sw_tr_w = np.ones(len(train_idx))

                    sw_eval = sw_test if weight_spec == "weighted" else None
                    prob_cis = bootstrap_probabilistic_cis(
                        y_te,
                        p_te,
                        n_boot=N_BOOT,
                        seed=SEED,
                        sample_weight=sw_eval,
                    )
                    for metric, (point, lo, hi) in prob_cis.items():
                        rows.append(
                            {
                                "cohort": prefix,
                                "outcome": outcome,
                                "model": model_name,
                                "weight_spec": weight_spec,
                                "threshold_type": "probabilistic",
                                "threshold_value": np.nan,
                                "metric": metric,
                                "point_estimate": point,
                                "ci_lower": lo,
                                "ci_upper": hi,
                            }
                        )

                    sw_thr = sw_tr_w if weight_spec == "weighted" else None
                    tval, _ = f1_optimal_threshold(
                        y_tr, p_tr, sample_weight=sw_thr
                    )
                    conf_cis = bootstrap_confusion_cis(
                        y_te,
                        p_te,
                        tval,
                        n_boot=N_BOOT,
                        seed=SEED,
                        sample_weight=sw_eval,
                    )
                    for metric, (point, lo, hi) in conf_cis.items():
                        rows.append(
                            {
                                "cohort": prefix,
                                "outcome": outcome,
                                "model": model_name,
                                "weight_spec": weight_spec,
                                "threshold_type": "f1_optimal",
                                "threshold_value": tval,
                                "metric": metric,
                                "point_estimate": point,
                                "ci_lower": lo,
                                "ci_upper": hi,
                            }
                        )

                    cm_path = (
                        cm_dir
                        / f"{prefix}_{outcome}_{model_name}_{weight_spec}.png"
                    )
                    plot_confusion_matrix(
                        y_te,
                        p_te,
                        tval,
                        f"{prefix} {outcome} {model_name} ({weight_spec})",
                        cm_path,
                    )
                    print(
                        f"  fit {prefix}/{outcome}/{model_name}/{weight_spec} "
                        f"AUROC={prob_cis['auroc'][0]:.4f} F1={conf_cis['f1'][0]:.4f}",
                        flush=True,
                    )

    out = pd.DataFrame(rows)
    out_path = OUT_ROOT / "metrics_reversed_split.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} rows)", flush=True)
    return out
