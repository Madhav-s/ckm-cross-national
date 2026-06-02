"""Metrics helpers and primary baseline loading."""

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

from f1_threshold_utils import f1_optimal_threshold  # noqa: E402
from metrics_utils import (  # noqa: E402
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
    confusion_metrics,
)
from phase4_runner import _weights  # noqa: E402

from f1_internal_experiments.constants import (  # noqa: E402
    N_BOOT,
    PRIMARY_AUROC,
    PRIMARY_F1,
    PRIMARY_PPV,
    PRIMARY_RF_AUROC,
    PRIMARY_RF_F1,
    PRIMARY_RF_PPV,
    PRIMARY_RF_SENSITIVITY,
    PRIMARY_RF_SPECIFICITY,
    PRIMARY_SENSITIVITY,
    PRIMARY_SPECIFICITY,
    PRIMARY_TEST_N,
    PRIMARY_THRESHOLD,
    PRIMARY_TRAIN_N,
    SEED,
)


def load_primary_lr_baseline() -> dict[str, float]:
    return {
        "experiment": "primary_baseline_lr",
        "train_n": PRIMARY_TRAIN_N,
        "test_n": PRIMARY_TEST_N,
        "test_prevalence": np.nan,
        "auroc": PRIMARY_AUROC,
        "f1": PRIMARY_F1,
        "sensitivity": PRIMARY_SENSITIVITY,
        "specificity": PRIMARY_SPECIFICITY,
        "ppv": PRIMARY_PPV,
        "npv": np.nan,
        "threshold": PRIMARY_THRESHOLD,
        "delta_f1_vs_primary": 0.0,
        "delta_auroc_vs_primary": 0.0,
        "interpretation_note": "",
    }


def load_primary_rf_baseline() -> dict[str, float]:
    return {
        "experiment": "primary_baseline_rf",
        "train_n": PRIMARY_TRAIN_N,
        "test_n": PRIMARY_TEST_N,
        "test_prevalence": np.nan,
        "auroc": PRIMARY_RF_AUROC,
        "f1": PRIMARY_RF_F1,
        "sensitivity": PRIMARY_RF_SENSITIVITY,
        "specificity": PRIMARY_RF_SPECIFICITY,
        "ppv": PRIMARY_RF_PPV,
        "npv": np.nan,
        "threshold": np.nan,
        "delta_f1_vs_primary": PRIMARY_RF_F1 - PRIMARY_F1,
        "delta_auroc_vs_primary": PRIMARY_RF_AUROC - PRIMARY_AUROC,
        "interpretation_note": "Secondary reference: primary pipeline Random Forest",
    }


def load_primary_baseline() -> dict[str, float]:
    """Backward-compatible alias."""
    return load_primary_lr_baseline()


def best_f1_threshold_supplementary(y: np.ndarray, p: np.ndarray) -> float:
    """Match supplementary ML threshold grid (0.05–0.95 step 0.01)."""
    grid = np.arange(0.05, 0.951, 0.01)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = confusion_metrics(y, p, float(t))["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def evaluate_test_metrics(
    y_train: np.ndarray,
    p_train: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    *,
    cfg,
    df,
    test_idx: np.ndarray,
    threshold: float | None = None,
    use_supplementary_threshold: bool = False,
) -> dict[str, Any]:
    sw_test = _weights(cfg, df, test_idx, weighted=True)
    if threshold is None:
        if use_supplementary_threshold:
            tval = best_f1_threshold_supplementary(y_train, p_train)
        else:
            tval, _ = f1_optimal_threshold(y_train, p_train, sample_weight=None)
    else:
        tval = float(threshold)

    prob_cis = bootstrap_probabilistic_cis(
        y_test, p_test, n_boot=N_BOOT, seed=SEED, sample_weight=sw_test
    )
    conf_cis = bootstrap_confusion_cis(
        y_test, p_test, tval, n_boot=N_BOOT, seed=SEED, sample_weight=sw_test
    )

    out: dict[str, Any] = {"threshold": tval}
    for k, (pt, lo, hi) in prob_cis.items():
        out[k] = pt
        out[f"{k}_ci_lower"] = lo
        out[f"{k}_ci_upper"] = hi
    for k, (pt, lo, hi) in conf_cis.items():
        if k not in ("tp", "fp", "tn", "fn"):
            out[k] = pt
            out[f"{k}_ci_lower"] = lo
            out[f"{k}_ci_upper"] = hi
        else:
            out[k] = pt
    return out


def comparison_to_primary(
    metrics: dict[str, Any],
    *,
    experiment: str,
    train_n: int,
    test_n: int,
    test_prevalence: float,
    interpretation_note: str = "",
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "train_n": train_n,
        "test_n": test_n,
        "test_prevalence": test_prevalence,
        "auroc": metrics["auroc"],
        "f1": metrics["f1"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "ppv": metrics["ppv"],
        "npv": metrics.get("npv", np.nan),
        "threshold": metrics.get("threshold", np.nan),
        "primary_f1": PRIMARY_F1,
        "primary_auroc": PRIMARY_AUROC,
        "delta_f1_vs_primary": metrics["f1"] - PRIMARY_F1,
        "delta_auroc_vs_primary": metrics["auroc"] - PRIMARY_AUROC,
        "interpretation_note": interpretation_note,
    }


def comparison_to_rf(
    metrics: dict[str, Any],
    *,
    experiment: str,
    train_n: int,
    test_n: int,
    test_prevalence: float,
    interpretation_note: str = "",
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "train_n": train_n,
        "test_n": test_n,
        "test_prevalence": test_prevalence,
        "auroc": metrics["auroc"],
        "f1": metrics["f1"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "ppv": metrics["ppv"],
        "npv": metrics.get("npv", np.nan),
        "threshold": metrics.get("threshold", np.nan),
        "primary_rf_f1": PRIMARY_RF_F1,
        "primary_rf_auroc": PRIMARY_RF_AUROC,
        "delta_f1_vs_primary_rf": metrics["f1"] - PRIMARY_RF_F1,
        "delta_auroc_vs_primary_rf": metrics["auroc"] - PRIMARY_RF_AUROC,
        "interpretation_note": interpretation_note,
    }


def write_comparison_csv(path: Path, row: dict[str, Any]) -> None:
    pd.DataFrame([row]).to_csv(path, index=False)
