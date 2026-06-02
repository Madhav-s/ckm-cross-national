"""Steyerberg/Debray calibration-drift decomposition for KNHANES transport."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v7"))

from calibration_v7 import expected_calibration_error  # noqa: E402
from metrics_v2 import calibration_stats  # noqa: E402
from ordinal_v6_3 import platt_apply, platt_fit  # noqa: E402


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def intercept_only_recalibrate_v2(y_cal: np.ndarray, p_cal: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    y = y_cal.astype(int)
    p = np.clip(p_cal, 1e-6, 1 - 1e-6)
    obs = y.mean()
    pred = p.mean()
    shift = np.log(obs / (1 - obs)) - np.log(pred / (1 - pred))
    logit_eval = _logit(p_eval) + shift
    return 1.0 / (1.0 + np.exp(-logit_eval))


def slope_only_recalibrate(
    y_cal: np.ndarray, p_cal: np.ndarray, p_eval: np.ndarray
) -> tuple[np.ndarray, float, float]:
    intercept, slope = calibration_stats(y_cal, p_cal)
    logit_eval = _logit(p_eval)
    if not np.isfinite(intercept) or not np.isfinite(slope):
        return p_eval.copy(), intercept, slope
    adjusted = 1.0 / (1.0 + np.exp(-(intercept + slope * logit_eval)))
    return adjusted, intercept, slope


def debray_decomposition_row(
    margin: int,
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    p_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict:
    y_bin_cal = (y_cal >= margin).astype(int)
    y_bin_ev = (y_eval >= margin).astype(int)
    brier_before = brier_score_loss(y_bin_ev, p_eval)

    p_int = intercept_only_recalibrate_v2(y_bin_cal, p_cal, p_eval)
    brier_int = brier_score_loss(y_bin_ev, p_int)

    p_slope, intercept, slope = slope_only_recalibrate(y_bin_cal, p_cal, p_eval)
    brier_slope = brier_score_loss(y_bin_ev, p_slope)

    platt = platt_fit(y_bin_cal, p_cal)
    p_full = platt_apply(platt, p_eval)
    brier_full = brier_score_loss(y_bin_ev, p_full)

    ece_before = expected_calibration_error(y_bin_ev, p_eval)
    ece_after = expected_calibration_error(y_bin_ev, p_full)

    return {
        "margin": f"P(Y>={margin})",
        "n_cal": len(y_cal),
        "prevalence": float(y_bin_cal.mean()),
        "intercept_only_delta_brier": float(brier_before - brier_int),
        "slope_only_delta_brier": float(brier_before - brier_slope),
        "full_platt_delta_brier": float(brier_before - brier_full),
        "intercept": float(intercept),
        "slope": float(slope),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": float(brier_before),
        "brier_after_full": float(brier_full),
    }


def run_debray_decomposition(
    y_cal: np.ndarray,
    cum_cal: np.ndarray,
    cum_eval: np.ndarray,
    y_eval: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for j, margin in enumerate((1, 2, 3)):
        rows.append(
            debray_decomposition_row(
                margin,
                y_cal,
                cum_cal[:, j],
                cum_eval[:, j],
                y_eval,
            )
        )
    return pd.DataFrame(rows)
