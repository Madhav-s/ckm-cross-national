"""Ordinal calibration methods for forward v7.2 and v7.5."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, cohen_kappa_score, classification_report

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))

from ordinal_decode_v3 import decode_with_thresholds  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    apply_temperature_cum,
    enforce_monotonic_cum,
    platt_calibrate_cumulative,
    recalibrate_platt_rethreshold,
)
from tuning_v6_3 import best_thresholds_for_cum, threshold_grid  # noqa: E402

STAGES = [0, 1, 2, 3]


def _clip_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if not mask.any():
            continue
        ece += mask.sum() / n * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def macro_margin_ece(y_true: np.ndarray, cum: np.ndarray) -> float:
    yt = np.asarray(y_true).astype(int)
    eces = []
    for j in range(cum.shape[1]):
        y_bin = (yt >= j + 1).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        eces.append(expected_calibration_error(y_bin, cum[:, j]))
    return float(np.mean(eces)) if eces else np.nan


def cumulative_nll(y_true: np.ndarray, cum: np.ndarray) -> float:
    yt = np.asarray(y_true).astype(int)
    cum = np.clip(cum, 1e-6, 1 - 1e-6)
    nll = 0.0
    n = len(yt)
    for j in range(cum.shape[1]):
        y_bin = (yt >= j + 1).astype(int)
        p = cum[:, j]
        nll -= np.mean(y_bin * np.log(p) + (1 - y_bin) * np.log(1 - p))
    return float(nll / cum.shape[1])


def fit_temperature_nll(
    y_cal: np.ndarray,
    cum_cal: np.ndarray,
    *,
    t_bounds: tuple[float, float] = (0.1, 10.0),
) -> float:
    def objective(t: float) -> float:
        adj = apply_temperature_cum(cum_cal, t)
        return cumulative_nll(y_cal, adj)

    res = minimize_scalar(objective, bounds=t_bounds, method="bounded")
    return float(res.x)


def apply_temperature_nll_recal(
    y_cal: np.ndarray,
    cum_cal: np.ndarray,
    cum_eval: np.ndarray,
    source_thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    t = fit_temperature_nll(y_cal, cum_cal)
    cum_cal_t = apply_temperature_cum(cum_cal, t)
    cum_eval_t = apply_temperature_cum(cum_eval, t)
    grids = threshold_grid(locked=source_thresholds.tolist())
    thr, _ = best_thresholds_for_cum(y_cal, cum_cal_t, grids)
    pred = decode_with_thresholds(cum_eval_t, thr)
    return pred, cum_eval_t, thr, t


def _beta_apply(a: float, b: float, p: np.ndarray) -> np.ndarray:
    logit = _clip_logit(p)
    return 1.0 / (1.0 + np.exp(-(a * logit + b)))


def fit_beta_margin(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    from scipy.optimize import minimize

    p = np.clip(p, 1e-6, 1 - 1e-6)
    y = y.astype(int)

    def nll(params: np.ndarray) -> float:
        a, b = params
        q = _beta_apply(a, b, p)
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def beta_calibrate_cumulative(
    y_cal: np.ndarray,
    cum_cal: np.ndarray,
    cum_target: np.ndarray,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    out = cum_target.copy()
    params: list[tuple[float, float]] = []
    for j in range(cum_cal.shape[1]):
        y_bin = (y_cal >= j + 1).astype(int)
        if len(np.unique(y_bin)) < 2:
            params.append((1.0, 0.0))
            continue
        a, b = fit_beta_margin(y_bin, cum_cal[:, j])
        out[:, j] = _beta_apply(a, b, cum_target[:, j])
        params.append((a, b))
    return enforce_monotonic_cum(out), params


def apply_beta_recal(
    y_cal: np.ndarray,
    cum_cal: np.ndarray,
    cum_eval: np.ndarray,
    source_thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    cum_cal_b, params = beta_calibrate_cumulative(y_cal, cum_cal, cum_cal)
    cum_eval_b, _ = beta_calibrate_cumulative(y_cal, cum_cal, cum_eval)
    grids = threshold_grid(locked=source_thresholds.tolist())
    thr, _ = best_thresholds_for_cum(y_cal, cum_cal_b, grids)
    pred = decode_with_thresholds(cum_eval_b, thr)
    return pred, cum_eval_b, thr, params


def eval_calibration_row(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cum: np.ndarray,
    *,
    method: str,
    cohort: str,
) -> dict:
    yt = np.asarray(y_true).astype(int)
    rep = classification_report(yt, y_pred.astype(int), labels=STAGES, output_dict=True, zero_division=0)
    y_ge3 = (yt >= 3).astype(int)
    ece_stage3 = expected_calibration_error(y_ge3, cum[:, 2]) if cum.shape[1] >= 3 else np.nan
    return {
        "method": method,
        "cohort": cohort,
        "qwk": float(cohen_kappa_score(yt, y_pred.astype(int), weights="quadratic")),
        "recall_stage3": float(rep.get("3", {}).get("recall", np.nan)),
        "ece_stage3_margin": ece_stage3,
        "ece_macro_margins": macro_margin_ece(yt, cum),
        "n": len(yt),
    }


def v63_platt_rethreshold(
    y_cal: np.ndarray,
    cum_cal: np.ndarray,
    cum_eval: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pred, cum_eval_p, _, _ = recalibrate_platt_rethreshold(y_cal, cum_cal, cum_eval, thresholds)
    return pred, cum_eval_p
