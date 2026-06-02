"""OOF tuning with v6.2 early-stopping XGB models."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))

from ordinal_decode_v3 import decode_with_thresholds, distance_weights  # noqa: E402
from ordinal_models_v3 import decode_cumulative  # noqa: E402
from paths_v6_2 import NUM_CLASS, V6_LOCKED_THRESHOLDS
from seeds_v6_2 import load_seeds_v6_2
from train_models_v6_2 import build_xgb_classifier, fit_xgb
from tuning_v6_2 import threshold_grid


def oof_cumulative_probs_es(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 5,
    num_class: int = NUM_CLASS,
) -> np.ndarray:
    seeds = load_seeds_v6_2()
    n_thresh = num_class - 1
    sw_base = distance_weights(y, alpha=alpha) if sample_weight is None else sample_weight
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seeds["ordinal_model_seed"])
    oof_cum = np.zeros((len(y), n_thresh))
    oof_filled = np.zeros(len(y), dtype=bool)

    for tr, va in cv.split(X, y):
        sw_tr = sw_base[tr] if sw_base is not None else None
        model, _ = fit_xgb(
            X[tr],
            y[tr],
            X[va],
            y[va],
            sample_weight=sw_tr,
            num_class=num_class,
        )
        _, cum, _ = decode_cumulative(model.predict_proba(X[va]))
        oof_cum[va] = cum
        oof_filled[va] = True

    assert oof_filled.all()
    return oof_cum


def best_thresholds_for_cum(
    y: np.ndarray,
    oof_cum: np.ndarray,
    grids: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    grids = grids or threshold_grid()
    best_thr = np.full(oof_cum.shape[1], 0.5)
    best_qwk = -1.0
    for combo in itertools.product(*grids):
        thr = np.asarray(combo, dtype=float)
        pred = decode_with_thresholds(oof_cum, thr)
        qwk = cohen_kappa_score(y, pred, weights="quadratic")
        if qwk > best_qwk:
            best_qwk = qwk
            best_thr = thr.copy()
    return best_thr, float(best_qwk)


def tune_alpha_thresholds_joint_es(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alpha_grid: list[float] | None = None,
    grids: list[np.ndarray] | None = None,
    n_splits: int = 5,
) -> dict:
    alpha_grid = alpha_grid or [0.3, 0.5, 0.7, 1.0]
    grids = grids or threshold_grid()
    best = {"alpha": alpha_grid[0], "thresholds": np.array(V6_LOCKED_THRESHOLDS), "oof_qwk": -1.0}

    for alpha in alpha_grid:
        sw = distance_weights(y, alpha=alpha)
        oof_cum = oof_cumulative_probs_es(X, y, alpha=alpha, sample_weight=sw, n_splits=n_splits)
        thr, qwk = best_thresholds_for_cum(y, oof_cum, grids)
        if qwk > best["oof_qwk"]:
            best = {"alpha": alpha, "thresholds": thr, "oof_qwk": qwk}

    return best
