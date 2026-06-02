"""Joint alpha and cumulative-threshold OOF tuning for v6.1."""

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
from train_xgb import build_xgb_classifier  # noqa: E402

from paths_v6_1 import NUM_CLASS, V6_LOCKED_THRESHOLDS  # noqa: E402
from seeds_v6_1 import load_seeds_v6_1  # noqa: E402


def threshold_grid(
    locked: list[float] | None = None,
    *,
    delta: float = 0.10,
    step: float = 0.01,
    clamp: tuple[float, float] = (0.05, 0.95),
) -> list[np.ndarray]:
    locked = locked or V6_LOCKED_THRESHOLDS
    grids = []
    for t in locked:
        lo = max(clamp[0], round(t - delta, 2))
        hi = min(clamp[1], round(t + delta, 2))
        grids.append(np.round(np.arange(lo, hi + step / 2, step), 2))
    return grids


def oof_cumulative_probs(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 5,
    num_class: int = NUM_CLASS,
) -> np.ndarray:
    seeds = load_seeds_v6_1()
    n_thresh = num_class - 1
    sw_base = distance_weights(y, alpha=alpha) if sample_weight is None else sample_weight
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seeds["ordinal_model_seed"])
    oof_cum = np.zeros((len(y), n_thresh))
    oof_filled = np.zeros(len(y), dtype=bool)

    for tr, va in cv.split(X, y):
        model = build_xgb_classifier(num_class=num_class)
        model.fit(X[tr], y[tr], sample_weight=sw_base[tr])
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


def tune_alpha_thresholds_joint(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alpha_grid: list[float] | None = None,
    grids: list[np.ndarray] | None = None,
    n_splits: int = 5,
) -> dict:
    """Select (alpha, thresholds) maximizing OOF QWK on NHANES train."""
    alpha_grid = alpha_grid or [0.3, 0.5, 0.7, 1.0]
    grids = grids or threshold_grid()
    best = {"alpha": alpha_grid[0], "thresholds": np.array(V6_LOCKED_THRESHOLDS), "oof_qwk": -1.0}

    for alpha in alpha_grid:
        sw = distance_weights(y, alpha=alpha)
        oof_cum = oof_cumulative_probs(X, y, alpha=alpha, sample_weight=sw, n_splits=n_splits)
        thr, qwk = best_thresholds_for_cum(y, oof_cum, grids)
        if qwk > best["oof_qwk"]:
            best = {"alpha": alpha, "thresholds": thr, "oof_qwk": qwk}

    return best
