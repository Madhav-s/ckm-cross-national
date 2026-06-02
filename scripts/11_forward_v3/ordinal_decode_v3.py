"""OOF cumulative threshold tuning and distance-based sample weights."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

from ordinal_models_v3 import cumulative_ge_cum, decode_cumulative
from seeds import load_forward_v2_seeds
from train_xgb import build_xgb_classifier


def distance_weights(y: np.ndarray, *, alpha: float = 0.5) -> np.ndarray:
    y = np.asarray(y).astype(int)
    modal = int(np.bincount(y).argmax())
    return (1.0 + np.abs(y - modal)) ** alpha


def decode_with_thresholds(cum: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    thr = np.asarray(thresholds, dtype=float).ravel()
    return (cum >= thr.reshape(1, -1)).sum(axis=1).astype(int)


def tune_thresholds_oof(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    n_splits: int = 5,
    grid: np.ndarray | None = None,
    num_class: int = 5,
) -> tuple[np.ndarray, float]:
    """Grid-search K-1 thresholds on OOF cumulative probs (train only)."""
    seeds = load_forward_v2_seeds()
    if grid is None:
        grid = np.round(np.arange(0.35, 0.651, 0.05), 2)
    k = num_class
    n_thresh = k - 1
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seeds["ordinal_model_seed"])
    oof_cum = np.zeros((len(y), n_thresh))
    oof_filled = np.zeros(len(y), dtype=bool)

    for tr, va in cv.split(X, y):
        model = build_xgb_classifier(num_class=num_class)
        sw = sample_weight[tr] if sample_weight is not None else None
        model.fit(X[tr], y[tr], sample_weight=sw)
        _, cum, _ = decode_cumulative(model.predict_proba(X[va]))
        oof_cum[va] = cum
        oof_filled[va] = True

    assert oof_filled.all()
    best_thr = np.full(n_thresh, 0.5)
    best_qwk = -1.0
    for t1 in grid:
        for t2 in grid:
            for t3 in grid:
                for t4 in grid:
                    thr = np.array([t1, t2, t3, t4][:n_thresh])
                    pred = decode_with_thresholds(oof_cum, thr)
                    qwk = cohen_kappa_score(y, pred, weights="quadratic")
                    if qwk > best_qwk:
                        best_qwk = qwk
                        best_thr = thr.copy()
    return best_thr, float(best_qwk)
