"""Ordinal model implementations for v3 Fix 2+."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    HAS_ORDERED = True
except ImportError:
    HAS_ORDERED = False

try:
    from mord import LogisticAT

    HAS_MORD = True
except ImportError:
    HAS_MORD = False

from train_xgb import build_xgb_classifier


def predict_multiclass_lr(X_train, y_train, X_test) -> np.ndarray:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=5000, solver="lbfgs", C=1.0)),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe.predict(X_test).astype(int)


def predict_ordered_model(X_train, y_train, X_test) -> np.ndarray:
    if not HAS_ORDERED:
        raise ImportError("statsmodels OrderedModel not available")
    model = OrderedModel(y_train, X_train, distr="logit")
    res = model.fit(method="bfgs", disp=False, maxiter=500)
    pred = res.model.predict(res.params, exog=X_test)
    if hasattr(pred, "argmax"):
        return pred.argmax(axis=1).astype(int)
    return np.asarray(pred, dtype=int).ravel()


def predict_mord_at(X_train, y_train, X_test) -> np.ndarray:
    if not HAS_MORD:
        raise ImportError("mord not available")
    clf = LogisticAT()
    clf.fit(X_train, y_train)
    return clf.predict(X_test).astype(int)


def cumulative_ge_cum(proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(Y>=k) for k=0..K-1 and P(Y>=j) for j=1..K-1 from reverse class cumsum.

    Reverse cumsum of a valid probability vector is already non-increasing in j,
    so isotonic minimum.accumulate is redundant (audit Issue 7).
    """
    ge = np.cumsum(proba[:, ::-1], axis=1)[:, ::-1]
    cum = ge[:, 1:]
    return ge, cum


def decode_cumulative(
    proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode ordinal stage from class probabilities.

    Returns (yhat, cum, ge) where cum[j] corresponds to P(Y >= j+1).
    """
    ge, cum = cumulative_ge_cum(proba)
    n_thresh = cum.shape[1]
    if thresholds is None:
        thr = np.full(n_thresh, 0.5)
    else:
        thr = np.asarray(thresholds, dtype=float).ravel()
        if thr.size != n_thresh:
            raise ValueError(f"Expected {n_thresh} thresholds, got {thr.size}")
    yhat = (cum >= thr.reshape(1, -1)).sum(axis=1).astype(int)
    return yhat, cum, ge


def decode_cumulative_legacy_buggy(proba: np.ndarray) -> np.ndarray:
    """Pre-v3.1 decoder (ks[0]) for before/after comparison only."""
    from sklearn.isotonic import IsotonicRegression

    n, k = proba.shape
    raw = np.stack([proba[:, j:].sum(axis=1) for j in range(1, k)], axis=1)
    cum = raw.copy()
    for i in range(n):
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
        x_idx = np.arange(k - 1)
        cum[i] = iso.fit_transform(x_idx, raw[i])
    pred = np.zeros(n, dtype=int)
    for i in range(n):
        ks = np.where(cum[i] >= 0.5)[0]
        pred[i] = int(ks[0] + 1) if len(ks) else 0
    return pred


def predict_xgb_cumulative(
    X_train,
    y_train,
    X_test,
    *,
    sample_weight=None,
    num_class: int = 5,
    thresholds: np.ndarray | None = None,
    model=None,
) -> tuple[np.ndarray, np.ndarray, object]:
    """multi:softprob + fixed cumulative decoding."""
    if model is None:
        model = build_xgb_classifier(num_class=num_class)
        model.fit(X_train, y_train, sample_weight=sample_weight)
    proba = model.predict_proba(X_test)
    pred, cum, _ = decode_cumulative(proba, thresholds=thresholds)
    return pred, cum, model


def predict_xgb_softmax(
    X_train,
    y_train,
    X_test,
    *,
    sample_weight=None,
    num_class: int = 5,
    model=None,
) -> tuple[np.ndarray, object]:
    if model is None:
        model = build_xgb_classifier(num_class=num_class)
        model.fit(X_train, y_train, sample_weight=sample_weight)
    return model.predict(X_test).astype(int), model


def predict_xgb_standard(X_train, y_train, X_test) -> np.ndarray:
    pred, _ = predict_xgb_softmax(X_train, y_train, X_test)
    return pred
