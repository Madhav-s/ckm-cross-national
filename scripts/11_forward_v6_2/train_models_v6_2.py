"""v6.2 model builders with early stopping and XGB regularization (Fix v6.2.3)."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from paths_v6_2 import NUM_CLASS
from seeds_v6_2 import load_seeds_v6_2

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

EARLY_STOPPING_ROUNDS = 20
N_ESTIMATORS = 200
LEARNING_RATE = 0.05
VAL_FRACTION = 0.10


def train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    *,
    test_size: float = VAL_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Stratified 90/10 split on training matrices (ordinal_model_seed)."""
    seeds = load_seeds_v6_2()
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx,
        test_size=test_size,
        random_state=seeds["ordinal_model_seed"],
        stratify=y,
    )
    sw_tr = sample_weight[tr] if sample_weight is not None else None
    sw_va = sample_weight[va] if sample_weight is not None else None
    return X[tr], X[va], y[tr], y[va], sw_tr, sw_va


def build_xgb_classifier(*, num_class: int = NUM_CLASS):
    if xgb is None:
        raise ImportError("xgboost required")
    seeds = load_seeds_v6_2()
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=5,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=seeds["ordinal_model_seed"],
        eval_metric="mlogloss",
    )


def build_lgb_classifier(*, num_class: int = NUM_CLASS):
    if lgb is None:
        raise ImportError("lightgbm not installed")
    seeds = load_seeds_v6_2()
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=num_class,
        boosting_type="gbdt",
        num_leaves=31,
        learning_rate=LEARNING_RATE,
        n_estimators=N_ESTIMATORS,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=5,
        random_state=seeds["ordinal_model_seed"],
        verbose=-1,
    )


def _lgb_callbacks():
    return [lgb.early_stopping(EARLY_STOPPING_ROUNDS), lgb.log_evaluation(period=-1)]


def fit_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    val_sample_weight: np.ndarray | None = None,
    num_class: int = NUM_CLASS,
):
    model = build_xgb_classifier(num_class=num_class)
    fit_kw: dict = {
        "eval_set": [(X_val, y_val)],
        "verbose": False,
    }
    if sample_weight is not None:
        fit_kw["sample_weight"] = sample_weight
    model.fit(X_tr, y_tr, **fit_kw)
    best_iter = getattr(model, "best_iteration", None)
    if best_iter is None and hasattr(model, "best_iteration_"):
        best_iter = model.best_iteration_
    return model, best_iter


def fit_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    val_sample_weight: np.ndarray | None = None,
    num_class: int = NUM_CLASS,
):
    model = build_lgb_classifier(num_class=num_class)
    fit_kw: dict = {
        "eval_set": [(X_val, y_val)],
        "callbacks": _lgb_callbacks(),
    }
    if sample_weight is not None:
        fit_kw["sample_weight"] = sample_weight
    model.fit(X_tr, y_tr, **fit_kw)
    best_iter = getattr(model, "best_iteration_", None)
    return model, best_iter


def boosting_rounds(model, *, default: int = N_ESTIMATORS) -> int:
    for attr in ("best_iteration_", "best_iteration"):
        val = getattr(model, attr, None)
        if val is not None:
            return int(val) + 1
    return default
