"""XGBoost ordinal trainer (v2 hyperparameters)."""

from __future__ import annotations

import numpy as np

from prep_features_v2 import FeaturePreparer  # noqa: E402
from seeds import load_forward_v2_seeds

try:
    import xgboost as xgb
except ImportError:
    xgb = None


def build_xgb_classifier(*, num_class: int = 5):
    if xgb is None:
        raise ImportError("xgboost required")
    seeds = load_forward_v2_seeds()
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_class,
        n_estimators=200,
        learning_rate=0.05,
        random_state=seeds["ordinal_model_seed"],
        eval_metric="mlogloss",
    )


def fit_predict_ordinal(
    sub,
    features: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    preparer=None,
    y_col: str = "ckm_stage",
    sample_weight: np.ndarray | None = None,
    num_class: int = 5,
):
    y = sub[y_col].astype(int).to_numpy()
    prep = preparer or FeaturePreparer(features)
    if preparer is None:
        prep.fit(sub.iloc[train_idx])
    X_train = prep.transform(sub.iloc[train_idx])
    X_test = prep.transform(sub.iloc[test_idx])
    sw = None
    if sample_weight is not None:
        sw = np.asarray(sample_weight)[train_idx]
    model = build_xgb_classifier(num_class=num_class)
    model.fit(X_train, y[train_idx], sample_weight=sw)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    return model, prep, pred, proba, y[train_idx], y[test_idx]
