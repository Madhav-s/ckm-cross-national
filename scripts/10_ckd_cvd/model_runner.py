"""Model fitting helpers for CKD/CVD extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import encode_categoricals, resolve_device
from phase4_runner import (
    _fit_sklearn_model,
    _predict,
    _weights,
    build_model,
    train_torch_model,
)
from prep_data import prep_xy_custom
from torch_models import (
    FTTransformer,
    TabularMLP,
    TorchTrainConfig,
    predict_proba_torch,
    train_torch_classifier,
)

TORCH_MODELS = {"neural_network_shallow", "neural_network_deep", "ft_transformer"}


def load_hp_map(hp_path: Path) -> dict[str, dict]:
    hp = pd.read_csv(hp_path)
    return {
        str(r["model"]): json.loads(r["best_params_json"])
        for _, r in hp[hp["weight_spec"] == "unweighted"].iterrows()
    }


def _balanced_torch_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).astype(int)
    n = len(y)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(int(n - y.sum()), 1)
    return np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg)).astype(float)


def fit_torch_probs(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    device_name: str | None,
    *,
    balanced: bool = False,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    # Explicit sample_weight (e.g. survey weights) takes priority over class-balancing.
    if sample_weight is not None:
        sw = sample_weight
    else:
        sw = _balanced_torch_weights(y_train) if balanced else None
    idx = np.arange(len(y_train))
    tr, va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_train)
    sw_tr = sw[tr] if sw is not None else None

    if model_name == "ft_transformer":
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_train[tr])
        Xva_s = scaler.transform(X_train[va])
        Xte_s = scaler.transform(X_test)
        Xfull_s = scaler.transform(X_train)
        model = FTTransformer(n_features=X_train.shape[1])
        cfg = TorchTrainConfig(hidden_layers=[], max_epochs=100, patience=10)
        model = train_torch_classifier(
            Xtr_s, y_train[tr], Xva_s, y_train[va], model=model, cfg=cfg,
            seed=seed, sample_weight=sw_tr, device_name=device_name,
        )
        return (
            predict_proba_torch(model, Xfull_s, device_name=device_name),
            predict_proba_torch(model, Xte_s, device_name=device_name),
        )

    if model_name == "neural_network_shallow":
        hidden = [16]
        train_preds, test_preds = [], []
        for s in [seed + i for i in range(5)]:
            scaler = StandardScaler()
            Xtr_s = scaler.fit_transform(X_train[tr])
            Xva_s = scaler.transform(X_train[va])
            Xte_s = scaler.transform(X_test)
            Xfull_s = scaler.transform(X_train)
            model = TabularMLP(X_train.shape[1], hidden, dropout=0.4)
            cfg = TorchTrainConfig(hidden_layers=hidden)
            model = train_torch_classifier(
                Xtr_s, y_train[tr], Xva_s, y_train[va], model=model, cfg=cfg,
                seed=s, sample_weight=sw_tr, device_name=device_name,
            )
            train_preds.append(predict_proba_torch(model, Xfull_s, device_name=device_name))
            test_preds.append(predict_proba_torch(model, Xte_s, device_name=device_name))
        return np.mean(train_preds, axis=0), np.mean(test_preds, axis=0)

    hidden = [128, 64, 32]
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train[tr])
    Xva_s = scaler.transform(X_train[va])
    Xte_s = scaler.transform(X_test)
    Xfull_s = scaler.transform(X_train)
    model = TabularMLP(X_train.shape[1], hidden, dropout=0.4)
    cfg = TorchTrainConfig(hidden_layers=hidden)
    model = train_torch_classifier(
        Xtr_s, y_train[tr], Xva_s, y_train[va], model=model, cfg=cfg,
        seed=seed, sample_weight=sw_tr, device_name=device_name,
    )
    return (
        predict_proba_torch(model, Xfull_s, device_name=device_name),
        predict_proba_torch(model, Xte_s, device_name=device_name),
    )


def fit_model_probs(
    cfg,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y: np.ndarray,
    features: list[str],
    model_name: str,
    params: dict,
    *,
    seed: int,
    use_gpu: bool,
    device_name: str | None,
    weighted: bool,
    balanced_torch: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train_df, y_train, imputer = prep_xy_custom(
        df, train_idx, y[train_idx], features
    )
    X_test_df, y_test, _ = prep_xy_custom(
        df, test_idx, y[test_idx], features, imputer
    )
    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)
    sw_train = _weights(cfg, df, train_idx, weighted=weighted)

    if model_name in TORCH_MODELS:
        p_train, p_test = fit_torch_probs(
            model_name, X_train, y_train, X_test, seed, device_name,
            balanced=balanced_torch,
            sample_weight=sw_train,  # survey weights when weighted=True, else None
        )
        return y_train, p_train, y_test, p_test

    model = build_model(model_name, params, seed, weighted=weighted, use_gpu=use_gpu)
    fitted, platt = _fit_sklearn_model(
        model_name, model, X_train, y_train, sw_train, seed,
        params=params, weighted=weighted, use_gpu=use_gpu,
    )
    return (
        y_train,
        _predict(fitted, platt, X_train),
        y_test,
        _predict(fitted, platt, X_test),
    )


def fit_logreg_transport(
    source_df: pd.DataFrame,
    source_train_idx: np.ndarray,
    target_df: pd.DataFrame,
    target_test_idx: np.ndarray,
    y_source: np.ndarray,
    features: list[str],
    C: float,
    seed: int,
    *,
    weighted: bool,
    cfg_source,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    X_train_df, _, imputer = prep_xy_custom(
        source_df, source_train_idx, y_source[source_train_idx], features
    )
    sub = encode_categoricals(
        target_df.iloc[target_test_idx][features].copy()
    )
    if len(y_source) != len(target_df):
        raise ValueError(
            f"y_source length ({len(y_source)}) does not match target_df length "
            f"({len(target_df)}). Pass the correct target outcome array as y_source "
            "or use a separate y_target argument."
        )
    y_test = y_source[target_test_idx]
    X_test = imputer.transform(sub).to_numpy(dtype=float)
    X_train = X_train_df.to_numpy(dtype=float)
    sw = _weights(cfg_source, source_df, source_train_idx, weighted=weighted)
    lr = LogisticRegression(
        penalty="l2", C=C, solver="lbfgs", max_iter=5000,
        class_weight="balanced", random_state=seed,
    )
    lr.fit(X_train, y_source[source_train_idx], sample_weight=sw)
    return (
        y_source[source_train_idx],
        lr.predict_proba(X_train)[:, 1],
        y_test,
        lr.predict_proba(X_test)[:, 1],
    )
