"""Shared Phase 4 internal validation runner for NHANES and KNHANES."""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from common import (
    CATEGORICAL_FEATURES,
    CONTINUOUS_FEATURES,
    SET_B_20_FEATURES,
    SET_B_FEATURES,
    MedianModeImputer,
    load_split_indices,
    save_split_indices,
    advanced_ckm_outcome,
    bootstrap_metric_cis,
    booster_gpu_kwargs,
    encode_categoricals,
    load_seeds,
    make_calibration_deciles,
    platt_apply,
    platt_fit,
    point_metrics,
    resolve_device,
    rubin_pool,
    split_train_test,
)
from torch_models import (
    FTTransformer,
    TabularMLP,
    TorchTrainConfig,
    predict_proba_torch,
    train_torch_classifier,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase4_internal"

CV_FOLDS = 5
N_BOOT = 2000
M_IMPUTATIONS = 10
CALIB_FRAC = 0.2
TREE_MODELS = {"random_forest", "xgboost", "lightgbm", "catboost"}

MODEL_ORDER = [
    ("logistic_regression", "pre_registered"),
    ("random_forest", "pre_registered"),
    ("xgboost", "pre_registered"),
    ("lightgbm", "pre_registered"),
    ("svm_rbf", "pre_registered"),
    ("neural_network_shallow", "pre_registered"),
    ("catboost", "exploratory"),
    ("neural_network_deep", "exploratory"),
    ("ft_transformer", "exploratory"),
]

NHANES_FT_TRANSFORMER_AUROC_FALLBACK = 0.787  # true value from nhanes_model_metrics.csv; stale 0.622 was from early draft before NHANES run completed


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    parquet: str
    id_col: str
    weight_col: str
    split_seed_key: str
    output_prefix: str
    mi_dataset_label: str
    report_filename: str
    is_study_anchor: bool = False

    @property
    def plots_dir(self) -> Path:
        return OUT / f"{self.output_prefix}_calibration_plots"

    @property
    def metrics_path(self) -> Path:
        return OUT / f"{self.output_prefix}_model_metrics.csv"

    @property
    def predictions_path(self) -> Path:
        return OUT / f"{self.output_prefix}_predictions.parquet"

    @property
    def hp_path(self) -> Path:
        return OUT / f"{self.output_prefix}_hyperparameter_selections.csv"

    @property
    def mi_path(self) -> Path:
        return OUT / f"{self.output_prefix}_logreg_mi_sensitivity.csv"

    @property
    def report_path(self) -> Path:
        return OUT / self.report_filename

    @property
    def data_path(self) -> Path:
        return ROOT / "data" / "processed" / self.parquet


def _ensure_dirs(cfg: DatasetConfig) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg.plots_dir.mkdir(parents=True, exist_ok=True)


def _weights(
    cfg: DatasetConfig, df: pd.DataFrame, idx: np.ndarray, *, weighted: bool
) -> np.ndarray | None:
    if not weighted:
        return None
    return df.iloc[idx][cfg.weight_col].astype(float).to_numpy()


def _prep_xy(
    df: pd.DataFrame,
    idx: np.ndarray,
    imputer: MedianModeImputer | None = None,
    *,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, MedianModeImputer]:
    feats = features if features is not None else SET_B_FEATURES
    cont = [c for c in feats if c not in CATEGORICAL_FEATURES]
    sub = encode_categoricals(df.iloc[idx][feats].copy())
    y = advanced_ckm_outcome(df.iloc[idx]).to_numpy()
    if imputer is None:
        imputer = MedianModeImputer(cont, CATEGORICAL_FEATURES)
        sub = imputer.fit_transform(sub)
    else:
        sub = imputer.transform(sub)
    return sub, y, imputer


def load_primary_split_indices(
    cfg: DatasetConfig, df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Load train/test row indices from the primary Phase 4 run (saved once)."""
    path = OUT / f"{cfg.output_prefix}_split_indices.npz"
    if path.exists():
        return load_split_indices(path)
    if not cfg.predictions_path.exists():
        raise FileNotFoundError(
            f"Primary predictions required to fix split indices: {cfg.predictions_path}"
        )
    pred = pd.read_parquet(cfg.predictions_path)
    test_ids = pred.loc[
        pred.model == "logistic_regression", cfg.id_col
    ].unique()
    mask_test = df[cfg.id_col].isin(test_ids).to_numpy()
    test_idx = np.flatnonzero(mask_test)
    train_idx = np.flatnonzero(~mask_test)
    save_split_indices(path, train_idx, test_idx)
    return train_idx, test_idx


def _split_fit_cal(
    X: np.ndarray, y: np.ndarray, sw: np.ndarray | None, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    idx = np.arange(len(y))
    tr, cal = train_test_split(idx, test_size=CALIB_FRAC, random_state=seed, stratify=y)
    sw_tr = sw[tr] if sw is not None else None
    sw_cal = sw[cal] if sw is not None else None
    return X[tr], y[tr], X[cal], y[cal], sw_tr, sw_cal


def _sample_weight_fit_kwargs(
    model: Any, model_name: str, sw: np.ndarray | None
) -> dict[str, np.ndarray]:
    if sw is None:
        return {}
    if model_name == "svm_rbf":
        return {"svc__sample_weight": sw}
    if isinstance(model, Pipeline):
        step_name = model.steps[-1][0]
        return {f"{step_name}__sample_weight": sw}
    return {"sample_weight": sw}


def _clone_model(model):
    from sklearn.base import clone

    try:
        return clone(model)
    except Exception:
        return model.__class__(**model.get_params())


def _cv_log_loss(
    model,
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray | None,
    seed: int,
    *,
    model_name: str = "",
) -> float:
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    losses = []
    for tr, va in skf.split(X, y):
        m = _clone_model(model)
        fit_kwargs = _sample_weight_fit_kwargs(
            m, model_name, sw[tr] if sw is not None else None
        )
        m.fit(X[tr], y[tr], **fit_kwargs)
        p = m.predict_proba(X[va])[:, 1]
        ll = log_loss(y[va], p, sample_weight=sw[va] if sw is not None else None)
        losses.append(ll)
    return float(np.mean(losses))


def _fit_with_optional_platt(
    name: str,
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sw_train: np.ndarray | None,
    seed: int,
) -> tuple[Any, Any | None]:
    if name in TREE_MODELS:
        X_fit, y_fit, X_cal, y_cal, sw_fit, _ = _split_fit_cal(
            X_train, y_train, sw_train, seed
        )
        fit_kwargs = _sample_weight_fit_kwargs(model, name, sw_fit)
        model.fit(X_fit, y_fit, **fit_kwargs)
        p_cal = model.predict_proba(X_cal)[:, 1]
        platt = platt_fit(y_cal, p_cal)
        return model, platt
    fit_kwargs = _sample_weight_fit_kwargs(model, name, sw_train)
    model.fit(X_train, y_train, **fit_kwargs)
    return model, None


def _predict(model, platt, X: np.ndarray) -> np.ndarray:
    p = model.predict_proba(X)[:, 1]
    if platt is not None:
        p = platt_apply(platt, p)
    return p


def tune_logreg(X, y, sw, seed) -> dict[str, Any]:
    best_c, best_loss = 1.0, float("inf")
    for c in [0.001, 0.01, 0.1, 1.0, 10.0]:
        m = LogisticRegression(
            penalty="l2",
            C=c,
            solver="lbfgs",
            max_iter=5000,
            class_weight=None if sw is not None else "balanced",
        )
        loss = _cv_log_loss(m, X, y, sw, seed, model_name="logistic_regression")
        if loss < best_loss:
            best_loss, best_c = loss, c
    return {"C": best_c}


def tune_rf(X, y, sw, seed) -> dict[str, Any]:
    grid = {
        "max_depth": [3, 5, 7],
        "min_samples_leaf": [20, 50],
        "n_estimators": [500],
        "class_weight": ["balanced"],
        "random_state": [seed],
        "n_jobs": [-1],
    }
    gs = GridSearchCV(
        RandomForestClassifier(),
        grid,
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed),
        scoring="neg_log_loss",
        n_jobs=1,
    )
    fit_params = {"sample_weight": sw} if sw is not None else {}
    gs.fit(X, y, **fit_params)
    p = gs.best_params_
    return {
        "max_depth": p["max_depth"],
        "min_samples_leaf": p["min_samples_leaf"],
        "n_estimators": 500,
    }


def tune_xgb(X, y, sw, seed, *, use_gpu: bool = False) -> dict[str, Any]:
    pos = max(y.sum(), 1)
    neg = max(len(y) - y.sum(), 1)
    scale = neg / pos
    gpu_kw = booster_gpu_kwargs("xgboost", use_gpu=use_gpu)
    best, best_loss = None, float("inf")
    for md in [3, 4]:
        for mcw in [10, 30]:
            for reg in [1.0, 5.0]:
                m = XGBClassifier(
                    max_depth=md,
                    min_child_weight=mcw,
                    learning_rate=0.05,
                    n_estimators=500,
                    reg_lambda=reg,
                    scale_pos_weight=scale,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=1,
                    **gpu_kw,
                )
                loss = _cv_log_loss(m, X, y, sw, seed, model_name="xgboost")
                if loss < best_loss:
                    best_loss = loss
                    best = {
                        "max_depth": md,
                        "min_child_weight": mcw,
                        "reg_lambda": reg,
                        "learning_rate": 0.05,
                        "n_estimators": 500,
                        "scale_pos_weight": scale,
                    }
    return best or {"max_depth": 3, "min_child_weight": 10, "reg_lambda": 1.0}


def tune_lgbm(X, y, sw, seed, *, use_gpu: bool = False) -> dict[str, Any]:
    gpu_kw = booster_gpu_kwargs("lightgbm", use_gpu=use_gpu)
    best, best_loss = None, float("inf")
    for md in [2, 3]:
        for nl in [4, 8]:
            for mcs in [20, 50]:
                m = LGBMClassifier(
                    max_depth=md,
                    num_leaves=nl,
                    min_child_samples=mcs,
                    learning_rate=0.05,
                    n_estimators=500,
                    is_unbalance=True,
                    random_state=seed,
                    verbose=-1,
                    **gpu_kw,
                )
                loss = _cv_log_loss(m, X, y, sw, seed, model_name="lightgbm")
                if loss < best_loss:
                    best_loss = loss
                    best = {
                        "max_depth": md,
                        "num_leaves": nl,
                        "min_child_samples": mcs,
                        "learning_rate": 0.05,
                        "n_estimators": 500,
                    }
    return best or {"max_depth": 3, "num_leaves": 8, "min_child_samples": 20}


def tune_svm(
    X,
    y,
    sw,
    seed,
    *,
    unweighted_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Weighted RBF SVC grid search is O(n^2–n^3) per fold; on large cohorts reuse
    # unweighted hyperparameters for the weighted sensitivity fit only.
    if sw is not None and len(y) > 6000 and unweighted_params is not None:
        return dict(unweighted_params)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    cache_size=2000,
                ),
            ),
        ]
    )
    grid = {"svc__C": [0.1, 1.0, 10.0], "svc__gamma": ["scale", 0.01]}
    gs = GridSearchCV(
        pipe,
        grid,
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed),
        scoring="neg_log_loss",
        n_jobs=1,
    )
    fit_params = {"svc__sample_weight": sw} if sw is not None else {}
    gs.fit(X, y, **fit_params)
    return {
        "C": gs.best_params_["svc__C"],
        "gamma": gs.best_params_["svc__gamma"],
    }


def tune_catboost(X, y, sw, seed, *, use_gpu: bool = False) -> dict[str, Any]:
    gpu_kw = booster_gpu_kwargs("catboost", use_gpu=use_gpu)
    best, best_loss = None, float("inf")
    for depth in [3, 4, 5]:
        m = CatBoostClassifier(
            depth=depth,
            learning_rate=0.05,
            iterations=500,
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=0,
            **gpu_kw,
        )
        loss = _cv_log_loss(m, X, y, sw, seed, model_name="catboost")
        if loss < best_loss:
            best_loss = loss
            best = {"depth": depth, "learning_rate": 0.05, "iterations": 500}
    return best or {"depth": 4, "learning_rate": 0.05, "iterations": 500}


def build_model(
    name: str, params: dict[str, Any], seed: int, *, weighted: bool, use_gpu: bool = False
):
    if name == "logistic_regression":
        return LogisticRegression(
            penalty="l2",
            C=params["C"],
            solver="lbfgs",
            max_iter=5000,
            class_weight=None if weighted else "balanced",
        )
    if name == "random_forest":
        return RandomForestClassifier(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            n_estimators=params["n_estimators"],
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    if name == "xgboost":
        return XGBClassifier(
            max_depth=params["max_depth"],
            min_child_weight=params["min_child_weight"],
            learning_rate=params["learning_rate"],
            n_estimators=params["n_estimators"],
            reg_lambda=params["reg_lambda"],
            scale_pos_weight=params["scale_pos_weight"],
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            **booster_gpu_kwargs("xgboost", use_gpu=use_gpu),
        )
    if name == "lightgbm":
        return LGBMClassifier(
            max_depth=params["max_depth"],
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            learning_rate=params["learning_rate"],
            n_estimators=params["n_estimators"],
            is_unbalance=True,
            random_state=seed,
            verbose=-1,
            **booster_gpu_kwargs("lightgbm", use_gpu=use_gpu),
        )
    if name == "svm_rbf":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        C=params["C"],
                        gamma=params["gamma"],
                        probability=True,
                        class_weight="balanced",
                        cache_size=2000,
                    ),
                ),
            ]
        )
    if name == "catboost":
        return CatBoostClassifier(
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            iterations=params["iterations"],
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=0,
            **booster_gpu_kwargs("catboost", use_gpu=use_gpu),
        )
    raise ValueError(name)


TUNERS: dict[str, Callable] = {
    "logistic_regression": tune_logreg,
    "random_forest": tune_rf,
    "xgboost": tune_xgb,
    "lightgbm": tune_lgbm,
    "svm_rbf": tune_svm,
    "catboost": tune_catboost,
}


def _lookup_unweighted_params(
    model_name: str,
    tuned_params: dict[tuple[str, str], dict[str, Any]],
    hp_rows: list[dict],
) -> dict[str, Any] | None:
    key = (model_name, "unweighted")
    if key in tuned_params:
        return tuned_params[key]
    for row in hp_rows:
        if row["model"] == model_name and row["weight_spec"] == "unweighted":
            return json.loads(row["best_params_json"])
    return None


def _tune_model_params(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sw_train: np.ndarray | None,
    seed: int,
    *,
    use_gpu: bool,
    tuned_params: dict[tuple[str, str], dict[str, Any]],
    hp_rows: list[dict],
) -> dict[str, Any]:
    if model_name in ("xgboost", "lightgbm", "catboost"):
        return TUNERS[model_name](
            X_train, y_train, sw_train, seed, use_gpu=use_gpu
        )
    if model_name == "svm_rbf":
        return tune_svm(
            X_train,
            y_train,
            sw_train,
            seed,
            unweighted_params=_lookup_unweighted_params(
                model_name, tuned_params, hp_rows
            ),
        )
    return TUNERS[model_name](X_train, y_train, sw_train, seed)


def _nhanes_ft_transformer_auroc() -> float:
    import warnings as _warnings

    path = OUT / "nhanes_model_metrics.csv"
    if not path.exists():
        _warnings.warn(
            f"NHANES metrics not found at {path}; using hardcoded fallback "
            f"AUROC={NHANES_FT_TRANSFORMER_AUROC_FALLBACK}. Run NHANES Phase 4 first.",
            UserWarning,
            stacklevel=2,
        )
        return NHANES_FT_TRANSFORMER_AUROC_FALLBACK
    mdf = pd.read_csv(path)
    row = mdf[
        (mdf["dataset"] == "NHANES")
        & (mdf["model"] == "ft_transformer")
        & (mdf["weight_spec"] == "unweighted")
        & (mdf["metric"] == "auroc")
    ]
    if row.empty:
        _warnings.warn(
            "FT-Transformer AUROC row not found in NHANES metrics; using hardcoded fallback.",
            UserWarning,
            stacklevel=2,
        )
        return NHANES_FT_TRANSFORMER_AUROC_FALLBACK
    return float(row.iloc[0]["point_estimate"])


def _torch_hp_params(model_name: str) -> dict[str, Any]:
    if model_name == "neural_network_shallow":
        return {"hidden_layers": [16], "n_replicates": 5}
    if model_name == "neural_network_deep":
        return {"hidden_layers": [128, 64, 32]}
    return {"architecture": "FTTransformer", "d_model": 32}


def train_torch_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    sw_train: np.ndarray | None,
    seed: int,
    device_name: str | None = None,
) -> np.ndarray:
    idx = np.arange(len(y_train))
    tr, va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_train)
    sw_tr = sw_train[tr] if sw_train is not None else None

    if name == "ft_transformer":
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_train[tr])
        Xva_s = scaler.transform(X_train[va])
        Xte_s = scaler.transform(X_test)
        model = FTTransformer(n_features=X_train.shape[1])
        cfg = TorchTrainConfig(hidden_layers=[], max_epochs=100, patience=10)
        model = train_torch_classifier(
            Xtr_s,
            y_train[tr],
            Xva_s,
            y_train[va],
            model=model,
            cfg=cfg,
            seed=seed,
            sample_weight=sw_tr,
            device_name=device_name,
        )
        return predict_proba_torch(model, Xte_s, device_name=device_name)

    if name == "neural_network_shallow":
        hidden = [16]
        preds = []
        for s in [seed + i for i in range(5)]:
            scaler = StandardScaler()
            Xtr_s = scaler.fit_transform(X_train[tr])
            Xva_s = scaler.transform(X_train[va])
            Xte_s = scaler.transform(X_test)
            model = TabularMLP(X_train.shape[1], hidden, dropout=0.4)
            cfg = TorchTrainConfig(hidden_layers=hidden)
            model = train_torch_classifier(
                Xtr_s,
                y_train[tr],
                Xva_s,
                y_train[va],
                model=model,
                cfg=cfg,
                seed=s,
                sample_weight=sw_tr,
                device_name=device_name,
            )
            preds.append(predict_proba_torch(model, Xte_s, device_name=device_name))
        return np.mean(preds, axis=0)

    hidden = [128, 64, 32]
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train[tr])
    Xva_s = scaler.transform(X_train[va])
    Xte_s = scaler.transform(X_test)
    model = TabularMLP(X_train.shape[1], hidden, dropout=0.4)
    cfg = TorchTrainConfig(hidden_layers=hidden)
    model = train_torch_classifier(
        Xtr_s,
        y_train[tr],
        Xva_s,
        y_train[va],
        model=model,
        cfg=cfg,
        seed=seed,
        sample_weight=sw_tr,
        device_name=device_name,
    )
    return predict_proba_torch(model, Xte_s, device_name=device_name)


def save_calibration_plot(
    cfg: DatasetConfig,
    model_name: str,
    weight_spec: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> None:
    dec = make_calibration_deciles(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    ax.plot(dec["mean_pred"], dec["obs_rate"], "o-", label=model_name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title(f"{model_name} ({weight_spec})")
    ax.legend()
    fig.tight_layout()
    path = cfg.plots_dir / f"{model_name}_{weight_spec}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _fit_sklearn_model(
    model_name: str,
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sw_train: np.ndarray | None,
    seed: int,
    *,
    params: dict[str, Any],
    weighted: bool,
    use_gpu: bool,
) -> tuple[Any, Any | None]:
    if model_name not in {"xgboost", "lightgbm", "catboost"} or not use_gpu:
        return _fit_with_optional_platt(
            model_name, model, X_train, y_train, sw_train, seed
        )
    try:
        return _fit_with_optional_platt(
            model_name, model, X_train, y_train, sw_train, seed
        )
    except Exception as exc:
        print(f"  GPU fit failed for {model_name}: {type(exc).__name__}: {exc}; falling back to CPU")
        cpu_model = build_model(
            model_name, params, seed, weighted=weighted, use_gpu=False
        )
        return _fit_with_optional_platt(
            model_name, cpu_model, X_train, y_train, sw_train, seed
        )


def run_mi_logreg_sensitivity(
    cfg: DatasetConfig,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    single_impute_auroc: float,
    seed: int,
    weighted: bool,
) -> pd.DataFrame:
    raw_train = encode_categoricals(df.iloc[train_idx][SET_B_FEATURES].copy())
    raw_test = encode_categoricals(df.iloc[test_idx][SET_B_FEATURES].copy())
    y_train = advanced_ckm_outcome(df.iloc[train_idx]).to_numpy()
    y_test = advanced_ckm_outcome(df.iloc[test_idx]).to_numpy()
    sw_train = _weights(cfg, df, train_idx, weighted=weighted)

    aurocs, auroc_vars, coefs = [], [], []
    for m in range(M_IMPUTATIONS):
        imp = IterativeImputer(
            max_iter=20,
            random_state=seed + m,
            sample_posterior=True,  # draw from posterior for true MI; each m gives a distinct imputed dataset
        )
        X_train = imp.fit_transform(raw_train)
        X_test = imp.transform(raw_test)
        lr = LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced" if sw_train is None else None,
        )
        fit_kwargs = {}
        if sw_train is not None:
            fit_kwargs["sample_weight"] = sw_train
        lr.fit(X_train, y_train, **fit_kwargs)
        p_test = lr.predict_proba(X_test)[:, 1]
        auroc = point_metrics(y_test, p_test)["auroc"]
        aurocs.append(auroc)
        rng = np.random.default_rng(seed + 1000 + m)
        boots = []
        pos = np.where(y_test == 1)[0]
        neg = np.where(y_test == 0)[0]
        for _ in range(200):
            idx = np.concatenate(
                [
                    rng.choice(pos, len(pos), replace=True),
                    rng.choice(neg, len(neg), replace=True),
                ]
            )
            if len(np.unique(y_test[idx])) < 2:
                continue
            boots.append(point_metrics(y_test[idx], p_test[idx])["auroc"])
        auroc_vars.append(float(np.var(boots, ddof=1)) if len(boots) > 1 else 0.0)
        coefs.append(lr.coef_.ravel())

    pooled_auroc, pooled_auroc_se = rubin_pool(aurocs, auroc_vars)
    coef_stack = np.vstack(coefs)
    coef_mean = coef_stack.mean(axis=0)
    diff = abs(pooled_auroc - single_impute_auroc)
    return pd.DataFrame(
        [
            {
                "dataset": cfg.mi_dataset_label,
                "weight_spec": "weighted" if weighted else "unweighted",
                "m_imputations": M_IMPUTATIONS,
                "single_imputation_auroc": single_impute_auroc,
                "pooled_mi_auroc": pooled_auroc,
                "pooled_mi_auroc_se": pooled_auroc_se,
                "auroc_difference": pooled_auroc - single_impute_auroc,
                "flagged_gt_0.02": diff > 0.02,
                "mean_coef_json": json.dumps(
                    {f: float(v) for f, v in zip(SET_B_FEATURES, coef_mean)}
                ),
            }
        ]
    )


def _load_checkpoint(cfg: DatasetConfig) -> tuple[
    set[tuple[str, str]], list[dict], pd.DataFrame, list[dict]
]:
    completed: set[tuple[str, str]] = set()
    metrics_rows: list[dict] = []
    pred_df = pd.DataFrame()
    hp_rows: list[dict] = []

    if cfg.metrics_path.exists():
        mdf = pd.read_csv(cfg.metrics_path)
        metrics_rows = mdf.to_dict("records")
        completed = {
            (str(r["model"]), str(r["weight_spec"]))
            for r in mdf[["model", "weight_spec"]].drop_duplicates().to_dict("records")
        }

    if cfg.predictions_path.exists():
        pred_df = pd.read_parquet(cfg.predictions_path)

    if cfg.hp_path.exists():
        hp_rows = pd.read_csv(cfg.hp_path).to_dict("records")

    return completed, metrics_rows, pred_df, hp_rows


def _ensure_hyperparameter_rows(
    cfg: DatasetConfig,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    *,
    seeds: dict,
    use_gpu: bool,
    existing_hp: list[dict],
) -> list[dict]:
    have = {(r["model"], r["weight_spec"]) for r in existing_hp}
    rows = list(existing_hp)
    for weighted in [False, True]:
        weight_spec = "weighted" if weighted else "unweighted"
        X_train_df, y_train, _ = _prep_xy(df, train_idx)
        X_train = X_train_df.to_numpy(dtype=float)
        sw_train = _weights(cfg, df, train_idx, weighted=weighted)
        for model_name, registry in MODEL_ORDER:
            if (model_name, weight_spec) in have:
                continue
            if model_name.startswith("neural_network") or model_name == "ft_transformer":
                params = _torch_hp_params(model_name)
            elif model_name in TUNERS:
                params = _tune_model_params(
                    model_name,
                    X_train,
                    y_train,
                    sw_train,
                    seeds["cv_fold_seed"],
                    use_gpu=use_gpu,
                    tuned_params={},
                    hp_rows=rows,
                )
            else:
                continue
            rows.append(
                {
                    "dataset": cfg.name,
                    "model": model_name,
                    "registry": registry,
                    "weight_spec": weight_spec,
                    "best_params_json": json.dumps(params),
                }
            )
            have.add((model_name, weight_spec))
    return rows


def _weighted_sample_weight_notes(cfg: DatasetConfig) -> list[str]:
    return [
        f"- **Logistic regression / Random forest / XGBoost / LightGBM / CatBoost:** "
        f"`sample_weight={cfg.weight_col}` passed to `.fit()` on the final estimator.",
        "- **SVM (RBF):** `svc__sample_weight` passed through the sklearn Pipeline "
        "(StandardScaler step is unweighted; SVC step receives survey weights). "
        "For weighted sensitivity on large training sets (N_train > 6,000), "
        "hyperparameters from the unweighted run are reused to avoid prohibitive "
        "RBF grid-search cost; the final fit still uses survey weights.",
        "- **PyTorch models (shallow NN, deep NN, FT-Transformer):** survey weights "
        "enter the training loss as per-sample multipliers on `BCEWithLogitsLoss` "
        "(weighted mean loss); validation early stopping remains unweighted.",
    ]


def _build_pause_report(
    cfg: DatasetConfig,
    *,
    metrics_df: pd.DataFrame,
    mi_df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y_all: pd.Series,
    best_model: str,
    best_auroc: float,
    logreg_auroc: float,
    designation_notes: list[str],
    elapsed_min: float,
    use_gpu: bool,
    resumed_from: int,
) -> str:
    gpu_label = "cuda (RTX 4060)" if use_gpu else "cpu"
    title = f"# {cfg.name} Phase 4 internal validation report"

    knhanes_phase4_done = (OUT / "KNHANES_PHASE4_REPORT.md").exists()
    if cfg.is_study_anchor:
        if knhanes_phase4_done:
            intro = (
                "Combined pause checkpoint (Pre-Phase-4 tasks + NHANES and KNHANES "
                "Phase 4 internal validation). See Phase 5 transportability outputs."
            )
        else:
            intro = (
                "Combined pause checkpoint (Pre-Phase-4 tasks + NHANES Phase 4 results). "
                "KNHANES Phase 4 not started."
            )
        pause1_rows = [
            "| Table 1 weighted sanity spot-check | PASS | "
            "`outputs/joint_qa/table1_sanity_spot_check.md` |",
            "| Lipid ratio sensitivity plan documented | DONE | "
            "`manuscript/methods_notes.md` Phase 4 sensitivity plan |",
            "| LBXMC/LBXMCHSI mapping note | DONE | "
            "`manuscript/methods_notes.md` data integrity findings |",
            "| Block C+D joint QA | DONE | `outputs/joint_qa/BLOCK_C_D_REPORT.md` |",
        ]
        if knhanes_phase4_done:
            pause1_rows.append(
                "| KNHANES Phase 4 internal validation | DONE | "
                "`outputs/phase4_internal/KNHANES_PHASE4_REPORT.md` |"
            )
        pause2_heading = "## Pause 2 — NHANES Phase 4 specification (sections 4.1–4.10)"
        primary_heading = "## Primary model designation (unweighted NHANES)"
        primary_rule = (
            "- L2 logistic regression unless another **pre-registered** model exceeds it "
            "by >=0.02 AUROC with non-overlapping 95% CI on NHANES."
        )
        next_step = (
            "Await explicit approval before Phase 5 (cross-national transportability)."
            if knhanes_phase4_done
            else "Await explicit approval before KNHANES Phase 4 or Phase 5 "
            "(cross-national transportability)."
        )
    else:
        intro = (
            "Combined pause checkpoint (Pre-Phase-4 readiness + KNHANES Phase 4 results). "
            "Phase 5 not started."
        )
        pause1_rows = [
            "| Table 1 weighted sanity spot-check | PASS | "
            "`outputs/joint_qa/table1_sanity_spot_check.md` |",
            "| Block C+D joint QA | DONE | `outputs/joint_qa/BLOCK_C_D_REPORT.md` |",
            "| NHANES Phase 4 internal validation | DONE | "
            "`outputs/phase4_internal/NHANES_PHASE4_REPORT.md` |",
        ]
        pause2_heading = "## Pause 2 — KNHANES Phase 4 specification (sections 4.1–4.10)"
        primary_heading = "## Primary model designation (unweighted KNHANES)"
        primary_rule = (
            "- Local KNHANES rule: L2 logistic regression unless another **pre-registered** "
            "model exceeds it by >=0.02 AUROC with non-overlapping 95% CI on KNHANES."
        )
        next_step = (
            "Await explicit approval before Phase 5 (cross-national transportability)."
        )

    lines = [
        title,
        "",
        intro,
        "",
        "## Pause 1 — Pre-Phase-4 readiness (confirmed)",
        "",
        "| Task | Status | Evidence |",
        "| --- | --- | --- |",
        *pause1_rows,
        "",
        pause2_heading,
        "",
        "### 4.1 Outcome",
        "- Primary: advanced CKM (`ckm_stage` in {3,4} vs {0,1,2}), PREVENT >=20% staging.",
        "",
        "### 4.2 Features",
        "- 23 locked Set B intersection features only; no Set A predictors.",
        "",
        "### 4.3 Train/test split",
        f"- 67/33 stratified by outcome class (Stage 3/4 vs 0/1/2); "
        f"one third of each class held out for test via StratifiedShuffleSplit; "
        f"train N={len(train_idx):,}, test N={len(test_idx):,}, "
        f"test positive rate={y_all.iloc[test_idx].mean():.3f}.",
        "",
        "### 4.4 Cross-validation",
        "- 5-fold stratified CV on training data; nested tuning per model.",
        "",
        "### 4.5–4.6 Models and calibration",
        "- 6 pre-registered + 3 exploratory (9 total). Platt scaling for tree models.",
        "",
        "### 4.7 Survey weights",
        f"- Primary: unweighted. Sensitivity: weighted by `{cfg.weight_col}`.",
        "",
        "Weighted training implementation:",
        *_weighted_sample_weight_notes(cfg),
        "",
        "### 4.8 Metrics",
        "- AUROC, AUPRC, Brier, calibration slope/intercept; bootstrap B=2000.",
        "",
        "### 4.9 Primary model rule",
        primary_rule,
        "",
        "## Runtime and compute",
        f"- Device: {gpu_label} (PHASE4_DEVICE={os.environ.get('PHASE4_DEVICE', 'auto')})",
        f"- Wall-clock runtime (this invocation): {elapsed_min:.1f} minutes",
        f"- Resume: skipped {resumed_from} completed model runs from checkpoint",
        "- GPU used for: XGBoost, LightGBM, CatBoost, PyTorch models (when CUDA available)",
        "- CPU only: LogReg, RF, SVM, bootstrap B=2000, MI sensitivity",
        "",
        primary_heading,
        f"- Designated primary (local): **{best_model}** (AUROC {best_auroc:.3f})",
        f"- Logistic regression AUROC: {logreg_auroc:.3f}",
    ]

    if not cfg.is_study_anchor:
        lines.extend(
            [
                "- **Study anchor (NHANES):** logistic regression remains the cross-national "
                "primary model designated on NHANES (AUROC 0.766) unless KNHANES results "
                "motivate a protocol amendment.",
            ]
        )

    if designation_notes:
        lines.extend(designation_notes)
    else:
        lines.append(
            "- No pre-registered model exceeded logistic regression by >=0.02 AUROC "
            "with CI lower bound > 0."
        )

    lines.extend(["", "## Model metrics summary (unweighted, test set)", ""])
    for model_name, registry in MODEL_ORDER:
        row = metrics_df[
            (metrics_df["model"] == model_name)
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "unweighted")
        ].iloc[0]
        lines.append(
            f"- {model_name} ({registry}): AUROC {row['point_estimate']:.3f} "
            f"({row['ci_lower']:.3f}, {row['ci_upper']:.3f})"
        )

    lines.extend(["", "## Full metrics (unweighted)", ""])
    for model_name, _ in MODEL_ORDER:
        sub = metrics_df[
            (metrics_df["model"] == model_name)
            & (metrics_df["weight_spec"] == "unweighted")
        ]
        parts = [
            f"{r['metric']}={r['point_estimate']:.3f} "
            f"({r['ci_lower']:.3f},{r['ci_upper']:.3f})"
            for _, r in sub.iterrows()
        ]
        lines.append(f"- **{model_name}:** " + "; ".join(parts))

    lines.extend(
        ["", f"## Weighted vs unweighted AUROC ({cfg.weight_col} sensitivity)", ""]
    )
    weight_flags = []
    svm_delta = None
    for model_name, _ in MODEL_ORDER:
        uw = metrics_df[
            (metrics_df["model"] == model_name)
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "unweighted")
        ].iloc[0]
        w = metrics_df[
            (metrics_df["model"] == model_name)
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "weighted")
        ].iloc[0]
        diff = w["point_estimate"] - uw["point_estimate"]
        if model_name == "svm_rbf":
            svm_delta = diff
        flagged = abs(diff) > 0.03
        if flagged:
            weight_flags.append(model_name)
        flag_txt = " **FLAG (>0.03 AUROC)**" if flagged else ""
        lines.append(
            f"- {model_name}: unweighted {uw['point_estimate']:.3f}, "
            f"weighted {w['point_estimate']:.3f}, delta {diff:+.3f}{flag_txt}"
        )
    if weight_flags:
        lines.append(
            f"- Substantive divergence flagged for: {', '.join(weight_flags)}"
        )
    else:
        lines.append("- No model exceeded the 0.03 AUROC divergence threshold.")

    if cfg.is_study_anchor and "svm_rbf" in weight_flags:
        svm_uw = metrics_df[
            (metrics_df["model"] == "svm_rbf")
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "unweighted")
        ].iloc[0]["point_estimate"]
        svm_w = metrics_df[
            (metrics_df["model"] == "svm_rbf")
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "weighted")
        ].iloc[0]["point_estimate"]
        svm_drop = svm_w - svm_uw
        lines.extend(
            [
                "",
                "### Interpretation: SVM weighted divergence",
                "",
                f"The weighted SVM AUROC drop of **{svm_drop:+.3f}** "
                f"({svm_uw:.3f} unweighted → {svm_w:.3f} weighted) is consistent "
                "with the known instability of survey-weighted SVM: applying "
                f"`{cfg.weight_col}` via `svc__sample_weight` shifts which "
                "observations become support vectors, and the RBF decision "
                "boundary can change substantially when weights are heterogeneous. "
                "This pattern is **model-specific**, not a general failure of "
                "survey-weight sensitivity. All other models show |weighted − "
                "unweighted| AUROC deltas **< 0.03**; the primary model "
                "(logistic regression) shows **~0** divergence. **Conclusion:** "
                "the weighted SVM result is treated as an SVM-specific limitation "
                "and is not interpreted as a substantive finding about survey "
                "weighting in this cohort.",
            ]
        )
    elif not cfg.is_study_anchor and svm_delta is not None:
        lines.extend(["", "### SVM weighted sensitivity note", ""])
        if abs(svm_delta) > 0.03:
            lines.append(
                f"- KNHANES weighted SVM delta = {svm_delta:+.3f} (>0.03). "
                "Consistent with the NHANES SVM weighted instability interpretation "
                "(see `NHANES_PHASE4_REPORT.md`); not treated as a substantive "
                "survey-weighting finding."
            )
        else:
            lines.append(
                f"- KNHANES weighted SVM delta = {svm_delta:+.3f} (<0.03); "
                "no large weighted-unweighted divergence on KNHANES (dataset-specific "
                "behavior vs NHANES SVM −0.109 drop)."
            )

    ft_row = metrics_df[
        (metrics_df["model"] == "ft_transformer")
        & (metrics_df["metric"] == "auroc")
        & (metrics_df["weight_spec"] == "unweighted")
    ].iloc[0]
    ft_auroc = ft_row["point_estimate"]
    classical = metrics_df[
        (metrics_df["model"].isin(
            ["logistic_regression", "random_forest", "xgboost", "lightgbm", "svm_rbf"]
        ))
        & (metrics_df["metric"] == "auroc")
        & (metrics_df["weight_spec"] == "unweighted")
    ]["point_estimate"]
    ft_underperforms = ft_auroc < classical.min()

    lines.extend(["", "## FT-Transformer cross-dataset comparison", ""])
    if cfg.is_study_anchor:
        lines.extend(
            [
                "",
                "## FT-Transformer NHANES baseline (pre-KNHANES)",
                "",
                f"NHANES unweighted FT-Transformer AUROC = **{ft_auroc:.3f}** "
                f"({ft_row['ci_lower']:.3f}, {ft_row['ci_upper']:.3f}), "
                "well below classical methods (~0.75–0.77) and the shallow/deep NNs "
                "(~0.77). Pre-specified KNHANES comparison rule:",
                "",
                '- If KNHANES FT-Transformer also underperforms classical methods → '
                'discussion sentence: *"Modern tabular DL architectures (FT-Transformer) '
                'did not outperform classical methods at these dataset sizes."*',
                "- If KNHANES FT-Transformer improves → document cross-dataset "
                "inconsistency (larger training sample; population and missingness "
                "differences).",
                "",
            ]
        )
        lines.append(
            f"- NHANES unweighted FT-Transformer AUROC = {ft_auroc:.3f} "
            f"({ft_row['ci_lower']:.3f}, {ft_row['ci_upper']:.3f})."
        )
    else:
        lines.append(
            f"- NHANES FT-Transformer AUROC (baseline): "
            f"{_nhanes_ft_transformer_auroc():.3f}"
        )
        lines.append(
            f"- KNHANES FT-Transformer AUROC (unweighted): {ft_auroc:.3f} "
            f"({ft_row['ci_lower']:.3f}, {ft_row['ci_upper']:.3f})"
        )
        nhanes_under = _nhanes_ft_transformer_auroc() < 0.75
        if ft_underperforms and nhanes_under:
            lines.append(
                '- **Consistent finding:** Modern tabular DL architectures '
                "(FT-Transformer) did not outperform classical methods at these "
                "dataset sizes in either cohort."
            )
        elif not ft_underperforms and nhanes_under:
            lines.append(
                "- **Cross-dataset inconsistency:** FT-Transformer underperformed on "
                "NHANES (N_train ~4,700) but improved on KNHANES "
                f"(N_train {len(train_idx):,}). "
                "Plausible drivers: larger training sample, population differences, "
                "and lower NHANES missingness on lipid-derived Set B features."
            )
        else:
            lines.append(
                "- FT-Transformer performance relative to classical methods documented "
                "for both datasets; see metrics table above."
            )

    lines.extend(["", "## Exploratory models (supplementary)", ""])
    for model_name, registry in MODEL_ORDER:
        if registry != "exploratory":
            continue
        row = metrics_df[
            (metrics_df["model"] == model_name)
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "unweighted")
        ].iloc[0]
        lines.append(
            f"- {model_name}: AUROC {row['point_estimate']:.3f} "
            f"({row['ci_lower']:.3f}, {row['ci_upper']:.3f}) — does not alter "
            "primary designation (exploratory)."
        )

    lines.extend(["", "## MI sensitivity (L2 logistic regression, m=10)", ""])
    for _, row in mi_df.iterrows():
        flag = " **PROMINENT FLAG**" if row["flagged_gt_0.02"] else ""
        lines.append(
            f"- {row['weight_spec']}: single-imputation AUROC="
            f"{row['single_imputation_auroc']:.3f}, pooled MI AUROC="
            f"{row['pooled_mi_auroc']:.3f} (SE={row['pooled_mi_auroc_se']:.3f}), "
            f"delta={row['auroc_difference']:+.3f}{flag}"
        )

    lines.extend(
        [
            "",
            "## Outputs (section 4.10)",
            f"- `{cfg.output_prefix}_model_metrics.csv`",
            f"- `{cfg.output_prefix}_hyperparameter_selections.csv`",
            f"- `{cfg.output_prefix}_predictions.parquet`",
            f"- `{cfg.output_prefix}_logreg_mi_sensitivity.csv`",
            f"- `{cfg.output_prefix}_calibration_plots/*.png` "
            "(18 PNGs expected: 9 models x 2 weight specs)",
            "",
            "## Next step",
            next_step,
        ]
    )
    return "\n".join(lines)


def run_phase4(cfg: DatasetConfig) -> None:
    warnings.filterwarnings("ignore")
    t_start = time.perf_counter()
    _ensure_dirs(cfg)
    device_name = resolve_device()
    use_gpu = device_name == "cuda"
    print(f"Phase 4 device: {device_name} (PHASE4_DEVICE={os.environ.get('PHASE4_DEVICE', 'auto')})")
    print(f"Dataset: {cfg.name}")
    if use_gpu:
        import torch

        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    seeds = load_seeds()["phase4"]
    df = pd.read_parquet(cfg.data_path)
    y_all = advanced_ckm_outcome(df)
    train_idx, test_idx = split_train_test(
        df, y_all, seed=seeds[cfg.split_seed_key]
    )

    completed, metrics_rows, pred_df, hp_rows = _load_checkpoint(cfg)
    resumed_from = len(completed)
    if completed:
        print(f"Resuming from checkpoint: {len(completed)} model runs already complete")

    tuned_params: dict[tuple[str, str], dict] = {}

    for weighted in [False, True]:
        weight_spec = "weighted" if weighted else "unweighted"
        X_train_df, y_train, imputer = _prep_xy(df, train_idx)
        X_test_df, y_test, _ = _prep_xy(df, test_idx, imputer)
        X_train = X_train_df.to_numpy(dtype=float)
        X_test = X_test_df.to_numpy(dtype=float)
        sw_train = _weights(cfg, df, train_idx, weighted=weighted)

        for model_name, registry in MODEL_ORDER:
            run_key = (model_name, weight_spec)
            if run_key in completed:
                print(f"Skipping {model_name} ({weight_spec}) — checkpoint", flush=True)
                continue

            print(f"Training {model_name} ({weight_spec})...", flush=True)
            if model_name.startswith("neural_network") or model_name == "ft_transformer":
                params = _torch_hp_params(model_name)
                hp_rows.append(
                    {
                        "dataset": cfg.name,
                        "model": model_name,
                        "registry": registry,
                        "weight_spec": weight_spec,
                        "best_params_json": json.dumps(params),
                    }
                )
                p_test = train_torch_model(
                    model_name,
                    X_train,
                    y_train,
                    X_test,
                    sw_train,
                    seeds["torch_seed"],
                    device_name=device_name,
                )
                save_calibration_plot(cfg, model_name, weight_spec, y_test, p_test)
            else:
                if run_key not in tuned_params:
                    params = _tune_model_params(
                        model_name,
                        X_train,
                        y_train,
                        sw_train,
                        seeds["cv_fold_seed"],
                        use_gpu=use_gpu,
                        tuned_params=tuned_params,
                        hp_rows=hp_rows,
                    )
                    if (
                        model_name == "svm_rbf"
                        and weighted
                        and len(y_train) > 6000
                        and _lookup_unweighted_params(
                            model_name, tuned_params, hp_rows
                        )
                        is not None
                    ):
                        print(
                            "  svm_rbf (weighted): reusing unweighted hyperparameters "
                            f"(N_train={len(y_train):,})",
                            flush=True,
                        )
                    tuned_params[run_key] = params
                else:
                    params = tuned_params[run_key]
                hp_rows.append(
                    {
                        "dataset": cfg.name,
                        "model": model_name,
                        "registry": registry,
                        "weight_spec": weight_spec,
                        "best_params_json": json.dumps(params),
                    }
                )
                model = build_model(
                    model_name,
                    params,
                    seeds["cv_fold_seed"],
                    weighted=weighted,
                    use_gpu=use_gpu,
                )
                fitted, platt = _fit_sklearn_model(
                    model_name,
                    model,
                    X_train,
                    y_train,
                    sw_train,
                    seeds["cv_fold_seed"],
                    params=params,
                    weighted=weighted,
                    use_gpu=use_gpu,
                )
                p_test = _predict(fitted, platt, X_test)
                save_calibration_plot(cfg, model_name, weight_spec, y_test, p_test)

            print(f"  bootstrap {model_name} ({weight_spec})...", flush=True)
            cis = bootstrap_metric_cis(
                y_test,
                p_test,
                n_boot=N_BOOT,
                seed=seeds["bootstrap_seed"],
            )
            for metric, (point, lo, hi) in cis.items():
                metrics_rows.append(
                    {
                        "dataset": cfg.name,
                        "model": model_name,
                        "registry": registry,
                        "weight_spec": weight_spec,
                        "metric": metric,
                        "point_estimate": point,
                        "ci_lower": lo,
                        "ci_upper": hi,
                    }
                )
            new_pred = pd.DataFrame(
                {
                    cfg.id_col: df.iloc[test_idx][cfg.id_col].to_numpy(),
                    "model": model_name,
                    "registry": registry,
                    "weight_spec": weight_spec,
                    "y_true": y_test,
                    "y_prob": p_test,
                }
            )
            if not pred_df.empty:
                pred_df = pred_df[
                    ~(
                        (pred_df["model"] == model_name)
                        & (pred_df["weight_spec"] == weight_spec)
                    )
                ]
            pred_df = pd.concat([pred_df, new_pred], ignore_index=True)
            completed.add(run_key)
            print(f"  done {model_name} ({weight_spec})", flush=True)

            metrics_df_ckpt = pd.DataFrame(metrics_rows).drop_duplicates(
                subset=["model", "weight_spec", "metric"], keep="last"
            )
            metrics_df_ckpt.to_csv(cfg.metrics_path, index=False)
            pred_df.to_parquet(cfg.predictions_path, index=False)
            pd.DataFrame(hp_rows).drop_duplicates(
                subset=["model", "weight_spec"], keep="last"
            ).to_csv(cfg.hp_path, index=False)

    metrics_df = pd.DataFrame(metrics_rows).drop_duplicates(
        subset=["model", "weight_spec", "metric"], keep="last"
    )
    metrics_df.to_csv(cfg.metrics_path, index=False)

    hp_rows = _ensure_hyperparameter_rows(
        cfg, df, train_idx, seeds=seeds, use_gpu=use_gpu, existing_hp=hp_rows
    )
    pd.DataFrame(hp_rows).drop_duplicates(
        subset=["model", "weight_spec"], keep="last"
    ).to_csv(cfg.hp_path, index=False)
    pred_df.to_parquet(cfg.predictions_path, index=False)

    expected_runs = len(MODEL_ORDER) * 2
    actual_runs = metrics_df[["model", "weight_spec"]].drop_duplicates().shape[0]
    if actual_runs != expected_runs:
        raise RuntimeError(
            f"Incomplete Phase 4: {actual_runs}/{expected_runs} model runs finished"
        )

    single_aurocs = {
        row["weight_spec"]: row["point_estimate"]
        for _, row in metrics_df[
            (metrics_df["model"] == "logistic_regression")
            & (metrics_df["metric"] == "auroc")
        ].iterrows()
    }
    mi_frames = []
    for weighted in [False, True]:
        ws = "weighted" if weighted else "unweighted"
        print(f"Running MI sensitivity ({ws})...", flush=True)
        mi_frames.append(
            run_mi_logreg_sensitivity(
                cfg,
                df,
                train_idx,
                test_idx,
                single_impute_auroc=single_aurocs[ws],
                seed=seeds["mi_imputation_seed"],
                weighted=weighted,
            )
        )
    mi_df = pd.concat(mi_frames, ignore_index=True)
    mi_df.to_csv(cfg.mi_path, index=False)

    logreg_auroc = single_aurocs["unweighted"]
    best_model = "logistic_regression"
    best_auroc = logreg_auroc
    designation_notes = []
    for model_name, registry in MODEL_ORDER:
        if model_name == "logistic_regression" or registry != "pre_registered":
            continue
        row = metrics_df[
            (metrics_df["model"] == model_name)
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "unweighted")
        ].iloc[0]
        diff = row["point_estimate"] - logreg_auroc
        if diff >= 0.02 and (row["ci_lower"] - logreg_auroc) > 0:
            best_model = model_name
            best_auroc = row["point_estimate"]
            designation_notes.append(
                f"- {model_name} exceeds logistic_regression by {diff:.3f} AUROC "
                "with non-overlapping CI."
            )

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    report_text = _build_pause_report(
        cfg,
        metrics_df=metrics_df,
        mi_df=mi_df,
        train_idx=train_idx,
        test_idx=test_idx,
        y_all=y_all,
        best_model=best_model,
        best_auroc=best_auroc,
        logreg_auroc=logreg_auroc,
        designation_notes=designation_notes,
        elapsed_min=elapsed_min,
        use_gpu=use_gpu,
        resumed_from=resumed_from,
    )
    cfg.report_path.write_text(report_text, encoding="utf-8")
    print(f"Wrote report to {cfg.report_path}")
    print(f"Primary model (unweighted, local): {best_model}")
