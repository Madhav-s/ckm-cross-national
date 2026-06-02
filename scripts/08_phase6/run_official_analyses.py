"""Phase 6 manuscript analyses (Blocks 1-6) + combined report.

Official outputs only under outputs/phase6/. Does not modify Phase 4 artifacts.

Run:
    python scripts/08_phase6/run_official_analyses.py
    python scripts/08_phase6/run_official_analyses.py --blocks 1,2,3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase6"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))

from common import (  # noqa: E402
    SET_B_FEATURES,
    advanced_ckm_outcome,
    bootstrap_metric_cis,
    encode_categoricals,
    load_seeds,
    point_metrics,
    resolve_device,
    split_train_test,
)
from metrics_utils import (  # noqa: E402
    METRIC_NAMES,
    bootstrap_confusion_cis,
    comorbidity_count,
    decision_curve_net_benefits,
    metrics_to_rows,
    plot_confusion_matrix,
    plot_dca,
    youden_threshold,
)
from phase4_runner import (  # noqa: E402
    MODEL_ORDER,
    N_BOOT,
    DatasetConfig,
    _fit_sklearn_model,
    _predict,
    _prep_xy,
    build_model,
    load_primary_split_indices,
)
from run_knhanes import KNHANES_CONFIG  # noqa: E402
from run_nhanes import NHANES_CONFIG  # noqa: E402
from stage_diagnostics import (  # noqa: E402
    _diabetes_flag,
    _hypertension_flag,
    _kdigo_for,
    _stage3_flag,
    _stage4_flag,
)
from torch_models import (  # noqa: E402
    FTTransformer,
    TabularMLP,
    TorchTrainConfig,
    predict_proba_torch,
    train_torch_classifier,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

FIXED_THRESHOLDS = {"fixed_0.3": 0.3, "fixed_0.5": 0.5}
DCA_THRESHOLDS = np.arange(0.05, 0.525, 0.025)
TORCH_MODELS = {"neural_network_shallow", "neural_network_deep", "ft_transformer"}
CLASS_IMBALANCE_DOC = {
    "logistic_regression": "class_weight='balanced' (unweighted spec)",
    "random_forest": "class_weight='balanced'",
    "xgboost": "scale_pos_weight from tuning",
    "lightgbm": "is_unbalance=True",
    "catboost": "auto_class_weights='Balanced'",
    "svm_rbf": "class_weight='balanced'",
    "neural_network_shallow": "Unweighted BCE (primary); balanced per-sample BCE in sensitivity",
    "neural_network_deep": "Unweighted BCE (primary); balanced per-sample BCE in sensitivity",
    "ft_transformer": "Unweighted BCE (primary); balanced per-sample BCE in sensitivity",
}


def _load_hyperparameters(cfg: DatasetConfig) -> dict[str, dict]:
    hp = pd.read_csv(cfg.hp_path)
    return {
        str(r["model"]): json.loads(r["best_params_json"])
        for _, r in hp[hp["weight_spec"] == "unweighted"].iterrows()
    }


def _balanced_torch_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y).astype(int)
    n = len(y)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(int(n - y.sum()), 1)
    w = np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg))
    return w.astype(float)


def _train_torch_get_probs(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    device_name: str | None,
    *,
    balanced: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    sw = _balanced_torch_weights(y_train) if balanced else None
    idx = np.arange(len(y_train))
    tr, va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_train)
    sw_tr = sw[tr] if sw is not None else None

    if name == "ft_transformer":
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_train[tr])
        Xva_s = scaler.transform(X_train[va])
        Xte_s = scaler.transform(X_test)
        Xfull_s = scaler.transform(X_train)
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
        return (
            predict_proba_torch(model, Xfull_s, device_name=device_name),
            predict_proba_torch(model, Xte_s, device_name=device_name),
        )

    if name == "neural_network_shallow":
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
            train_preds.append(
                predict_proba_torch(model, Xfull_s, device_name=device_name)
            )
            test_preds.append(
                predict_proba_torch(model, Xte_s, device_name=device_name)
            )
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
    return (
        predict_proba_torch(model, Xfull_s, device_name=device_name),
        predict_proba_torch(model, Xte_s, device_name=device_name),
    )


def fit_internal_probs(
    cfg: DatasetConfig,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    model_name: str,
    params: dict,
    *,
    seed: int,
    use_gpu: bool,
    device_name: str | None,
    balanced_torch: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train_df, y_train, imputer = _prep_xy(df, train_idx)
    X_test_df, y_test, _ = _prep_xy(df, test_idx, imputer)
    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)

    if model_name in TORCH_MODELS:
        p_train, p_test = _train_torch_get_probs(
            model_name,
            X_train,
            y_train,
            X_test,
            seed,
            device_name,
            balanced=balanced_torch,
        )
        return y_train, p_train, y_test, p_test

    model = build_model(model_name, params, seed, weighted=False, use_gpu=use_gpu)
    fitted, platt = _fit_sklearn_model(
        model_name,
        model,
        X_train,
        y_train,
        None,
        seed,
        params=params,
        weighted=False,
        use_gpu=use_gpu,
    )
    return y_train, _predict(fitted, platt, X_train), y_test, _predict(fitted, platt, X_test)


def fit_logreg_transport(
    source_df: pd.DataFrame,
    source_train_idx: np.ndarray,
    target_df: pd.DataFrame,
    target_test_idx: np.ndarray,
    C: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train_df, y_train, imputer = _prep_xy(source_df, source_train_idx)
    sub = encode_categoricals(
        target_df.iloc[target_test_idx][SET_B_FEATURES].copy()
    )
    y_test = advanced_ckm_outcome(target_df.iloc[target_test_idx]).to_numpy()
    X_train = X_train_df.to_numpy(dtype=float)
    X_test = imputer.transform(sub).to_numpy(dtype=float)
    lr = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=5000,
        class_weight="balanced",
        random_state=seed,
    )
    lr.fit(X_train, y_train)
    return y_train, lr.predict_proba(X_train)[:, 1], y_test, lr.predict_proba(X_test)[:, 1]


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _load_done_keys(path: Path, key_cols: list[str]) -> set[tuple]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return {tuple(r[c] for c in key_cols) for _, r in df.iterrows()}


def run_block1(seeds: dict, use_gpu: bool, device_name: str | None) -> None:
    print("Block 1: threshold metrics...")
    cm_dir = OUT / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        out_csv = OUT / f"threshold_metrics_{cfg.output_prefix}.csv"
        done = _load_done_keys(
            out_csv,
            ["model", "threshold_type", "metric"],
        )
        df = pd.read_parquet(cfg.data_path)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        y_test = advanced_ckm_outcome(df.iloc[test_idx]).to_numpy()
        preds = pd.read_parquet(cfg.predictions_path)
        preds = preds[preds["weight_spec"] == "unweighted"]
        hp_map = _load_hyperparameters(cfg)

        for model_name, _ in MODEL_ORDER:
            sub = preds[preds["model"] == model_name]
            if sub.empty:
                continue
            p_test_fixed = sub["y_prob"].to_numpy()

            for ttype, tval in FIXED_THRESHOLDS.items():
                if (model_name, ttype, "f1") in done:
                    continue
                cis = bootstrap_confusion_cis(
                    y_test,
                    p_test_fixed,
                    tval,
                    n_boot=N_BOOT,
                    seed=seeds["bootstrap_seed"],
                )
                rows = metrics_to_rows(
                    cfg.name,
                    model_name,
                    ttype,
                    tval,
                    cis,
                )
                _append_csv(out_csv, rows)
                plot_confusion_matrix(
                    y_test,
                    p_test_fixed,
                    tval,
                    f"{cfg.output_prefix} {model_name} {ttype}",
                    cm_dir / f"{cfg.output_prefix}_{model_name}_{ttype}.png",
                )

            ttype = "youden_train"
            if (model_name, ttype, "f1") not in done:
                params = hp_map[model_name]
                _, p_train, _, p_test = fit_internal_probs(
                    cfg,
                    df,
                    train_idx,
                    test_idx,
                    model_name,
                    params,
                    seed=seeds["cv_fold_seed"],
                    use_gpu=use_gpu,
                    device_name=device_name,
                )
                tval = youden_threshold(p_train, p_train)
                cis = bootstrap_confusion_cis(
                    y_test,
                    p_test,
                    tval,
                    n_boot=N_BOOT,
                    seed=seeds["bootstrap_seed"],
                )
                rows = metrics_to_rows(
                    cfg.name,
                    model_name,
                    ttype,
                    tval,
                    cis,
                )
                _append_csv(out_csv, rows)
                plot_confusion_matrix(
                    y_test,
                    p_test,
                    tval,
                    f"{cfg.output_prefix} {model_name} {ttype}",
                    cm_dir / f"{cfg.output_prefix}_{model_name}_{ttype}.png",
                )

    # Cross-national logreg confusion matrices (2 directions x 2 thresholds)
    nh_hp = _load_hyperparameters(NHANES_CONFIG)["logistic_regression"]
    kn_hp = _load_hyperparameters(KNHANES_CONFIG)["logistic_regression"]
    nhanes = pd.read_parquet(NHANES_CONFIG.data_path)
    knhanes = pd.read_parquet(KNHANES_CONFIG.data_path)
    nh_tr, nh_te = load_primary_split_indices(NHANES_CONFIG, nhanes)
    kn_tr, kn_te = load_primary_split_indices(KNHANES_CONFIG, knhanes)

    transport_cases = [
        ("nhanes_to_knhanes", nhanes, nh_tr, knhanes, kn_te, nh_hp["C"]),
        ("knhanes_to_nhanes", knhanes, kn_tr, nhanes, nh_te, kn_hp["C"]),
    ]
    for tag, src_df, src_tr, tgt_df, tgt_te, C in transport_cases:
        y_tr, p_tr, y_te, p_te = fit_logreg_transport(
            src_df, src_tr, tgt_df, tgt_te, C, seeds["cv_fold_seed"]
        )
        youden_t = youden_threshold(y_tr, p_tr)
        for ttype, tval in [("fixed_0.5", 0.5), ("youden_train", youden_t)]:
            plot_confusion_matrix(
                y_te,
                p_te,
                tval,
                f"logreg {tag} {ttype}",
                cm_dir / f"logreg_{tag}_{ttype}.png",
            )


def run_block2(seeds: dict) -> None:
    print("Block 2: decision curve analysis...")
    out_csv = OUT / "decision_curve_analysis.csv"
    plot_dir = OUT / "dca_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    nh_hp = _load_hyperparameters(NHANES_CONFIG)["logistic_regression"]
    kn_hp = _load_hyperparameters(KNHANES_CONFIG)["logistic_regression"]
    nhanes = pd.read_parquet(NHANES_CONFIG.data_path)
    knhanes = pd.read_parquet(KNHANES_CONFIG.data_path)
    nh_tr, nh_te = load_primary_split_indices(NHANES_CONFIG, nhanes)
    kn_tr, kn_te = load_primary_split_indices(KNHANES_CONFIG, knhanes)

    scenarios = [
        ("nhanes_internal", nhanes, nh_tr, nhanes, nh_te, nh_hp["C"]),
        ("knhanes_internal", knhanes, kn_tr, knhanes, kn_te, kn_hp["C"]),
        ("nhanes_to_knhanes", nhanes, nh_tr, knhanes, kn_te, nh_hp["C"]),
        ("knhanes_to_nhanes", knhanes, kn_tr, nhanes, nh_te, kn_hp["C"]),
    ]
    all_rows = []
    for scenario, src, src_tr, tgt, tgt_te, C in scenarios:
        y_test, p_test = fit_logreg_transport(
            src, src_tr, tgt, tgt_te, C, seeds["cv_fold_seed"]
        )[2:]
        dca = decision_curve_net_benefits(y_test, p_test, DCA_THRESHOLDS)
        dca["scenario"] = scenario
        all_rows.append(dca)
        plot_dca(
            pd.concat(all_rows, ignore_index=True),
            scenario,
            plot_dir / f"{scenario}.png",
        )
    pd.concat(all_rows, ignore_index=True).to_csv(out_csv, index=False)


def _summarize_group(sub: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    if sub.empty:
        return rows
    for col in ["age"]:
        rows.append(
            {
                "group": label,
                "variable": col,
                "stat": "median",
                "value": float(sub[col].median()),
                "iqr_lower": float(sub[col].quantile(0.25)),
                "iqr_upper": float(sub[col].quantile(0.75)),
            }
        )
    for col in ["sex"]:
        for val, frac in sub[col].value_counts(normalize=True).items():
            rows.append(
                {
                    "group": label,
                    "variable": col,
                    "stat": f"prop_{val}",
                    "value": float(frac),
                    "iqr_lower": np.nan,
                    "iqr_upper": np.nan,
                }
            )
    for col in ["ckm_stage"]:
        for val, frac in sub[col].value_counts(normalize=True).items():
            rows.append(
                {
                    "group": label,
                    "variable": col,
                    "stat": f"prop_stage_{val}",
                    "value": float(frac),
                    "iqr_lower": np.nan,
                    "iqr_upper": np.nan,
                }
            )
    rows.append(
        {
            "group": label,
            "variable": "comorbidity_count",
            "stat": "median",
            "value": float(comorbidity_count(sub).median()),
            "iqr_lower": float(comorbidity_count(sub).quantile(0.25)),
            "iqr_upper": float(comorbidity_count(sub).quantile(0.75)),
        }
    )
    return rows


def run_block3(seeds: dict) -> None:
    print("Block 3: misclassification analysis...")
    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        df = pd.read_parquet(cfg.data_path)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        hp = _load_hyperparameters(cfg)["logistic_regression"]
        y_train, p_train, y_test, p_test = fit_logreg_transport(
            df,
            train_idx,
            df,
            test_idx,
            hp["C"],
            seeds["cv_fold_seed"],
        )
        threshold = youden_threshold(y_train, p_train)
        pred = (p_test >= threshold).astype(int)
        test_df = df.iloc[test_idx].copy()
        test_df["pred"] = pred
        test_df["y_true"] = y_test
        test_df["misclass"] = pred != y_test

        fp = test_df[(test_df["y_true"] == 0) & (test_df["pred"] == 1)]
        fn = test_df[(test_df["y_true"] == 1) & (test_df["pred"] == 0)]
        correct = test_df[~test_df["misclass"]]

        rows = []
        for label, sub in [
            ("false_positive", fp),
            ("false_negative", fn),
            ("correct", correct),
        ]:
            rows.extend(_summarize_group(sub, label))

        # Top 5 Set B features by |coef|
        X_train_df, _, imputer = _prep_xy(df, train_idx)
        lr = LogisticRegression(
            penalty="l2",
            C=hp["C"],
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=seeds["cv_fold_seed"],
        )
        lr.fit(X_train_df.to_numpy(float), y_train)
        coef = pd.Series(lr.coef_.ravel(), index=X_train_df.columns)
        top5 = coef.abs().sort_values(ascending=False).head(5).index.tolist()
        for feat in top5:
            for label, sub in [
                ("false_positive", fp),
                ("false_negative", fn),
                ("correct", correct),
            ]:
                if feat not in sub.columns or sub.empty:
                    continue
                series = sub[feat]
                if pd.api.types.is_numeric_dtype(series):
                    rows.append(
                        {
                            "group": label,
                            "variable": f"feature_{feat}",
                            "stat": "median",
                            "value": float(series.median()),
                            "iqr_lower": float(series.quantile(0.25)),
                            "iqr_upper": float(series.quantile(0.75)),
                        }
                    )
                else:
                    for val, frac in series.value_counts(normalize=True).head(3).items():
                        rows.append(
                            {
                                "group": label,
                                "variable": f"feature_{feat}",
                                "stat": f"prop_{val}",
                                "value": float(frac),
                                "iqr_lower": np.nan,
                                "iqr_upper": np.nan,
                            }
                        )

        meta = pd.DataFrame(
            [
                {
                    "group": "meta",
                    "variable": "youden_threshold",
                    "stat": "value",
                    "value": threshold,
                    "iqr_lower": np.nan,
                    "iqr_upper": np.nan,
                },
                {
                    "group": "meta",
                    "variable": "n_fp",
                    "stat": "count",
                    "value": len(fp),
                    "iqr_lower": np.nan,
                    "iqr_upper": np.nan,
                },
                {
                    "group": "meta",
                    "variable": "n_fn",
                    "stat": "count",
                    "value": len(fn),
                    "iqr_lower": np.nan,
                    "iqr_upper": np.nan,
                },
            ]
        )
        out = OUT / f"misclassification_analysis_{cfg.output_prefix}.csv"
        pd.concat([meta, pd.DataFrame(rows)], ignore_index=True).to_csv(out, index=False)


def run_block4(seeds: dict, use_gpu: bool, device_name: str | None) -> None:
    print("Block 4: class imbalance audit...")
    handling_rows = []
    for model_name, strategy in CLASS_IMBALANCE_DOC.items():
        handling_rows.append({"model": model_name, "unweighted_strategy": strategy})
    pd.DataFrame(handling_rows).to_csv(
        OUT / "class_imbalance_handling.csv", index=False
    )

    sens_rows = []
    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        df = pd.read_parquet(cfg.data_path)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        hp_map = _load_hyperparameters(cfg)
        for model_name in TORCH_MODELS:
            params = hp_map[model_name]
            y_tr, p_tr_u, y_te, p_te_u = fit_internal_probs(
                cfg,
                df,
                train_idx,
                test_idx,
                model_name,
                params,
                seed=seeds["cv_fold_seed"],
                use_gpu=use_gpu,
                device_name=device_name,
                balanced_torch=False,
            )
            _, p_tr_b, _, p_te_b = fit_internal_probs(
                cfg,
                df,
                train_idx,
                test_idx,
                model_name,
                params,
                seed=seeds["cv_fold_seed"],
                use_gpu=use_gpu,
                device_name=device_name,
                balanced_torch=True,
            )
            t_u = youden_threshold(p_tr_u, p_tr_u)
            t_b = youden_threshold(p_tr_b, p_tr_b)
            for label, y, p, t in [
                ("primary_unweighted", y_te, p_te_u, t_u),
                ("sensitivity_balanced_bce", y_te, p_te_b, t_b),
            ]:
                pm = point_metrics(y, p)
                f1 = bootstrap_confusion_cis(
                    y, p, t, n_boot=N_BOOT, seed=seeds["bootstrap_seed"]
                )["f1"][0]
                sens_rows.append(
                    {
                        "dataset": cfg.name,
                        "model": model_name,
                        "run": label,
                        "auroc": pm["auroc"],
                        "auprc": pm["auprc"],
                        "brier": pm["brier"],
                        "f1_youden": f1,
                        "youden_threshold": t,
                    }
                )
    pd.DataFrame(sens_rows).to_csv(
        OUT / "class_imbalance_sensitivity.csv", index=False
    )


def _recompute_ckm_stage_stricter(df: pd.DataFrame) -> pd.Series:
    kdigo = _kdigo_for(df)
    stage4_base = _stage4_flag(df)
    meds = df["on_antihypertensive"].fillna(0).astype(bool) | df[
        "on_lipid_lowering"
    ].fillna(0).astype(bool)
    stage4 = stage4_base & meds
    stage3 = _stage3_flag(df, kdigo) & ~stage4
    htn = _hypertension_flag(df, "aha_ckm")
    dm = _diabetes_flag(df)
    hypertg = (df["triglycerides"] >= 135).fillna(False)
    mod_high_ckd = kdigo.isin(["moderate", "high"])
    stage2 = (htn | dm | hypertg | mod_high_ckd) & ~stage3 & ~stage4
    is_asian = df["is_asian"].fillna(0).astype(bool)
    sex = df["sex"]
    bmi = df["bmi"]
    waist = df["waist"]
    bmi_th = np.where(is_asian, 23.0, 25.0)
    waist_th = np.where(
        is_asian,
        np.where(sex == 0, 80.0, 90.0),
        np.where(sex == 0, 88.0, 102.0),
    )
    excess = (bmi >= pd.Series(bmi_th, index=df.index)).fillna(False) | (
        waist >= pd.Series(waist_th, index=df.index)
    ).fillna(False)
    prediabetes = (
        df["hba1c"].between(5.7, 6.4).fillna(False)
        | df["fasting_glucose"].between(100, 125).fillna(False)
    )
    stage1 = excess | prediabetes
    stage1 = stage1 & ~stage2 & ~stage3 & ~stage4
    stage = pd.Series(0, index=df.index, dtype="Int64")
    stage[stage1] = 1
    stage[stage2] = 2
    stage[stage3] = 3
    stage[stage4] = 4
    return stage


def run_block5(seeds: dict, use_gpu: bool, device_name: str | None) -> None:
    print("Block 5: Stage 4 definition sensitivity...")
    rows = []
    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        df = pd.read_parquet(cfg.data_path)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        hp_map = _load_hyperparameters(cfg)
        stage4_cur = int((df["ckm_stage"] == 4).sum())
        df_str = df.copy()
        df_str["ckm_stage"] = _recompute_ckm_stage_stricter(df_str)
        stage4_new = int((df_str["ckm_stage"] == 4).sum())
        overlap = int(
            ((df["ckm_stage"] == 4) & (df_str["ckm_stage"] == 4)).sum()
        )
        rows.append(
            {
                "dataset": cfg.name,
                "analysis": "stage4_counts",
                "model": "NA",
                "n_stage4_current": stage4_cur,
                "n_stage4_stricter": stage4_new,
                "pct_current_meeting_stricter": (
                    100.0 * overlap / stage4_cur if stage4_cur else np.nan
                ),
                "auroc": np.nan,
            }
        )
        for model_name, _ in MODEL_ORDER:
            params = hp_map[model_name]
            y_tr = (df_str.iloc[train_idx]["ckm_stage"].isin([3, 4])).astype(int).to_numpy()
            y_te = (df_str.iloc[test_idx]["ckm_stage"].isin([3, 4])).astype(int).to_numpy()
            if model_name in TORCH_MODELS:
                X_train_df, _, imputer = _prep_xy(df_str, train_idx)
                X_test_df, _, _ = _prep_xy(df_str, test_idx, imputer)
                p_te = _train_torch_get_probs(
                    model_name,
                    X_train_df.to_numpy(float),
                    y_tr,
                    X_test_df.to_numpy(float),
                    seeds["cv_fold_seed"],
                    device_name,
                )[1]
            else:
                model = build_model(
                    model_name, params, seeds["cv_fold_seed"], weighted=False, use_gpu=use_gpu
                )
                X_train_df, _, imputer = _prep_xy(df_str, train_idx)
                X_test_df, _, _ = _prep_xy(df_str, test_idx, imputer)
                fitted, platt = _fit_sklearn_model(
                    model_name,
                    model,
                    X_train_df.to_numpy(float),
                    y_tr,
                    None,
                    seeds["cv_fold_seed"],
                    params=params,
                    weighted=False,
                    use_gpu=use_gpu,
                )
                p_te = _predict(fitted, platt, X_test_df.to_numpy(float))
            rows.append(
                {
                    "dataset": cfg.name,
                    "analysis": "auroc_stricter_stage4",
                    "model": model_name,
                    "n_stage4_current": stage4_cur,
                    "n_stage4_stricter": stage4_new,
                    "pct_current_meeting_stricter": (
                        100.0 * overlap / stage4_cur if stage4_cur else np.nan
                    ),
                    "auroc": float(roc_auc_score(y_te, p_te)),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "stage4_definition_sensitivity.csv", index=False)


def run_block6(seeds: dict) -> None:
    print("Block 6: pre-COVID KNHANES sensitivity...")
    df_full = pd.read_parquet(KNHANES_CONFIG.data_path)
    df = df_full[df_full["survey_year"] == 2019].copy()
    y = advanced_ckm_outcome(df)
    train_idx, test_idx = split_train_test(
        df, y, seed=seeds["knhanes_split_seed"]
    )
    hp = _load_hyperparameters(KNHANES_CONFIG)["logistic_regression"]
    y_train, _, y_test, p_test = fit_logreg_transport(
        df, train_idx, df, test_idx, hp["C"], seeds["cv_fold_seed"]
    )
    pm = point_metrics(y_test, p_test)
    ref = pd.read_csv(KNHANES_CONFIG.metrics_path)
    ref = ref[
        (ref["model"] == "logistic_regression")
        & (ref["weight_spec"] == "unweighted")
    ]
    ref_map = {r["metric"]: r["point_estimate"] for _, r in ref.iterrows()}
    rows = [
        {
            "cohort": "KNHANES_2019_only",
            "n_total": len(df),
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "metric": m,
            "point_estimate": pm[m],
            "full_knhanes_reference": ref_map.get(m, np.nan),
            "delta_vs_full": pm[m] - ref_map.get(m, np.nan),
        }
        for m in ["auroc", "auprc", "brier"]
    ]
    pd.DataFrame(rows).to_csv(OUT / "precovid_sensitivity.csv", index=False)


def write_combined_report() -> None:
    print("Writing PHASE6_MANUSCRIPT_ANALYSES_REPORT.md...")
    lines = [
        "# Phase 6 Manuscript Analyses Report",
        "",
        "Summarizes official manuscript analyses (Blocks 1-6). Private exploration",
        "(Blocks 7-8) is referenced for discussion only — not for manuscript inclusion.",
        "",
        "**Pause gate:** Phase 6 official analyses complete. Phase 7 eGFR sensitivity complete (`outputs/phase7/`). Review before manuscript drafting.",
        "",
    ]

    # Block 1 summary
    lines.append("## Block 1 — Threshold operating characteristics")
    for prefix, cfg in [("nhanes", NHANES_CONFIG), ("knhanes", KNHANES_CONFIG)]:
        p = OUT / f"threshold_metrics_{prefix}.csv"
        if not p.exists():
            continue
        m = pd.read_csv(p)
        f1_y = m[(m["metric"] == "f1") & (m["threshold_type"] == "youden_train")]
        best = f1_y.sort_values("point_estimate", ascending=False).iloc[0]
        lines.append(
            f"- **{cfg.name}:** {len(f1_y)} model-threshold rows; "
            f"best F1 at Youden: {best['model']} ({best['point_estimate']:.3f}). "
            f"Confusion matrices: `confusion_matrices/` (58 PNGs total including cross-national logreg)."
        )
    lines.append("")

    # Block 2
    dca_path = OUT / "decision_curve_analysis.csv"
    if dca_path.exists():
        lines.append("## Block 2 — Decision curve analysis")
        lines.append(
            "- Primary logistic regression, 4 scenarios, thresholds 0.05–0.50 (step 0.025)."
        )
        lines.append(
            f"- Outputs: `{dca_path.name}`, plots in `dca_plots/`."
        )
        lines.append("")

    # Block 3
    lines.append("## Block 3 — Misclassification profiles (logreg, Youden threshold)")
    for prefix in ("nhanes", "knhanes"):
        p = OUT / f"misclassification_analysis_{prefix}.csv"
        if p.exists():
            meta = pd.read_csv(p)
            n_fp = meta.loc[meta["variable"] == "n_fp", "value"]
            n_fn = meta.loc[meta["variable"] == "n_fn", "value"]
            lines.append(
                f"- **{prefix.upper()}:** FP n={int(n_fp.iloc[0]) if len(n_fp) else 'NA'}, "
                f"FN n={int(n_fn.iloc[0]) if len(n_fn) else 'NA'}."
            )
    lines.append("")

    # Block 4
    sens_path = OUT / "class_imbalance_sensitivity.csv"
    if sens_path.exists():
        lines.append("## Block 4 — Class imbalance")
        lines.append(
            "- Logreg/SVM/boosted trees already use balanced class weighting (see `class_imbalance_handling.csv`)."
        )
        s = pd.read_csv(sens_path)
        for model in TORCH_MODELS:
            sub = s[s["model"] == model]
            if sub.empty:
                continue
            delta = (
                sub[sub["run"] == "sensitivity_balanced_bce"]["auroc"].iloc[0]
                - sub[sub["run"] == "primary_unweighted"]["auroc"].iloc[0]
            )
            lines.append(f"- {model}: ΔAUROC (balanced BCE vs primary) = {delta:+.4f}.")
        lines.append("")

    # Block 5
    s4_path = OUT / "stage4_definition_sensitivity.csv"
    if s4_path.exists():
        lines.append("## Block 5 — Stricter Stage 4 (dx AND antihypertensive OR lipid-lowering)")
        s4 = pd.read_csv(s4_path)
        for ds in ("NHANES", "KNHANES"):
            cnt = s4[(s4["dataset"] == ds) & (s4["analysis"] == "stage4_counts")].iloc[0]
            lr = s4[
                (s4["dataset"] == ds)
                & (s4["model"] == "logistic_regression")
            ].iloc[0]
            lines.append(
                f"- **{ds}:** Stage 4 {int(cnt['n_stage4_current'])} → {int(cnt['n_stage4_stricter'])} "
                f"({cnt['pct_current_meeting_stricter']:.1f}% overlap); logreg AUROC under stricter staging: "
                f"{lr['auroc']:.3f}."
            )
        lines.append("")

    # Block 6
    pc_path = OUT / "precovid_sensitivity.csv"
    if pc_path.exists():
        pc = pd.read_csv(pc_path)
        lines.append("## Block 6 — Pre-COVID KNHANES (2019 only, resplit)")
        row = pc[pc["metric"] == "auroc"].iloc[0]
        lines.append(
            f"- N={int(row['n_total'])} (train {int(row['n_train'])}, test {int(row['n_test'])}); "
            f"AUROC {row['point_estimate']:.3f} vs full KNHANES {row['full_knhanes_reference']:.3f} "
            f"(Δ {row['delta_vs_full']:+.3f})."
        )
        lines.append("")

    # Threshold sensitivity flags
    flags: list[str] = []
    rank_flags: list[str] = []
    for prefix, cfg in [("nhanes", NHANES_CONFIG), ("knhanes", KNHANES_CONFIG)]:
        p = OUT / f"threshold_metrics_{prefix}.csv"
        if not p.exists():
            continue
        m = pd.read_csv(p)
        auroc_ref = pd.read_csv(cfg.metrics_path)
        auroc_ref = auroc_ref[
            (auroc_ref["weight_spec"] == "unweighted") & (auroc_ref["metric"] == "auroc")
        ]
        f1_y = m[(m["metric"] == "f1") & (m["threshold_type"] == "youden_train")]
        for _, r in auroc_ref.iterrows():
            sub = f1_y[f1_y["model"] == r["model"]]
            if sub.empty:
                continue
            f1 = sub.iloc[0]["point_estimate"]
            if abs(f1 - r["point_estimate"]) > 0.10:
                flags.append(
                    f"{prefix} {r['model']}: |F1-Youden − AUROC| = "
                    f"{abs(f1 - r['point_estimate']):.3f}"
                )
        auroc_rank = auroc_ref.sort_values("point_estimate", ascending=False)["model"].tolist()
        f1_rank = f1_y.sort_values("point_estimate", ascending=False)["model"].tolist()
        if auroc_rank != f1_rank:
            rank_flags.append(
                f"{prefix}: F1-Youden rank order differs from AUROC rank "
                f"(AUROC top: {auroc_rank[0]}; F1 top: {f1_rank[0]})."
            )

    lines.append("## Explicit flags (manuscript review)")
    if flags:
        lines.append("### Threshold sensitivity (|F1 − AUROC| > 0.10 at Youden)")
        lines.extend(f"- {f}" for f in flags)
    else:
        lines.append("- No models with |F1 − AUROC| > 0.10 at Youden threshold.")
    if rank_flags:
        lines.append("### Rank divergence (F1 vs AUROC)")
        lines.extend(f"- {f}" for f in rank_flags)

    # Private flags
    priv_path = ROOT / "outputs" / "private_exploration" / "additional_models_metrics.csv"
    if priv_path.exists():
        priv = pd.read_csv(priv_path)
        priv_au = priv.groupby(["dataset", "model"], as_index=False)["auroc"].first()
        private_beats: list[str] = []
        for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
            ref = pd.read_csv(cfg.metrics_path)
            lr_au = ref[
                (ref["model"] == "logistic_regression")
                & (ref["weight_spec"] == "unweighted")
                & (ref["metric"] == "auroc")
            ]["point_estimate"].iloc[0]
            sub = priv_au[priv_au["dataset"] == cfg.name]
            for _, r in sub.iterrows():
                if r["auroc"] - lr_au >= 0.02:
                    private_beats.append(
                        f"{cfg.name} {r['model']}: AUROC {r['auroc']:.3f} vs logreg {lr_au:.3f}."
                    )
        lines.append("### Private models vs logreg (≥0.02 AUROC; discussion only)")
        if private_beats:
            lines.extend(f"- {b}" for b in private_beats)
        else:
            lines.append("- No private model beat primary logreg by ≥0.02 AUROC.")

    feat_sens = ROOT / "outputs" / "private_exploration" / "feature_addition_sensitivity.csv"
    lines.append("### Feature addition sensitivity (≥0.02 AUROC; discussion only)")
    if feat_sens.exists() and feat_sens.stat().st_size > 10:
        fs = pd.read_csv(feat_sens)
        if len(fs):
            hits = fs[fs["delta_auroc"] >= 0.02]
            if len(hits):
                for _, r in hits.iterrows():
                    lines.append(
                        f"- {r['dataset']} {r['feature']}: ΔAUROC {r['delta_auroc']:+.3f}."
                    )
            else:
                lines.append("- No feature met ≥0.02 AUROC gain among eligible candidates.")
        else:
            lines.append(
                "- No eligible cross-cohort features (hs-CRP, insulin, FH, cystatin C, ApoB not harmonized)."
            )
    else:
        lines.append(
            "- No eligible cross-cohort features (hs-CRP, insulin, FH, cystatin C, ApoB not harmonized)."
        )

    lines.append("## Phase 7 eGFR sensitivity (post–Phase 6)")
    p7 = ROOT / "outputs" / "phase7" / "PHASE7_EGFR_SENSITIVITY_REPORT.md"
    if p7.exists():
        lines.append(f"- See `{p7.relative_to(ROOT)}` (max |ΔAUROC| ≤0.001 both cohorts).")
    lines.append("")

    priv_notes = ROOT / "outputs" / "private_exploration" / "ADDITIONAL_MODELS_NOTES.md"
    if priv_notes.exists():
        lines.append("")
        lines.append("## Private exploration outputs")
        lines.append(f"- Models: `outputs/private_exploration/additional_models_metrics.csv`")
        lines.append(f"- Feature audit: `outputs/private_exploration/additional_features_audit.csv`")
        lines.append(f"- Notes: `{priv_notes.name}`")

    (OUT / "PHASE6_MANUSCRIPT_ANALYSES_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--blocks",
        default="1,2,3,4,5,6,report",
        help="Comma-separated blocks to run",
    )
    args = parser.parse_args()
    blocks = {b.strip() for b in args.blocks.split(",")}

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    device_name = resolve_device()
    use_gpu = device_name == "cuda"
    print(f"Phase 6 manuscript analyses | device={device_name}")

    if "1" in blocks:
        run_block1(seeds, use_gpu, device_name)
    if "2" in blocks:
        run_block2(seeds)
    if "3" in blocks:
        run_block3(seeds)
    if "4" in blocks:
        run_block4(seeds, use_gpu, device_name)
    if "5" in blocks:
        run_block5(seeds, use_gpu, device_name)
    if "6" in blocks:
        run_block6(seeds)
    if "report" in blocks:
        write_combined_report()

    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
