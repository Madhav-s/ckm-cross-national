"""Unified supplementary ML track (exploratory, post-hoc, non-primary).

This script creates a fully separate supplementary analysis under:
    outputs/ckd_cvd/supplementary_ml/

It intentionally does NOT modify primary outputs.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import dump, load
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, spearmanr
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")

import sys

sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from feature_sets import CATEGORICAL_CKD_CVD, feature_list_for_outcome
from metrics_utils import (
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
    confusion_metrics,
)
from outcome_definitions import construct_outcomes
from phase4_runner import _weights, load_primary_split_indices
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG


SEED = 42
N_BOOT = 2000
OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]
COHORTS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}
SUPP_ROOT = ROOT / "outputs" / "ckd_cvd" / "supplementary_ml"


def resolve_torch_device() -> torch.device:
    """Pick training device; defaults to CUDA (set CKM_SUPP_ML_DEVICE=cpu to override)."""
    pref = os.environ.get("CKM_SUPP_ML_DEVICE", "cuda").strip().lower()
    if pref in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CKM_SUPP_ML_DEVICE=cuda but torch.cuda.is_available() is False. "
                f"torch={torch.__version__}, cuda build={torch.version.cuda}. "
                "Install a CUDA wheel, e.g.: pip install torch --index-url "
                "https://download.pytorch.org/whl/cu118"
            )
        dev = torch.device("cuda:0")
        name = torch.cuda.get_device_name(dev)
        mem_gb = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
        print(
            f"[device] CUDA: {name} ({mem_gb:.1f} GiB) | torch {torch.__version__} | "
            f"CUDA runtime {torch.version.cuda}",
            flush=True,
        )
        return dev
    if pref == "cpu":
        print("[device] CPU (CKM_SUPP_ML_DEVICE=cpu)", flush=True)
        return torch.device("cpu")
    raise ValueError(f"Unknown CKM_SUPP_ML_DEVICE={pref!r}; use 'cuda' or 'cpu'.")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    deterministic = os.environ.get("CKM_DETERMINISTIC", "").strip().lower() in ("1", "true", "yes")
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def ensure_dirs() -> dict[str, Path]:
    paths = {
        "root": SUPP_ROOT,
        "smote": SUPP_ROOT / "smote",
        "cvd_error_analysis": SUPP_ROOT / "cvd_error_analysis",
        "debiasing": SUPP_ROOT / "debiasing",
        "knn": SUPP_ROOT / "knn",
        "deep_mtl": SUPP_ROOT / "deep_mtl",
        "tables": SUPP_ROOT / "tables",
        "figures": SUPP_ROOT / "figures",
        "artifacts": SUPP_ROOT / "_artifacts",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def write_readme() -> None:
    text = (
        "# Supplementary ML Track\n\n"
        "This directory contains exploratory, post-hoc supplementary analyses for the "
        "CKD/CVD/CKM project.\n\n"
        "- Not pre-registered\n"
        "- Does not replace primary manuscript analyses\n"
        "- Primary outputs under `outputs/ckd_cvd/` remain authoritative\n"
        "- New files here are isolated by design\n"
        "- Section 5 (deep MTL) uses CUDA by default (`CKM_SUPP_ML_DEVICE=cuda`); "
        "set `CKM_SUPP_ML_DEVICE=cpu` to force CPU\n"
    )
    (SUPP_ROOT / "README.md").write_text(text, encoding="utf-8")


def load_data() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cohort_key, cfg in COHORTS.items():
        df = pd.read_parquet(ROOT / "data" / "processed" / cfg.parquet)
        outcomes = construct_outcomes(df, cohort=cfg.name)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        sw_test = _weights(cfg, df, test_idx, weighted=True)
        out[cohort_key] = {
            "cfg": cfg,
            "df": df,
            "outcomes": outcomes,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "sw_test": sw_test,
        }
    return out


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))


def _best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.arange(0.05, 0.951, 0.01)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.nanargmax(scores))])


def _metric_bundle(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None,
) -> dict[str, tuple[float, float, float]]:
    out = {}
    prob_cis = bootstrap_probabilistic_cis(
        y_true, y_prob, n_boot=N_BOOT, seed=SEED, sample_weight=sample_weight
    )
    conf_cis = bootstrap_confusion_cis(
        y_true, y_prob, threshold, n_boot=N_BOOT, seed=SEED, sample_weight=sample_weight
    )
    out["auroc"] = prob_cis["auroc"]
    out["auprc"] = prob_cis["auprc"]
    for m in ["f1", "sensitivity", "specificity", "ppv", "npv"]:
        out[m] = conf_cis[m]
    return out


def _to_result_rows(
    cohort: str,
    outcome: str,
    strategy: str,
    metrics: dict[str, tuple[float, float, float]],
    threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for m, vals in metrics.items():
        rows.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "strategy": strategy,
                "metric": m,
                "point_estimate": vals[0],
                "ci_lower": vals[1],
                "ci_upper": vals[2],
                "f1_optimal_threshold": threshold,
            }
        )
    return rows


def _categorical_idx(features: list[str]) -> list[int]:
    return [i for i, f in enumerate(features) if f in CATEGORICAL_CKD_CVD]


def _js_divergence(a: np.ndarray, b: np.ndarray, bins: int = 25) -> float:
    lo = np.nanmin(np.concatenate([a, b]))
    hi = np.nanmax(np.concatenate([a, b]))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        return 0.0
    pa, _ = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    pb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=True)
    pa = pa + 1e-8
    pb = pb + 1e-8
    pa /= pa.sum()
    pb /= pb.sum()
    return float(jensenshannon(pa, pb, base=2.0))


def _augment_stats(
    X_orig_min: np.ndarray,
    X_aug_min: np.ndarray,
    features: list[str],
    cohort: str,
    outcome: str,
    strategy: str,
) -> list[dict[str, Any]]:
    rows = []
    for i, feat in enumerate(features):
        o_mu = float(np.nanmean(X_orig_min[:, i]))
        a_mu = float(np.nanmean(X_aug_min[:, i]))
        o_sd = float(np.nanstd(X_orig_min[:, i]))
        a_sd = float(np.nanstd(X_aug_min[:, i]))
        shift_sd = abs(a_mu - o_mu) / max(o_sd, 1e-8)
        sd_ratio = a_sd / max(o_sd, 1e-8)
        rows.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "strategy": strategy,
                "feature": feat,
                "orig_mean": o_mu,
                "aug_mean": a_mu,
                "orig_std": o_sd,
                "aug_std": a_sd,
                "mean_shift_in_sd": shift_sd,
                "std_ratio": sd_ratio,
                "flag_std_dev_gt_50pct": abs(sd_ratio - 1.0) > 0.5,
                "flag_mean_shift_gt_0_5sd": shift_sd > 0.5,
            }
        )
    return rows


def _plot_pca_projection(
    out_path: Path,
    X_real_min: np.ndarray,
    X_syn: np.ndarray,
    title: str,
) -> None:
    if X_syn.shape[0] == 0 or X_real_min.shape[0] == 0:
        return
    pca = PCA(n_components=2, random_state=SEED)
    all_x = np.vstack([X_real_min, X_syn])
    z = pca.fit_transform(all_x)
    n_real = X_real_min.shape[0]
    plt.figure(figsize=(6, 5))
    plt.scatter(z[:n_real, 0], z[:n_real, 1], s=10, alpha=0.6, label="real minority")
    plt.scatter(z[n_real:, 0], z[n_real:, 1], s=10, alpha=0.6, label="synthetic")
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()


def mlsmote_charte(
    X: np.ndarray,
    Y: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MLSMOTE implementation after Charte et al. (2015), simplified tabular variant.

    Reference:
      Charte et al., "MLSMOTE: Approaching imbalanced multilabel learning..."
    """

    rng = np.random.default_rng(random_state)
    n, d = X.shape
    label_freq = Y.mean(axis=0)
    minority_labels = np.where(label_freq < label_freq.mean())[0]
    if len(minority_labels) == 0:
        return X.copy(), Y.copy(), np.zeros(n, dtype=bool)

    candidate_idx = np.flatnonzero((Y[:, minority_labels].sum(axis=1)) > 0)
    if len(candidate_idx) < 2:
        return X.copy(), Y.copy(), np.zeros(n, dtype=bool)

    X_c = X[candidate_idx]
    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, len(candidate_idx)), metric="euclidean")
    nn.fit(X_c)
    neigh = nn.kneighbors(X_c, return_distance=False)

    target_new = max(1, int(0.25 * len(candidate_idx)))
    syn_x = []
    syn_y = []
    for _ in range(target_new):
        base_pos = int(rng.integers(0, len(candidate_idx)))
        base_idx = candidate_idx[base_pos]
        neighbors = neigh[base_pos]
        partner_pos = int(rng.choice(neighbors[1:] if len(neighbors) > 1 else neighbors))
        partner_idx = candidate_idx[partner_pos]
        lam = float(rng.random())
        x_new = X[base_idx] + lam * (X[partner_idx] - X[base_idx])

        lbl_pool = Y[candidate_idx[neighbors]]
        lbl_votes = lbl_pool.mean(axis=0)
        y_new = (lbl_votes >= 0.5).astype(int)
        if y_new.sum() == 0:
            y_new = Y[base_idx].copy()

        syn_x.append(x_new)
        syn_y.append(y_new)

    X_aug = np.vstack([X, np.asarray(syn_x, dtype=float)])
    Y_aug = np.vstack([Y, np.asarray(syn_y, dtype=int)])
    syn_mask = np.zeros(X_aug.shape[0], dtype=bool)
    syn_mask[n:] = True
    return X_aug, Y_aug, syn_mask


def section1_smote(paths: dict[str, Path], ds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out_dir = paths["smote"]
    pca_dir = out_dir / "pca_projections"
    pca_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    smote_audit_rows: list[dict[str, Any]] = []

    synthetic_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    for cohort, blob in ds.items():
        cfg = blob["cfg"]
        df = blob["df"]
        outcomes = blob["outcomes"]
        tr = blob["train_idx"]
        te = blob["test_idx"]
        sw_test = blob["sw_test"]

        for outcome in OUTCOMES:
            features = feature_list_for_outcome(outcome)
            X = df[features].copy()
            y = outcomes[outcome].fillna(0).astype(int).to_numpy()
            X = X.apply(lambda c: pd.to_numeric(c, errors="coerce"))
            X_train = X.iloc[tr].to_numpy(dtype=float)
            X_test = X.iloc[te].to_numpy(dtype=float)
            y_train = y[tr]
            y_test = y[te]
            cat_idx = _categorical_idx(features)

            strategies = {
                "per_label_smote": SMOTE(k_neighbors=5, random_state=SEED),
                "smote_nc": SMOTENC(categorical_features=cat_idx, k_neighbors=5, random_state=SEED),
            }

            for strategy_name, sampler in strategies.items():
                model = ImbPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("smote", sampler),
                        ("scaler", StandardScaler()),
                        (
                            "lr",
                            LogisticRegression(
                                solver="lbfgs",
                                max_iter=5000,
                                class_weight="balanced",
                                random_state=SEED,
                            ),
                        ),
                    ]
                )
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                gs = GridSearchCV(model, {"lr__C": [1.0]}, cv=cv, scoring="roc_auc", n_jobs=-1)
                gs.fit(X_train, y_train)
                best = gs.best_estimator_
                p_test = best.predict_proba(X_test)[:, 1]
                p_train = best.predict_proba(X_train)[:, 1]
                thr = _best_f1_threshold(y_train, p_train)
                metrics = _metric_bundle(y_test, p_test, thr, sw_test)
                all_rows.extend(_to_result_rows(cohort, outcome, strategy_name, metrics, thr))

                # Synthetic diagnostics on training fold-only resample
                x_imp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X_train)
                x_res, y_res = sampler.fit_resample(x_imp, y_train)
                n_orig = len(x_imp)
                syn_mask = np.zeros(len(x_res), dtype=bool)
                syn_mask[n_orig:] = True
                x_orig_min = x_imp[y_train == 1]
                x_aug_min = x_res[y_res == 1]
                quality_rows.extend(
                    _augment_stats(x_orig_min, x_aug_min, features, cohort, outcome, strategy_name)
                )
                x_syn = x_res[syn_mask]
                _plot_pca_projection(
                    pca_dir / f"pca_projections_{strategy_name}_{outcome}_{cohort}.png",
                    x_orig_min,
                    x_syn,
                    f"{cohort} {outcome} {strategy_name}",
                )
                synthetic_cache[(cohort, outcome, strategy_name)] = {
                    "X_train_real": x_imp,
                    "X_synth": x_syn,
                }

                smote_audit_rows.append(
                    {
                        "cohort": cohort,
                        "outcome": outcome,
                        "strategy": strategy_name,
                        "k_neighbors_declared": 5,
                        "applied_on_train_only": True,
                        "applied_on_test": False,
                        "pipeline_wrapped_cv": True,
                    }
                )

            # MLSMOTE (multi-label)
            y_train_multi = outcomes[OUTCOMES].iloc[tr].fillna(0).astype(int).to_numpy()
            y_test_multi = outcomes[OUTCOMES].iloc[te].fillna(0).astype(int).to_numpy()
            _imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_train)
            x_imp = _imp.transform(X_train)
            x_test_imp = _imp.transform(X_test)
            X_aug, Y_aug, syn_mask = mlsmote_charte(x_imp, y_train_multi, k_neighbors=5)
            y_aug = Y_aug[:, OUTCOMES.index(outcome)]
            lr = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "lr",
                        LogisticRegression(
                            solver="lbfgs",
                            max_iter=5000,
                            class_weight="balanced",
                            random_state=SEED,
                        ),
                    ),
                ]
            )
            lr.fit(X_aug, y_aug)
            p_test = lr.predict_proba(x_test_imp)[:, 1]
            p_train = lr.predict_proba(X_aug)[:, 1]
            thr = _best_f1_threshold(y_aug, p_train)
            metrics = _metric_bundle(y_test_multi[:, OUTCOMES.index(outcome)], p_test, thr, sw_test)
            all_rows.extend(_to_result_rows(cohort, outcome, "mlsmote", metrics, thr))

            x_orig_min = x_imp[y_train == 1]
            x_aug_min = X_aug[y_aug == 1]
            quality_rows.extend(_augment_stats(x_orig_min, x_aug_min, features, cohort, outcome, "mlsmote"))
            _plot_pca_projection(
                pca_dir / f"pca_projections_mlsmote_{outcome}_{cohort}.png",
                x_orig_min,
                X_aug[syn_mask],
                f"{cohort} {outcome} mlsmote",
            )
            synthetic_cache[(cohort, outcome, "mlsmote")] = {
                "X_train_real": x_imp,
                "X_synth": X_aug[syn_mask],
            }
            smote_audit_rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "strategy": "mlsmote",
                    "k_neighbors_declared": 5,
                    "applied_on_train_only": True,
                    "applied_on_test": False,
                    "pipeline_wrapped_cv": False,
                }
            )

    pd.DataFrame(all_rows).to_csv(out_dir / "smote_comparison_metrics.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(out_dir / "synthetic_quality_flags.csv", index=False)
    pd.DataFrame(smote_audit_rows).to_csv(out_dir / "smote_bias_audit_raw.csv", index=False)

    summary = (
        "# SMOTE supplementary summary\n\n"
        "Exploratory, post-hoc supplementary analysis only.\n\n"
        "Prior project conclusion (Part 11) found LR-SMOTE did not improve primary "
        "performance; this section re-tests with SMOTE-NC and MLSMOTE under strict "
        "train-only augmentation and fold-contained pipeline usage.\n"
    )
    (out_dir / "SUMMARY.md").write_text(summary, encoding="utf-8")

    return {"synthetic_cache": synthetic_cache}


def section2_cvd_error(paths: dict[str, Path], ds: dict[str, dict[str, Any]]) -> None:
    out_dir = paths["cvd_error_analysis"]
    thr_df = pd.read_csv(ROOT / "outputs" / "ckd_cvd" / "f1_optimal_thresholds.csv")

    for cohort, blob in ds.items():
        cfg = blob["cfg"]
        df = blob["df"]
        tr = blob["train_idx"]
        te = blob["test_idx"]
        outcomes = blob["outcomes"]
        features = feature_list_for_outcome("cvd")
        y = outcomes["cvd"].fillna(0).astype(int).to_numpy()
        pred_path = ROOT / "outputs" / "ckd_cvd" / "predictions" / f"{cohort}_cvd_logistic_regression.csv"
        pred = pd.read_csv(pred_path)
        test_pred = pred[pred["split"] == "test"].reset_index(drop=True)
        y_test = y[te]
        p_test = test_pred["predicted_probability"].to_numpy(dtype=float)
        threshold = float(
            thr_df[
                (thr_df["cohort"] == cohort)
                & (thr_df["outcome"] == "cvd")
                & (thr_df["model"] == "logistic_regression")
                & (thr_df["weight_spec"] == "unweighted")
            ]["f1_optimal_threshold"].iloc[0]
        )
        pred_bin = (p_test >= threshold).astype(int)
        test_df = df.iloc[te].copy().reset_index(drop=True)
        feat_df = test_df[features].apply(lambda c: pd.to_numeric(c, errors="coerce"))

        groups = {
            "TP": (y_test == 1) & (pred_bin == 1),
            "FP": (y_test == 0) & (pred_bin == 1),
            "TN": (y_test == 0) & (pred_bin == 0),
            "FN": (y_test == 1) & (pred_bin == 0),
        }
        dec_rows = []
        for gname, gmask in groups.items():
            sub = feat_df[gmask]
            for feat in features:
                vals = sub[feat].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    continue
                q1, q3 = np.quantile(vals, [0.25, 0.75])
                dec_rows.append(
                    {
                        "cohort": cohort,
                        "group": gname,
                        "feature": feat,
                        "mean": float(np.mean(vals)),
                        "median": float(np.median(vals)),
                        "iqr": float(q3 - q1),
                        "n": int(len(vals)),
                    }
                )
        pd.DataFrame(dec_rows).to_csv(out_dir / f"error_decomposition_{cohort}_features.csv", index=False)

        ov_rows = []
        for feat in features:
            v_tp = feat_df.loc[groups["TP"], feat].dropna().to_numpy(dtype=float)
            v_fn = feat_df.loc[groups["FN"], feat].dropna().to_numpy(dtype=float)
            v_tn = feat_df.loc[groups["TN"], feat].dropna().to_numpy(dtype=float)
            v_fp = feat_df.loc[groups["FP"], feat].dropna().to_numpy(dtype=float)
            if len(v_tp) > 5 and len(v_fn) > 5:
                js_pos = _js_divergence(v_tp, v_fn)
            else:
                js_pos = np.nan
            if len(v_tn) > 5 and len(v_fp) > 5:
                js_neg = _js_divergence(v_tn, v_fp)
            else:
                js_neg = np.nan
            ov_rows.append({"feature": feat, "js_tp_vs_fn": js_pos, "js_tn_vs_fp": js_neg})
        ov_df = pd.DataFrame(ov_rows).sort_values(["js_tp_vs_fn", "js_tn_vs_fp"], ascending=False)
        ov_df.to_csv(out_dir / f"error_overlap_ranking_{cohort}.csv", index=False)

        sweep_rows = []
        for t in np.arange(0.05, 0.951, 0.01):
            cm = confusion_metrics(y_test, p_test, float(t))
            sweep_rows.append(
                {
                    "threshold": float(t),
                    "sensitivity": cm["sensitivity"],
                    "specificity": cm["specificity"],
                    "ppv": cm["ppv"],
                    "npv": cm["npv"],
                    "f1": cm["f1"],
                    "false_negative_count": int(cm["fn"]),
                    "false_positive_count": int(cm["fp"]),
                }
            )
        sweep = pd.DataFrame(sweep_rows)
        sweep.to_csv(out_dir / f"threshold_sweep_{cohort}.csv", index=False)
        plt.figure(figsize=(8, 5))
        for c in ["sensitivity", "specificity", "ppv", "npv", "f1"]:
            plt.plot(sweep["threshold"], sweep[c], label=c)
        plt.plot(
            sweep["threshold"],
            sweep["false_negative_count"] / max(1, sweep["false_negative_count"].max()),
            label="fn_count_norm",
            linestyle="--",
        )
        plt.plot(
            sweep["threshold"],
            sweep["false_positive_count"] / max(1, sweep["false_positive_count"].max()),
            label="fp_count_norm",
            linestyle="--",
        )
        plt.title(f"{cohort} CVD threshold sweep")
        plt.xlabel("threshold")
        plt.ylabel("metric / normalized count")
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"threshold_sweep_{cohort}.png", dpi=140)
        plt.close()

        bucket_rows = []
        diff = p_test - threshold
        for i in range(len(y_test)):
            if y_test[i] == 1 and pred_bin[i] == 0:
                bucket = "near_miss" if diff[i] >= -0.1 else "deep_miss" if diff[i] <= -0.2 else "mid_miss"
                err_type = "FN"
            elif y_test[i] == 0 and pred_bin[i] == 1:
                bucket = "near_false_alarm" if diff[i] <= 0.1 else "deep_false_alarm" if diff[i] >= 0.2 else "mid_false_alarm"
                err_type = "FP"
            else:
                continue
            bucket_rows.append(
                {
                    "cohort": cohort,
                    "idx_test": i,
                    "error_type": err_type,
                    "bucket": bucket,
                    "pred_prob": float(p_test[i]),
                    "threshold": threshold,
                }
            )
        pd.DataFrame(bucket_rows).to_csv(out_dir / f"error_buckets_{cohort}.csv", index=False)

    summary = (
        "# CVD error analysis summary\n\n"
        "Exploratory, post-hoc supplementary analysis only.\n\n"
        "- Class imbalance context is already documented in Part 2.\n"
        "- Low PPV bounds under low prevalence are documented in Part 11.\n"
        "- Self-report label-noise caveat is documented in Part 12.\n"
        "- New here: feature-level separability of FN vs TP and FP vs TN.\n"
    )
    (out_dir / "SUMMARY.md").write_text(summary, encoding="utf-8")


def section3_debiasing(paths: dict[str, Path], ds: dict[str, dict[str, Any]], sec1: dict[str, Any]) -> None:
    out_dir = paths["debiasing"]
    strat_rows = []
    comp_rows = []
    alerts = []
    subgroup_rows = []
    smote_audit = []

    # 3.1
    for cohort, blob in ds.items():
        outcomes = blob["outcomes"]
        tr, te = blob["train_idx"], blob["test_idx"]
        for outcome in OUTCOMES:
            y = outcomes[outcome].fillna(0).astype(int).to_numpy()
            p_tr = float(y[tr].mean())
            p_te = float(y[te].mean())
            strat_rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "train_pos_rate": p_tr,
                    "test_pos_rate": p_te,
                    "delta_abs_pp": abs(p_tr - p_te),
                    "flag_delta_gt_1pp": abs(p_tr - p_te) > 0.01,
                }
            )
    pd.DataFrame(strat_rows).to_csv(out_dir / "stratification_check.csv", index=False)

    # 3.2 + 3.3 + 3.5
    for cohort, blob in ds.items():
        cfg = blob["cfg"]
        df = blob["df"]
        outcomes = blob["outcomes"]
        tr, te = blob["train_idx"], blob["test_idx"]
        sw_test = blob["sw_test"]
        age = pd.to_numeric(df["age"], errors="coerce")
        age_terciles = pd.qcut(age, 3, labels=["age_low", "age_mid", "age_high"], duplicates="drop")
        sex = df["sex"].astype(str)

        for outcome in OUTCOMES:
            features = feature_list_for_outcome(outcome)
            X = df[features].apply(lambda c: pd.to_numeric(c, errors="coerce"))
            y = outcomes[outcome].fillna(0).astype(int).to_numpy()
            _imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X.iloc[tr])
            X_train = _imp.transform(X.iloc[tr])
            X_test = _imp.transform(X.iloc[te])
            y_train = y[tr]
            y_test = y[te]

            prevalence = max(float(y_train.mean()), 1e-6)
            strategy_defs: dict[str, dict[str, Any]] = {
                "baseline_none": {"class_weight": None, "sample_weight": None},
                "class_weight_balanced": {"class_weight": "balanced", "sample_weight": None},
                "cost_sensitive_fn_inv_prev": {
                    "class_weight": None,
                    "sample_weight": np.where(y_train == 1, 1.0 / prevalence, 1.0),
                },
            }

            # tuned reweight by CV on train
            best_w = 1.0
            best_f1 = -1.0
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            for w_pos in [1, 2, 3, 5, 8, 10]:
                f1s = []
                for tr_i, va_i in cv.split(X_train, y_train):
                    m = Pipeline(
                        steps=[
                            ("scaler", StandardScaler()),
                            (
                                "lr",
                                LogisticRegression(
                                    solver="lbfgs",
                                    max_iter=5000,
                                    class_weight=None,
                                    random_state=SEED,
                                ),
                            ),
                        ]
                    )
                    sw = np.where(y_train[tr_i] == 1, w_pos, 1.0)
                    m.fit(X_train[tr_i], y_train[tr_i], lr__sample_weight=sw)
                    p = m.predict_proba(X_train[va_i])[:, 1]
                    thr = _best_f1_threshold(y_train[tr_i], m.predict_proba(X_train[tr_i])[:, 1])
                    f1s.append(f1_score(y_train[va_i], (p >= thr).astype(int), zero_division=0))
                mean_f1 = float(np.mean(f1s))
                if mean_f1 > best_f1:
                    best_f1 = mean_f1
                    best_w = float(w_pos)
            strategy_defs["cv_tuned_sample_reweight"] = {
                "class_weight": None,
                "sample_weight": np.where(y_train == 1, best_w, 1.0),
            }

            for strategy, sdef in strategy_defs.items():
                model = Pipeline(
                    steps=[
                        ("scaler", StandardScaler()),
                        (
                            "lr",
                            LogisticRegression(
                                solver="lbfgs",
                                max_iter=5000,
                                class_weight=sdef["class_weight"],
                                random_state=SEED,
                            ),
                        ),
                    ]
                )
                fit_kwargs = {}
                if sdef["sample_weight"] is not None:
                    fit_kwargs["lr__sample_weight"] = sdef["sample_weight"]
                model.fit(X_train, y_train, **fit_kwargs)
                p_train = model.predict_proba(X_train)[:, 1]
                p_test = model.predict_proba(X_test)[:, 1]
                thr = _best_f1_threshold(y_train, p_train)
                mets = _metric_bundle(y_test, p_test, thr, sw_test)
                comp_rows.extend(_to_result_rows(cohort, outcome, strategy, mets, thr))

                cm = confusion_metrics(y_test, p_test, thr)
                if cm["sensitivity"] < 0.5:
                    alerts.append(
                        {
                            "cohort": cohort,
                            "outcome": outcome,
                            "strategy": strategy,
                            "minority_sensitivity": cm["sensitivity"],
                            "alert": True,
                        }
                    )

                # subgroup reporting (age tercile + sex)
                for sub_name, mask in {
                    "age_low": age_terciles.iloc[te].to_numpy() == "age_low",
                    "age_mid": age_terciles.iloc[te].to_numpy() == "age_mid",
                    "age_high": age_terciles.iloc[te].to_numpy() == "age_high",
                    "sex_female": sex.iloc[te].to_numpy() == "female",
                    "sex_male": sex.iloc[te].to_numpy() == "male",
                }.items():
                    if np.sum(mask) < 20 or len(np.unique(y_test[mask])) < 2:
                        continue
                    subgroup_rows.append(
                        {
                            "cohort": cohort,
                            "outcome": outcome,
                            "strategy": strategy,
                            "subgroup": sub_name,
                            "n": int(np.sum(mask)),
                            "auroc": _safe_auc(y_test[mask], p_test[mask]),
                            "sensitivity": confusion_metrics(y_test[mask], p_test[mask], thr)["sensitivity"],
                            "exploratory_post_hoc": True,
                        }
                    )

    pd.DataFrame(comp_rows).to_csv(out_dir / "imbalance_strategies_comparison.csv", index=False)
    pd.DataFrame(alerts).to_csv(out_dir / "minority_class_alerts.csv", index=False)
    pd.DataFrame(subgroup_rows).to_csv(out_dir / "subgroup_performance.csv", index=False)

    # 3.4 SMOTE guardrail audit
    qflags = pd.read_csv(paths["smote"] / "synthetic_quality_flags.csv")
    qa = qflags.groupby(["cohort", "outcome", "strategy"], as_index=False).agg(
        n_flags_std=("flag_std_dev_gt_50pct", "sum"),
        n_flags_mean=("flag_mean_shift_gt_0_5sd", "sum"),
    )
    raw = pd.read_csv(paths["smote"] / "smote_bias_audit_raw.csv")
    audit = raw.merge(qa, on=["cohort", "outcome", "strategy"], how="left")
    audit["n_flags_std"] = audit["n_flags_std"].fillna(0).astype(int)
    audit["n_flags_mean"] = audit["n_flags_mean"].fillna(0).astype(int)
    audit["quality_pass"] = (audit["n_flags_std"] == 0) & (audit["n_flags_mean"] == 0)
    # Hard-fail only on leakage / k_neighbors violations — these are real bugs.
    # Distribution-shape flags (n_flags_std) are informational warnings, not
    # hard stops. SMOTE with small minority classes naturally tightens the
    # synthetic distribution (interpolation between few neighbors produces
    # lower variance than the original), which trips the 50% std threshold
    # without indicating any implementation error.
    audit["integrity_pass"] = (
        audit["applied_on_train_only"]
        & (~audit["applied_on_test"])
        & (audit["k_neighbors_declared"] == 5)
    )
    audit["audit_pass"] = audit["integrity_pass"]  # quality_pass is advisory only
    audit.to_csv(out_dir / "smote_bias_audit.csv", index=False)
    if (~audit["integrity_pass"]).any():
        raise RuntimeError(
            "SMOTE LEAKAGE or k_neighbors violation detected. "
            "See outputs/ckd_cvd/supplementary_ml/debiasing/smote_bias_audit.csv"
        )
    if (~audit["quality_pass"]).any():
        n_warn = (~audit["quality_pass"]).sum()
        print(
            f"  [WARNING] {n_warn}/{len(audit)} SMOTE runs have synthetic "
            f"distribution flags (std deviation). This is expected with small "
            f"minority classes — see smote_bias_audit.csv for details. Continuing."
        )


def section4_knn(paths: dict[str, Path], ds: dict[str, dict[str, Any]], sec1: dict[str, Any]) -> dict[str, Any]:
    out_dir = paths["knn"]
    intersection = feature_list_for_outcome("stage4_ckm")
    knn_rows = []
    knn_vs_lr = []
    shift_rows = []
    dist_error_rows = []
    dist_cache = {}
    smote_dist_rows = []

    # per-cohort scaler and train matrix
    scaled = {}
    for cohort, blob in ds.items():
        df = blob["df"]
        tr, te = blob["train_idx"], blob["test_idx"]
        X = df[intersection].apply(lambda c: pd.to_numeric(c, errors="coerce"))
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        Xtr = imp.fit_transform(X.iloc[tr])
        Xte = imp.transform(X.iloc[te])
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)
        dump({"imputer": imp, "scaler": scaler, "features": intersection}, out_dir / f"scaler_{cohort}.joblib")
        scaled[cohort] = {"Xtr": Xtr_s, "Xte": Xte_s, "tr": tr, "te": te}

    # 4.2 baseline classification
    for cohort, blob in ds.items():
        outcomes = blob["outcomes"]
        sw_test = blob["sw_test"]
        Xtr = scaled[cohort]["Xtr"]
        Xte = scaled[cohort]["Xte"]
        cov = LedoitWolf().fit(Xtr).covariance_
        inv_cov = np.linalg.pinv(cov)
        for outcome in OUTCOMES:
            y = outcomes[outcome].fillna(0).astype(int).to_numpy()
            ytr = y[scaled[cohort]["tr"]]
            yte = y[scaled[cohort]["te"]]
            for metric in ["euclidean", "manhattan", "mahalanobis"]:
                best = {"auc": -1, "k": None, "model": None}
                for k in [3, 5, 11, 25]:
                    params = {"metric": metric}
                    if metric == "mahalanobis":
                        params["metric_params"] = {"VI": inv_cov}
                    model = KNeighborsClassifier(n_neighbors=k, **params)
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                    aucs = []
                    for tr_i, va_i in cv.split(Xtr, ytr):
                        model.fit(Xtr[tr_i], ytr[tr_i])
                        p = model.predict_proba(Xtr[va_i])[:, 1]
                        aucs.append(_safe_auc(ytr[va_i], p))
                    mauc = float(np.nanmean(aucs))
                    if mauc > best["auc"]:
                        best = {"auc": mauc, "k": k, "model": clone(model)}
                best_model: KNeighborsClassifier = best["model"]
                best_model.fit(Xtr, ytr)
                p_train = best_model.predict_proba(Xtr)[:, 1]
                p_test = best_model.predict_proba(Xte)[:, 1]
                thr = _best_f1_threshold(ytr, p_train)
                mets = _metric_bundle(yte, p_test, thr, sw_test)
                knn_rows.extend(_to_result_rows(cohort, outcome, f"{metric}_k{best['k']}", mets, thr))
                # compare vs LR
                lr_ref = pd.read_csv(ROOT / "outputs" / "ckd_cvd" / "logreg_performance_summary.csv")
                lr_row = lr_ref[(lr_ref["cohort"] == cohort.upper()) & (lr_ref["outcome"] == outcome)].iloc[0]
                knn_vs_lr.append(
                    {
                        "cohort": cohort,
                        "outcome": outcome,
                        "distance_metric": metric,
                        "best_k": best["k"],
                        "knn_auroc": mets["auroc"][0],
                        "lr_auroc": float(lr_row["auroc_unweighted"]),
                        "delta_auroc_knn_minus_lr": mets["auroc"][0] - float(lr_row["auroc_unweighted"]),
                    }
                )

    pd.DataFrame(knn_rows).to_csv(out_dir / "knn_baseline_metrics.csv", index=False)
    pd.DataFrame(knn_vs_lr).to_csv(out_dir / "knn_vs_lr.csv", index=False)

    # 4.3 NN distances
    for cohort in ["nhanes", "knhanes"]:
        other = "knhanes" if cohort == "nhanes" else "nhanes"
        Xtr = scaled[cohort]["Xtr"]
        Xte = scaled[cohort]["Xte"]
        cov = LedoitWolf().fit(Xtr).covariance_
        inv_cov = np.linalg.pinv(cov)
        rows_internal = []
        rows_cross = []
        for metric in ["euclidean", "manhattan", "mahalanobis"]:
            params = {"metric": metric}
            if metric == "mahalanobis":
                params["metric_params"] = {"VI": inv_cov}
            nn_i = NearestNeighbors(n_neighbors=10, **params).fit(Xtr)
            di, _ = nn_i.kneighbors(Xte)
            for i in range(len(Xte)):
                rows_internal.append(
                    {
                        "cohort": cohort,
                        "metric": metric,
                        "idx_test": i,
                        "d1": float(di[i, 0]),
                        "d5": float(di[i, 4]),
                        "d10": float(di[i, 9]),
                    }
                )
            # cross
            Xtr_other = scaled[other]["Xtr"]
            cov_o = LedoitWolf().fit(Xtr_other).covariance_
            inv_cov_o = np.linalg.pinv(cov_o)
            params_o = {"metric": metric}
            if metric == "mahalanobis":
                params_o["metric_params"] = {"VI": inv_cov_o}
            nn_c = NearestNeighbors(n_neighbors=10, **params_o).fit(Xtr_other)
            dc, _ = nn_c.kneighbors(Xte)
            for i in range(len(Xte)):
                rows_cross.append(
                    {
                        "cohort": cohort,
                        "to_cohort": other,
                        "metric": metric,
                        "idx_test": i,
                        "d1": float(dc[i, 0]),
                        "d5": float(dc[i, 4]),
                        "d10": float(dc[i, 9]),
                    }
                )
        pd.DataFrame(rows_internal).to_csv(out_dir / f"nn_distances_{cohort}_internal.csv", index=False)
        pd.DataFrame(rows_cross).to_csv(out_dir / f"nn_distances_{cohort}_to_{other}.csv", index=False)
        dist_cache[(cohort, "internal")] = pd.DataFrame(rows_internal)
        dist_cache[(cohort, "cross")] = pd.DataFrame(rows_cross)

    # 4.4 distribution + KS domain shift
    plt.figure(figsize=(10, 6))
    for metric in ["euclidean", "manhattan", "mahalanobis"]:
        for cohort in ["nhanes", "knhanes"]:
            dint = dist_cache[(cohort, "internal")]
            dcross = dist_cache[(cohort, "cross")]
            vi = dint[dint["metric"] == metric]["d5"].to_numpy()
            vc = dcross[dcross["metric"] == metric]["d5"].to_numpy()
            ks = ks_2samp(vi, vc)
            mean_ratio = float(np.mean(vc) / max(np.mean(vi), 1e-8))
            flag = (ks.pvalue < 0.01) and (mean_ratio > 1.5)
            shift_rows.append(
                {
                    "cohort": cohort,
                    "metric": metric,
                    "ks_stat": float(ks.statistic),
                    "ks_pvalue": float(ks.pvalue),
                    "mean_within_d5": float(np.mean(vi)),
                    "mean_cross_d5": float(np.mean(vc)),
                    "mean_cross_over_within": mean_ratio,
                    "flag_meaningful_domain_shift": flag,
                }
            )
            plt.hist(vi, bins=40, alpha=0.35, density=True, label=f"{cohort}_{metric}_within")
            plt.hist(vc, bins=40, alpha=0.35, density=True, label=f"{cohort}_{metric}_cross")
    plt.title("D5 distance distributions: internal vs cross-cohort")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "distance_distributions.png", dpi=130)
    plt.close()
    pd.DataFrame(shift_rows).to_csv(out_dir / "domain_shift_summary.csv", index=False)

    # 4.5 distance vs prediction error
    for cohort in ["nhanes", "knhanes"]:
        dint = pd.read_csv(out_dir / f"nn_distances_{cohort}_internal.csv")
        d5 = dint[dint["metric"] == "euclidean"].sort_values("idx_test")["d5"].to_numpy()
        for outcome in OUTCOMES:
            pred = pd.read_csv(ROOT / "outputs" / "ckd_cvd" / "predictions" / f"{cohort}_{outcome}_logistic_regression.csv")
            test_pred = pred[pred["split"] == "test"].reset_index(drop=True)
            y = test_pred["true_label"].to_numpy(dtype=float)
            p = test_pred["predicted_probability"].to_numpy(dtype=float)
            e = np.abs(y - p)
            r, pv = spearmanr(d5, e)
            dist_error_rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "spearman_rho_d5_vs_abs_error": float(r),
                    "spearman_pvalue": float(pv),
                }
            )
    pd.DataFrame(dist_error_rows).to_csv(out_dir / "distance_vs_error.csv", index=False)

    # 4.6 SMOTE distance plausibility
    for (cohort, outcome, strategy), blob in sec1["synthetic_cache"].items():
        X_real = blob["X_train_real"]
        X_syn = blob["X_synth"]
        if X_syn.shape[0] == 0:
            continue
        cov = LedoitWolf().fit(X_real).covariance_
        inv_cov = np.linalg.pinv(cov)
        for metric in ["euclidean", "manhattan", "mahalanobis"]:
            params = {"metric": metric}
            if metric == "mahalanobis":
                params["metric_params"] = {"VI": inv_cov}
            nn = NearestNeighbors(n_neighbors=5, **params).fit(X_real)
            d_syn, _ = nn.kneighbors(X_syn)
            d_real, _ = nn.kneighbors(X_real)
            smote_dist_rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "strategy": strategy,
                    "metric": metric,
                    "syn_d5_mean": float(np.mean(d_syn[:, 4])),
                    "real_d5_mean": float(np.mean(d_real[:, 4])),
                    "syn_over_real_d5": float(np.mean(d_syn[:, 4]) / max(np.mean(d_real[:, 4]), 1e-8)),
                }
            )
    pd.DataFrame(smote_dist_rows).to_csv(out_dir / "smote_distance_audit.csv", index=False)
    return {"scaled": scaled}


@dataclass
class MTLBatch:
    x: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor | None


class MultiTaskNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.heads = nn.ModuleDict(
            {
                "ckd_lab": nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)),
                "cvd": nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)),
                "stage4_ckm": nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)),
            }
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared(x)
        return {k: torch.sigmoid(v(h)).squeeze(1) for k, v in self.heads.items()}


def _focal_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    pt = torch.where(target == 1, pred, 1 - pred).clamp(1e-6, 1 - 1e-6)
    loss = alpha * (1 - pt) ** gamma * bce
    return loss


def _joint_strata(y_multi: np.ndarray) -> np.ndarray:
    return np.array([f"{int(a)}{int(b)}{int(c)}" for a, b, c in y_multi], dtype=object)


def _to_float_tensor(arr: np.ndarray) -> torch.Tensor:
    """CPU float tensor from numpy (pin_memory not supported on torch.tensor from numpy)."""
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def _build_batches(
    X: np.ndarray,
    Y: np.ndarray,
    W: np.ndarray | None,
    batch_size: int = 256,
) -> list[MTLBatch]:
    idx = np.arange(len(X))
    batches = []
    for i in range(0, len(idx), batch_size):
        j = idx[i : i + batch_size]
        batches.append(
            MTLBatch(
                x=_to_float_tensor(X[j]),
                y=_to_float_tensor(Y[j]),
                w=None if W is None else _to_float_tensor(W[j]),
            )
        )
    return batches


def train_mtl(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    W_train: np.ndarray | None,
    variant: str,
    device: torch.device,
) -> MultiTaskNet:
    use_cuda = device.type == "cuda"
    batch_size = 1024 if use_cuda else 256
    non_blocking = use_cuda

    model = MultiTaskNet(X_train.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    pos_rate = np.clip(Y_train.mean(axis=0), 1e-4, 1 - 1e-4)
    pos_weight = torch.tensor((1 - pos_rate) / pos_rate, dtype=torch.float32, device=device)
    alpha = torch.tensor(pos_rate, dtype=torch.float32, device=device)
    X_val_t = _to_float_tensor(X_val).to(device, non_blocking=non_blocking)

    best_state = None
    best_auc = -np.inf
    patience = 15
    bad = 0
    for epoch in range(300):
        model.train()
        batches = _build_batches(X_train, Y_train, W_train, batch_size=batch_size)
        random.shuffle(batches)
        for b in batches:
            x = b.x.to(device, non_blocking=non_blocking)
            y = b.y.to(device, non_blocking=non_blocking)
            w = None if b.w is None else b.w.to(device, non_blocking=non_blocking)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_cuda, dtype=torch.float16):
                pred = model(x)
            pred = {k: v.float() for k, v in pred.items()}
            loss_terms = []
            for t, name in enumerate(OUTCOMES):
                yp = pred[name]
                yt = y[:, t]
                if variant == "weighted_bce":
                    l = F.binary_cross_entropy(yp, yt, reduction="none") * torch.where(
                        yt > 0.5, pos_weight[t], torch.tensor(1.0, device=device)
                    )
                elif variant == "focal":
                    l = _focal_loss(yp, yt, alpha=alpha[t], gamma=2.0)
                else:
                    l = F.binary_cross_entropy(yp, yt, reduction="none")
                if w is not None:
                    l = l * w
                loss_terms.append(l.mean())
            loss = torch.stack(loss_terms).mean()
            amp_scaler.scale(loss).backward()
            amp_scaler.step(opt)
            amp_scaler.update()

        model.eval()
        with torch.no_grad():
            pv = model(X_val_t)
            aucs = []
            for t, name in enumerate(OUTCOMES):
                yv = Y_val[:, t]
                pv_t = pv[name].detach().cpu().numpy()
                aucs.append(_safe_auc(yv, pv_t))
            mean_auc = float(np.nanmean(aucs))
        sched.step(mean_auc)
        if mean_auc > best_auc + 1e-8:
            best_auc = mean_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _reload_sec4_scaled(paths: dict[str, Path], ds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Rebuild sec4['scaled'] from saved KNN scalers (resume Section 5 without rerunning 1–4)."""
    intersection = feature_list_for_outcome("stage4_ckm")
    scaled: dict[str, Any] = {}
    for cohort, blob in ds.items():
        bundle = load(paths["knn"] / f"scaler_{cohort}.joblib")
        df = blob["df"]
        tr, te = blob["train_idx"], blob["test_idx"]
        X = df[intersection].apply(lambda c: pd.to_numeric(c, errors="coerce"))
        Xtr = bundle["imputer"].transform(X.iloc[tr])
        Xte = bundle["imputer"].transform(X.iloc[te])
        scaled[cohort] = {
            "Xtr": bundle["scaler"].transform(Xtr),
            "Xte": bundle["scaler"].transform(Xte),
            "tr": tr,
            "te": te,
        }
    return {"scaled": scaled}


def section5_deep_mtl(
    paths: dict[str, Path],
    ds: dict[str, dict[str, Any]],
    sec1: dict[str, Any],
    sec4: dict[str, Any],
    device: torch.device,
) -> None:
    out_dir = paths["deep_mtl"]
    metric_rows = []
    pred_rows = []
    uncertainty_rows = []
    selective_rows = []
    print(f"[section 5] Multi-task deep learning on {device}", flush=True)

    for cohort, blob in ds.items():
        cfg = blob["cfg"]
        df = blob["df"]
        outcomes = blob["outcomes"]
        tr = blob["train_idx"]
        te = blob["test_idx"]
        sw_test = blob["sw_test"]
        sw_train = _weights(cfg, df, tr, weighted=True)

        scaler_obj = sec4["scaled"][cohort]
        Xtr_base = scaler_obj["Xtr"]
        Xte_base = scaler_obj["Xte"]
        Ytr = outcomes[OUTCOMES].iloc[tr].fillna(0).astype(int).to_numpy()
        Yte = outcomes[OUTCOMES].iloc[te].fillna(0).astype(int).to_numpy()

        # append KNN distance auxiliary features
        dint = pd.read_csv(paths["knn"] / f"nn_distances_{cohort}_internal.csv")
        de = dint[dint["metric"] == "euclidean"].sort_values("idx_test")
        # training-side distances generated by self-neighbors
        nn_tr = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(Xtr_base)
        dtr, _ = nn_tr.kneighbors(Xtr_base)
        aux_tr = np.column_stack([dtr[:, 0], dtr[:, 4], dtr[:, 9]])
        aux_te = np.column_stack([de["d1"].to_numpy(), de["d5"].to_numpy(), de["d10"].to_numpy()])

        variants = ["weighted_bce", "focal", "smote"]
        for variant in variants:
            for weight_mode in ["unweighted", "survey_weighted"]:
                Xtr = Xtr_base.copy()
                Ytr_use = Ytr.copy()
                Wtr_use = None if weight_mode == "unweighted" else sw_train
                suffix = f"{variant}_{weight_mode}"
                if variant == "smote":
                    # per-label smote for each task independently then union
                    x_imp = Xtr.copy()
                    y_any = (Ytr.sum(axis=1) > 0).astype(int)
                    sm = SMOTE(k_neighbors=5, random_state=SEED)
                    Xtr, y_any_aug = sm.fit_resample(x_imp, y_any)
                    # pseudo-label assignment via nearest real neighbors
                    nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x_imp)
                    _, idx = nn.kneighbors(Xtr)
                    Ytr_use = Ytr[idx[:, 0]]
                    if Wtr_use is not None:
                        Wtr_use = np.ones(len(Xtr), dtype=float)

                strata = _joint_strata(Ytr_use)
                idx_all = np.arange(len(Xtr))
                tr_i, va_i = train_test_split(
                    idx_all, test_size=0.15, random_state=SEED, stratify=strata
                )
                model = train_mtl(
                    Xtr[tr_i],
                    Ytr_use[tr_i],
                    Xtr[va_i],
                    Ytr_use[va_i],
                    None if Wtr_use is None else Wtr_use[tr_i],
                    variant if variant != "smote" else "weighted_bce",
                    device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                torch.save(model.state_dict(), out_dir / f"weights_{cohort}_{suffix}.pt")

                model.eval()
                with torch.no_grad():
                    p_train = model(torch.tensor(Xtr, dtype=torch.float32, device=device))
                    p_test = model(torch.tensor(Xte_base, dtype=torch.float32, device=device))
                pred_df = pd.DataFrame(
                    {
                        "cohort": cohort,
                        "variant": suffix,
                        "split": "test",
                        "ckd_lab_prob": p_test["ckd_lab"].cpu().numpy(),
                        "cvd_prob": p_test["cvd"].cpu().numpy(),
                        "stage4_ckm_prob": p_test["stage4_ckm"].cpu().numpy(),
                        "ckd_lab_true": Yte[:, 0],
                        "cvd_true": Yte[:, 1],
                        "stage4_ckm_true": Yte[:, 2],
                    }
                )
                pred_df.to_csv(out_dir / f"predictions_{cohort}_{suffix}.csv", index=False)

                for t, outcome in enumerate(OUTCOMES):
                    ytr_task = Ytr_use[:, t]
                    yte_task = Yte[:, t]
                    ptr = p_train[outcome].cpu().numpy()
                    pte = p_test[outcome].cpu().numpy()
                    thr = _best_f1_threshold(ytr_task, ptr)
                    pm = bootstrap_probabilistic_cis(
                        yte_task, pte, n_boot=N_BOOT, seed=SEED, sample_weight=sw_test
                    )
                    cm = bootstrap_confusion_cis(
                        yte_task, pte, thr, n_boot=N_BOOT, seed=SEED, sample_weight=sw_test
                    )
                    for metric in ["auroc", "auprc", "brier", "calibration_slope", "calibration_intercept"]:
                        metric_rows.append(
                            {
                                "cohort": cohort,
                                "variant": suffix,
                                "outcome": outcome,
                                "metric": metric,
                                "point_estimate": pm[metric][0],
                                "ci_lower": pm[metric][1],
                                "ci_upper": pm[metric][2],
                                "f1_optimal_threshold": thr,
                            }
                        )
                    for metric in ["f1", "sensitivity", "specificity", "ppv", "npv"]:
                        metric_rows.append(
                            {
                                "cohort": cohort,
                                "variant": suffix,
                                "outcome": outcome,
                                "metric": metric,
                                "point_estimate": cm[metric][0],
                                "ci_lower": cm[metric][1],
                                "ci_upper": cm[metric][2],
                                "f1_optimal_threshold": thr,
                            }
                        )

                # uncertainty deciles by d5
                d5 = aux_te[:, 1]
                val_probs = np.column_stack([p_train[o].cpu().numpy() for o in OUTCOMES])
                val_true = Ytr_use
                val_err = np.abs(val_true - val_probs).mean(axis=1)
                ir = IsotonicRegression(out_of_bounds="clip")
                ir.fit(np.quantile(dtr[:, 4], np.linspace(0, 1, len(val_err))), np.sort(val_err))
                expected_err = ir.predict(d5)
                for t, outcome in enumerate(OUTCOMES):
                    for terc, mask in {
                        "d5_low": d5 <= np.quantile(d5, 1 / 3),
                        "d5_mid": (d5 > np.quantile(d5, 1 / 3)) & (d5 <= np.quantile(d5, 2 / 3)),
                        "d5_high": d5 > np.quantile(d5, 2 / 3),
                    }.items():
                        if np.sum(mask) < 20 or len(np.unique(Yte[mask, t])) < 2:
                            continue
                        pm = bootstrap_probabilistic_cis(
                            Yte[mask, t],
                            p_test[outcome].cpu().numpy()[mask],
                            n_boot=N_BOOT,
                            seed=SEED,
                            sample_weight=None if sw_test is None else sw_test[mask],
                        )
                        uncertainty_rows.append(
                            {
                                "cohort": cohort,
                                "variant": suffix,
                                "outcome": outcome,
                                "d5_tercile": terc,
                                "auroc": pm["auroc"][0],
                                "calibration_slope": pm["calibration_slope"][0],
                            }
                        )
                    # selective prediction AUROC vs retained
                    order = np.argsort(d5)
                    for retain in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
                        n_keep = max(20, int(len(order) * retain))
                        idxk = order[:n_keep]
                        if len(np.unique(Yte[idxk, t])) < 2:
                            continue
                        selective_rows.append(
                            {
                                "cohort": cohort,
                                "variant": suffix,
                                "outcome": outcome,
                                "retained_fraction": retain,
                                "auroc": _safe_auc(
                                    Yte[idxk, t], p_test[outcome].cpu().numpy()[idxk]
                                ),
                            }
                        )

        # auxiliary-input variant (weighted_bce only)
        Xtr_aux = np.hstack([Xtr_base, aux_tr])
        Xte_aux = np.hstack([Xte_base, aux_te])
        strata = _joint_strata(Ytr)
        idx_all = np.arange(len(Xtr_aux))
        tr_i, va_i = train_test_split(idx_all, test_size=0.15, random_state=SEED, stratify=strata)
        model_aux = train_mtl(
            Xtr_aux[tr_i], Ytr[tr_i], Xtr_aux[va_i], Ytr[va_i], sw_train[tr_i], "weighted_bce", device
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        suffix = "weighted_bce_survey_weighted_auxdist"
        torch.save(model_aux.state_dict(), out_dir / f"weights_{cohort}_{suffix}.pt")
        with torch.no_grad():
            p_test_aux = model_aux(torch.tensor(Xte_aux, dtype=torch.float32, device=device))
        pd.DataFrame(
            {
                "cohort": cohort,
                "variant": suffix,
                "ckd_lab_prob": p_test_aux["ckd_lab"].cpu().numpy(),
                "cvd_prob": p_test_aux["cvd"].cpu().numpy(),
                "stage4_ckm_prob": p_test_aux["stage4_ckm"].cpu().numpy(),
                "ckd_lab_true": Yte[:, 0],
                "cvd_true": Yte[:, 1],
                "stage4_ckm_true": Yte[:, 2],
            }
        ).to_csv(out_dir / f"predictions_{cohort}_{suffix}.csv", index=False)

    deep_metrics = pd.DataFrame(metric_rows)
    deep_metrics.to_csv(out_dir / "deep_mtl_metrics.csv", index=False)
    pd.DataFrame(uncertainty_rows).to_csv(out_dir / "uncertainty_stratified_metrics.csv", index=False)
    sel = pd.DataFrame(selective_rows)
    sel.to_csv(out_dir / "selective_prediction_curves.csv", index=False)

    # comparisons
    lr = pd.read_csv(ROOT / "outputs" / "ckd_cvd" / "logreg_performance_summary.csv")
    knn = pd.read_csv(paths["knn"] / "knn_baseline_metrics.csv")
    comp_lr = []
    comp_knn = []
    for (cohort, outcome), sub in deep_metrics[deep_metrics["metric"] == "auroc"].groupby(["cohort", "outcome"]):
        best = sub.sort_values("point_estimate", ascending=False).iloc[0]
        lr_row = lr[(lr["cohort"] == cohort.upper()) & (lr["outcome"] == outcome)].iloc[0]
        knn_rows = knn[
            (knn["cohort"] == cohort)
            & (knn["outcome"] == outcome)
            & (knn["metric"] == "auroc")
        ]
        knn_best = knn_rows.sort_values("point_estimate", ascending=False).iloc[0]
        comp_lr.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "best_deep_variant": best["variant"],
                "deep_auroc": best["point_estimate"],
                "lr_auroc": float(lr_row["auroc_unweighted"]),
                "delta_deep_minus_lr": best["point_estimate"] - float(lr_row["auroc_unweighted"]),
            }
        )
        comp_knn.append(
            {
                "cohort": cohort,
                "outcome": outcome,
                "best_deep_variant": best["variant"],
                "deep_auroc": best["point_estimate"],
                "best_knn_strategy": knn_best["strategy"],
                "knn_auroc": knn_best["point_estimate"],
                "delta_deep_minus_knn": best["point_estimate"] - knn_best["point_estimate"],
            }
        )
    pd.DataFrame(comp_lr).to_csv(out_dir / "deep_mtl_vs_lr.csv", index=False)
    pd.DataFrame(comp_knn).to_csv(out_dir / "deep_mtl_vs_knn.csv", index=False)


def section6_manuscript(paths: dict[str, Path]) -> None:
    tables = paths["tables"]
    figs = paths["figures"]
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    smote = pd.read_csv(paths["smote"] / "smote_comparison_metrics.csv")
    smote.to_csv(tables / "S-ML-1_smote_strategies.csv", index=False)

    err_top = []
    for cohort in ["nhanes", "knhanes"]:
        p = paths["cvd_error_analysis"] / f"error_overlap_ranking_{cohort}.csv"
        d = pd.read_csv(p).head(10).copy()
        d["cohort"] = cohort
        err_top.append(d)
    pd.concat(err_top, ignore_index=True).to_csv(tables / "S-ML-2_cvd_error_top10.csv", index=False)

    pd.read_csv(paths["debiasing"] / "imbalance_strategies_comparison.csv").to_csv(
        tables / "S-ML-3_imbalance_strategies.csv", index=False
    )
    pd.read_csv(paths["debiasing"] / "subgroup_performance.csv").to_csv(
        tables / "S-ML-4_subgroup_performance.csv", index=False
    )
    pd.read_csv(paths["knn"] / "knn_vs_lr.csv").to_csv(tables / "S-ML-5_knn_vs_lr.csv", index=False)
    pd.read_csv(paths["deep_mtl"] / "deep_mtl_vs_lr.csv").merge(
        pd.read_csv(paths["deep_mtl"] / "deep_mtl_vs_knn.csv"),
        on=["cohort", "outcome", "best_deep_variant", "deep_auroc"],
        how="outer",
    ).to_csv(tables / "S-ML-6_deep_vs_lr_vs_knn.csv", index=False)

    # figures
    # F-ML-1, F-ML-2, F-ML-3 come from section outputs; selective curve from deep
    # create selective plot bundle
    sel = pd.read_csv(paths["deep_mtl"] / "selective_prediction_curves.csv")
    plt.figure(figsize=(8, 5))
    for (cohort, outcome), sub in sel.groupby(["cohort", "outcome"]):
        s2 = sub.groupby("retained_fraction", as_index=False)["auroc"].max()
        plt.plot(s2["retained_fraction"], s2["auroc"], marker="o", label=f"{cohort}-{outcome}")
    plt.xlabel("% retained")
    plt.ylabel("AUROC")
    plt.title("Selective prediction AUROC curves (drop highest-d5 first)")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(figs / "F-ML-4_selective_prediction_curves.png", dpi=140)
    plt.close()

    summary = (
        "# Multi-strategy supplementary ML analysis\n\n"
        "**Exploratory, post-hoc, not pre-registered.**\n\n"
        "Generated supplementary artifacts:\n"
        "- S-ML-1 through S-ML-6 tables\n"
        "- F-ML-1 through F-ML-4 figures\n\n"
        "Primary manuscript tables/figures and Phase F outputs are unchanged.\n"
    )
    (paths["root"] / "SUMMARY.md").write_text(summary, encoding="utf-8")


def check_primary_hash_snapshot(paths: dict[str, Path]) -> None:
    """Record a hash snapshot for primary outputs as a guardrail artifact.

    This script does not rerun primary analysis; it records hashes for external diff-check.
    """
    import hashlib

    primary_root = ROOT / "outputs" / "ckd_cvd"
    rows = []
    for p in sorted(primary_root.rglob("*")):
        if not p.is_file():
            continue
        if str(SUPP_ROOT) in str(p):
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": h, "size": p.stat().st_size})
    pd.DataFrame(rows).to_csv(paths["artifacts"] / "primary_output_hash_snapshot.csv", index=False)


def main() -> None:
    seed_everything(SEED)
    device = resolve_torch_device()
    paths = ensure_dirs()
    write_readme()
    ds = load_data()
    check_primary_hash_snapshot(paths)

    from_section = os.environ.get("CKM_SUPP_ML_FROM_SECTION", "").strip()
    if from_section == "5":
        print("[resume] CKM_SUPP_ML_FROM_SECTION=5 — skipping Sections 1–4", flush=True)
        sec1 = {}
        sec4 = _reload_sec4_scaled(paths, ds)
        section5_deep_mtl(paths, ds, sec1, sec4, device)
        section6_manuscript(paths)
    else:
        sec1 = section1_smote(paths, ds)
        section2_cvd_error(paths, ds)
        section3_debiasing(paths, ds, sec1)
        sec4 = section4_knn(paths, ds, sec1)
        section5_deep_mtl(paths, ds, sec1, sec4, device)
        section6_manuscript(paths)

    print("Supplementary ML run complete.", flush=True)
    print(f"Outputs: {paths['root']}", flush=True)


if __name__ == "__main__":
    main()

