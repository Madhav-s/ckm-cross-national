"""Phase F: comparative Stage 4 analysis (conditional on feasibility gate)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd" / "comparative"
PRED_DIR = ROOT / "outputs" / "ckd_cvd" / "predictions"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import load_seeds, resolve_device
from feature_sets import feature_list_for_outcome
from metrics_utils import (
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
    decision_curve_net_benefits,
    youden_threshold,
)
from model_runner import fit_model_probs, load_hp_map
from outcome_definitions import construct_outcomes
from phase4_runner import N_BOOT, _weights, load_primary_split_indices
from prep_data import get_outcome_y, prep_xy_custom
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

CONFIGS = [NHANES_CONFIG, KNHANES_CONFIG]
GATE_PATH = ROOT / "outputs" / "ckd_cvd" / "FEASIBILITY_GATE.json"


def gate_ok() -> bool:
    if not GATE_PATH.exists():
        return True
    return bool(json.loads(GATE_PATH.read_text()).get("proceed_phase_f", True))


def intersection_features() -> list[str]:
    return feature_list_for_outcome("stage4_ckm")


def oof_probs(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    y: np.ndarray,
    features: list[str],
    *,
    seed: int,
    weighted: bool,
    cfg,
) -> np.ndarray:
    oof = np.zeros(len(train_idx), dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_i, va_i in skf.split(np.arange(len(train_idx)), y[train_idx]):
        sub_tr = train_idx[tr_i]
        sub_va = train_idx[va_i]
        hp = load_hp_map(cfg.hp_path).get("logistic_regression", {"C": 1.0})
        _, _, _, p_va = fit_model_probs(
            cfg, df, sub_tr, sub_va, y, features, "logistic_regression", hp,
            seed=seed, use_gpu=False, device_name=None, weighted=weighted,
        )
        oof[va_i] = p_va
    return oof


def or_combine(p_ckd: np.ndarray, p_cvd: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - p_ckd) * (1.0 - p_cvd)


def stacked_probs(
    p_ckd_tr: np.ndarray,
    p_cvd_tr: np.ndarray,
    y_tr: np.ndarray,
    p_ckd_te: np.ndarray,
    p_cvd_te: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    meta = LogisticRegression(max_iter=5000, random_state=seed)
    X_tr = np.column_stack([p_ckd_tr, p_cvd_tr])
    meta.fit(X_tr, y_tr)
    X_te = np.column_stack([p_ckd_te, p_cvd_te])
    return meta.predict_proba(X_te)[:, 1]


def bootstrap_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, metric_fn, *, n_boot: int, seed: int) -> tuple[float, float, float]:
    base = metric_fn(y, a) - metric_fn(y, b)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, len(pos), replace=True),
            rng.choice(neg, len(neg), replace=True),
        ])
        diffs.append(metric_fn(y[idx], a[idx]) - metric_fn(y[idx], b[idx]))
    arr = np.array(diffs)
    return base, float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def venn_style_plot(labels: dict[str, set], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    text = "\n".join(f"{k}: {len(v)}" for k, v in labels.items())
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11)
    ax.set_title(title)
    ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_cohort(cfg, *, seeds: dict, use_intersection: bool, label: str) -> pd.DataFrame:
    df = pd.read_parquet(cfg.data_path)
    outcomes = construct_outcomes(df, cohort=cfg.name)
    y_s4 = get_outcome_y(outcomes, "stage4_ckm")
    y_ckd = get_outcome_y(outcomes, "ckd_severe")
    y_cvd = get_outcome_y(outcomes, "cvd")
    train_idx, test_idx = load_primary_split_indices(cfg, df)
    feats_direct = intersection_features() if use_intersection else intersection_features()
    feats_ckd = intersection_features() if use_intersection else feature_list_for_outcome("ckd_severe")
    feats_cvd = intersection_features() if use_intersection else feature_list_for_outcome("cvd")
    hp = load_hp_map(cfg.hp_path).get("logistic_regression", {"C": 1.0})

    # Direct stage4 from Phase C if available
    direct_path = PRED_DIR / f"{cfg.output_prefix}_stage4_ckm_logistic_regression.csv"
    if direct_path.exists() and use_intersection:
        pred = pd.read_csv(direct_path)
        te = pred[pred.split == "test"]
        p_direct = te.predicted_probability.to_numpy()
        y_te = te.true_label.to_numpy()
        tr = pred[pred.split == "train"]
        p_direct_tr = tr.predicted_probability.to_numpy()
        y_tr = tr.true_label.to_numpy()
    else:
        y_tr, p_direct_tr, y_te, p_direct = fit_model_probs(
            cfg, df, train_idx, test_idx, y_s4, feats_direct, "logistic_regression", hp,
            seed=seeds["torch_seed"], use_gpu=False, device_name=None, weighted=False,
        )

    _, p_ckd_tr, _, p_ckd_te = fit_model_probs(
        cfg, df, train_idx, test_idx, y_ckd, feats_ckd, "logistic_regression", hp,
        seed=seeds["torch_seed"], use_gpu=False, device_name=None, weighted=False,
    )
    _, p_cvd_tr, _, p_cvd_te = fit_model_probs(
        cfg, df, train_idx, test_idx, y_cvd, feats_cvd, "logistic_regression", hp,
        seed=seeds["torch_seed"], use_gpu=False, device_name=None, weighted=False,
    )

    p_or_tr = or_combine(p_ckd_tr, p_cvd_tr)
    p_or_te = or_combine(p_ckd_te, p_cvd_te)
    p_stack_te = stacked_probs(
        p_ckd_tr, p_cvd_tr, y_s4[train_idx], p_ckd_te, p_cvd_te, seed=seeds["torch_seed"]
    )
    p_stack_tr = stacked_probs(
        p_ckd_tr, p_cvd_tr, y_s4[train_idx], p_ckd_tr, p_cvd_tr, seed=seeds["torch_seed"]
    )

    train_probs = {
        "direct_stage4": p_direct_tr,
        "or_combined": p_or_tr,
        "stacked_meta": p_stack_tr,
    }
    test_probs = {
        "direct_stage4": p_direct,
        "or_combined": p_or_te,
        "stacked_meta": p_stack_te,
    }

    rows = []
    for name, p_te in test_probs.items():
        p_tr = train_probs[name]
        cis = bootstrap_probabilistic_cis(y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"])
        rows.append({"cohort": cfg.name, "feature_set": label, "model": name, "metric": "auroc", "value": cis["auroc"][0]})
        t = youden_threshold(y_tr, p_tr)
        cm = bootstrap_confusion_cis(y_te, p_te, t, n_boot=N_BOOT, seed=seeds["bootstrap_seed"])
        rows.append({"cohort": cfg.name, "feature_set": label, "model": name, "metric": "f1_youden", "value": cm["f1"][0]})

    t_d = youden_threshold(y_tr, p_direct_tr)
    pred_d = (p_direct >= t_d).astype(bool)
    for comp_name, p_te in [("or_combined", p_or_te), ("stacked_meta", p_stack_te)]:
        t_c = youden_threshold(y_tr, train_probs[comp_name])
        pred_c = (p_te >= t_c).astype(bool)
        tp = set(np.where((y_te == 1) & pred_d)[0])
        fn = set(np.where((y_te == 1) & ~pred_d)[0])
        tp_c = set(np.where((y_te == 1) & pred_c)[0])
        venn_style_plot(
            {"direct_TP": tp, "comp_TP": tp_c, "direct_FN": fn},
            f"{cfg.name} {label} vs {comp_name}",
            OUT / f"venn_{cfg.output_prefix}_{label}_{comp_name}.png",
        )

    dca_pts = [0.10, 0.20, 0.30]
    for name, p_te in test_probs.items():
        dca = decision_curve_net_benefits(y_te, p_te, np.array(dca_pts))
        for _, r in dca.iterrows():
            rows.append(
                {
                    "cohort": cfg.name,
                    "feature_set": label,
                    "model": name,
                    "metric": f"dca_nb_{r['threshold_prob']:.2f}",
                    "value": r["net_benefit_model"],
                }
            )

    diff_auroc, lo, hi = bootstrap_diff(
        p_direct, p_or_te, y_te,
        lambda y, p: roc_auc_score(y, p),
        n_boot=N_BOOT, seed=seeds["bootstrap_seed"],
    )
    rows.append({"cohort": cfg.name, "feature_set": label, "model": "direct_vs_or", "metric": "delta_auroc", "value": diff_auroc, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def main() -> None:
    if not gate_ok():
        (OUT / "COMPARATIVE_ANALYSIS.md").write_text(
            "# Comparative analysis skipped\n\nFeasibility gate did not pass.\n",
            encoding="utf-8",
        )
        print("Phase F skipped (feasibility gate).")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    frames = []
    frames.append(run_cohort(NHANES_CONFIG, seeds=seeds, use_intersection=True, label="intersection_primary"))
    frames.append(run_cohort(KNHANES_CONFIG, seeds=seeds, use_intersection=True, label="intersection_primary"))
    frames.append(run_cohort(NHANES_CONFIG, seeds=seeds, use_intersection=False, label="full_per_outcome_supp"))
    frames.append(run_cohort(KNHANES_CONFIG, seeds=seeds, use_intersection=False, label="full_per_outcome_supp"))

    # Stage 3/4 supplementary
    for cfg in CONFIGS:
        df = pd.read_parquet(cfg.data_path)
        outcomes = construct_outcomes(df, cohort=cfg.name)
        y_adv = get_outcome_y(outcomes, "advanced_ckm")
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        feats = intersection_features()
        hp = load_hp_map(cfg.hp_path).get("logistic_regression", {"C": 1.0})
        _, _, y_te, p_te = fit_model_probs(
            cfg, df, train_idx, test_idx, y_adv, feats, "logistic_regression", hp,
            seed=seeds["torch_seed"], use_gpu=False, device_name=None, weighted=False,
        )
        cis = bootstrap_probabilistic_cis(y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"])
        frames.append(pd.DataFrame([{
            "cohort": cfg.name, "feature_set": "stage34_supplementary", "model": "direct_advanced_ckm",
            "metric": "auroc", "value": cis["auroc"][0],
        }]))

    res = pd.concat(frames, ignore_index=True)
    res.to_csv(OUT / "comparative_metrics.csv", index=False)
    md = ["# Comparative Stage 4 analysis", "", res.to_markdown(index=False)]
    (OUT / "COMPARATIVE_ANALYSIS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Phase F done -> {OUT}")


if __name__ == "__main__":
    main()
