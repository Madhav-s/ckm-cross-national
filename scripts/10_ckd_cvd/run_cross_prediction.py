"""Cross-prediction: baseline vs CKD-lab-augmented models (internal + cross-national).

Uses 5-fold OOF CKD-lab probabilities on the training set (stacked generalization).
Primary metrics: AUROC, F1 at train F1-optimal threshold, naive_weighted survey bootstrap.
Paired bootstrap for AUROC deltas (same resamples for baseline and augmented).

Run:
    python scripts/10_ckd_cvd/run_cross_prediction.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd" / "cross_prediction"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import encode_categoricals, load_seeds
from f1_threshold_utils import f1_optimal_threshold
from feature_sets import feature_list_for_outcome
from metrics_utils import (
    bootstrap_confusion_cis,
    bootstrap_paired_auroc_delta_cis,
    bootstrap_probabilistic_cis,
)
from model_runner import fit_model_probs, load_hp_map
from outcome_definitions import construct_outcomes
from phase4_runner import N_BOOT, _weights, load_primary_split_indices
from prep_data import get_outcome_y, prep_xy_custom
from run_comparative_stage4 import oof_probs
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}
TARGET_OUTCOMES = ["stage4_ckm", "cvd"]
AUX_OUTCOME = "ckd_lab"
SCENARIOS = [
    ("nhanes_internal", NHANES_CONFIG, NHANES_CONFIG),
    ("knhanes_internal", KNHANES_CONFIG, KNHANES_CONFIG),
    ("nhanes_to_knhanes", NHANES_CONFIG, KNHANES_CONFIG),
    ("knhanes_to_nhanes", KNHANES_CONFIG, NHANES_CONFIG),
]


def _fit_lr_probs(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    lr = LogisticRegression(max_iter=5000, random_state=seed)
    lr.fit(X_tr, y_tr)
    return lr.predict_proba(X_tr)[:, 1], lr.predict_proba(X_te)[:, 1]


def _stack_features(X: pd.DataFrame, aux: np.ndarray) -> np.ndarray:
    return np.column_stack([X.to_numpy(dtype=float), aux.reshape(-1, 1)])


def _ckd_aux_internal(
    cfg,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y_ckd: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    feats_ckd = feature_list_for_outcome(AUX_OUTCOME)
    hp = load_hp_map(cfg.hp_path).get("logistic_regression", {"C": 1.0})
    oof_tr = oof_probs(df, train_idx, y_ckd, feats_ckd, seed=seed, weighted=False, cfg=cfg)
    _, _, _, p_te = fit_model_probs(
        cfg, df, train_idx, test_idx, y_ckd, feats_ckd,
        "logistic_regression", hp, seed=seed, use_gpu=False, device_name=None, weighted=False,
    )
    return oof_tr, p_te


def _ckd_aux_transport(
    source_cfg,
    target_cfg,
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    src_tr: np.ndarray,
    te_tgt: np.ndarray,
    y_ckd_src: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """OOF CKD on source train; source-trained CKD model on target test."""
    feats_ckd = feature_list_for_outcome(AUX_OUTCOME)
    oof_src = oof_probs(
        src_df, src_tr, y_ckd_src, feats_ckd, seed=seed, weighted=False, cfg=source_cfg,
    )
    X_train_df, _, imputer = prep_xy_custom(src_df, src_tr, y_ckd_src[src_tr], feats_ckd)
    sub = encode_categoricals(tgt_df.iloc[te_tgt][feats_ckd].copy())
    X_test = imputer.transform(sub).to_numpy(dtype=float)
    hp = load_hp_map(source_cfg.hp_path).get("logistic_regression", {"C": 1.0})
    lr = LogisticRegression(max_iter=5000, random_state=seed, class_weight="balanced")
    lr.fit(X_train_df.to_numpy(dtype=float), y_ckd_src[src_tr])
    p_te = lr.predict_proba(X_test)[:, 1]
    return oof_src, p_te


def _evaluate_pair(
    y_tr: np.ndarray,
    y_te: np.ndarray,
    p_base_tr: np.ndarray,
    p_base_te: np.ndarray,
    p_aug_tr: np.ndarray,
    p_aug_te: np.ndarray,
    sw_tr: np.ndarray,
    sw_te: np.ndarray,
    *,
    scenario: str,
    target_outcome: str,
    seed: int,
) -> list[dict]:
    rows: list[dict] = []
    for label, p_tr, p_te in [("baseline", p_base_tr, p_base_te), ("ckd_augmented", p_aug_tr, p_aug_te)]:
        prob_cis = bootstrap_probabilistic_cis(
            y_te, p_te, n_boot=N_BOOT, seed=seed, sample_weight=sw_te,
        )
        t_f1, _ = f1_optimal_threshold(y_tr, p_tr, sample_weight=sw_tr)
        cm_cis = bootstrap_confusion_cis(
            y_te, p_te, t_f1, n_boot=N_BOOT, seed=seed, sample_weight=sw_te,
        )
        pt, lo, hi = prob_cis["auroc"]
        rows.append({
            "scenario": scenario,
            "target_outcome": target_outcome,
            "model_spec": label,
            "metric": "auroc",
            "threshold_type": "probabilistic",
            "threshold_value": np.nan,
            "point_estimate": pt,
            "ci_lower": lo,
            "ci_upper": hi,
        })
        for metric in ("f1", "sensitivity", "specificity"):
            pt, lo, hi = cm_cis[metric]
            rows.append({
                "scenario": scenario,
                "target_outcome": target_outcome,
                "model_spec": label,
                "metric": metric,
                "threshold_type": "f1_optimal",
                "threshold_value": t_f1,
                "point_estimate": pt,
                "ci_lower": lo,
                "ci_upper": hi,
            })

    d_pt, d_lo, d_hi = bootstrap_paired_auroc_delta_cis(
        y_te, p_base_te, p_aug_te, n_boot=N_BOOT, seed=seed, sample_weight=sw_te,
    )
    rows.append({
        "scenario": scenario,
        "target_outcome": target_outcome,
        "model_spec": "delta_auroc_aug_minus_base",
        "metric": "auroc_delta",
        "threshold_type": "probabilistic",
        "threshold_value": np.nan,
        "point_estimate": d_pt,
        "ci_lower": d_lo,
        "ci_upper": d_hi,
    })
    return rows


def run_scenario(
    scenario: str,
    source_cfg,
    target_cfg,
    *,
    seeds: dict,
) -> list[dict]:
    internal = source_cfg.output_prefix == target_cfg.output_prefix
    tgt_df = pd.read_parquet(target_cfg.data_path)
    out_tgt = construct_outcomes(tgt_df, cohort=target_cfg.name)

    if internal:
        src_df = tgt_df
        train_idx, test_idx = load_primary_split_indices(target_cfg, tgt_df)
        sw_tr = _weights(target_cfg, tgt_df, train_idx, weighted=True)
        sw_te = _weights(target_cfg, tgt_df, test_idx, weighted=True)
        y_ckd = get_outcome_y(out_tgt, AUX_OUTCOME)
        aux_tr, aux_te = _ckd_aux_internal(
            target_cfg, tgt_df, train_idx, test_idx, y_ckd, seed=seeds["torch_seed"],
        )
    else:
        src_df = pd.read_parquet(source_cfg.data_path)
        out_src = construct_outcomes(src_df, cohort=source_cfg.name)
        src_tr, _ = load_primary_split_indices(source_cfg, src_df)
        _, test_idx = load_primary_split_indices(target_cfg, tgt_df)
        train_idx = src_tr
        sw_tr = _weights(source_cfg, src_df, train_idx, weighted=True)
        sw_te = _weights(target_cfg, tgt_df, test_idx, weighted=True)
        y_ckd_src = get_outcome_y(out_src, AUX_OUTCOME)
        aux_tr, aux_te = _ckd_aux_transport(
            source_cfg, target_cfg, src_df, tgt_df, src_tr, test_idx, y_ckd_src,
            seed=seeds["torch_seed"],
        )

    rows: list[dict] = []
    for target in TARGET_OUTCOMES:
        if internal:
            y_all = get_outcome_y(out_tgt, target)
            y_tr, y_te = y_all[train_idx], y_all[test_idx]
            fit_df, eval_df = tgt_df, tgt_df
            tr_idx, te_idx = train_idx, test_idx
        else:
            y_tr = get_outcome_y(construct_outcomes(src_df, cohort=source_cfg.name), target)[train_idx]
            y_te = get_outcome_y(out_tgt, target)[test_idx]
            fit_df, eval_df = src_df, tgt_df
            tr_idx, te_idx = train_idx, test_idx

        feats = feature_list_for_outcome(target)
        X_tr, _, imp = prep_xy_custom(fit_df, tr_idx, y_tr, feats)
        X_te, _, _ = prep_xy_custom(eval_df, te_idx, y_te, feats, imputer=imp)

        p_base_tr, p_base_te = _fit_lr_probs(
            X_tr.to_numpy(dtype=float), y_tr, X_te.to_numpy(dtype=float), seed=seeds["torch_seed"],
        )
        p_aug_tr, p_aug_te = _fit_lr_probs(
            _stack_features(X_tr, aux_tr), y_tr, _stack_features(X_te, aux_te), seed=seeds["torch_seed"],
        )
        rows.extend(
            _evaluate_pair(
                y_tr, y_te, p_base_tr, p_base_te, p_aug_tr, p_aug_te, sw_tr, sw_te,
                scenario=scenario, target_outcome=target, seed=seeds["bootstrap_seed"],
            )
        )
        print(f"Cross-pred {scenario} {target}", flush=True)
    return rows


def write_summary(df: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Cross-prediction summary",
        "",
        "Baseline: logistic regression on intersection features. "
        "Augmented: same features plus auxiliary predicted CKD-lab probability "
        "(5-fold OOF on training set; source-trained CKD model at test for transport scenarios).",
        "",
        "**Measurement asymmetry:** NHANES CVD includes CHD and heart failure self-report; "
        "KNHANES CVD is MI, angina, and stroke only. Cross-national transport therefore mixes "
        "outcome definitions as well as predictor distributions; interpret KNHANES→NHANES and "
        "NHANES→KNHANES comparisons accordingly.",
        "",
        "**Stage 4 target:** composite `cvd OR egfr<30` (see `outcome_definitions.py`).",
        "",
    ]
    if not df.empty:
        lines.append("## Key AUROC results")
        lines.append("")
        sub = df[(df.metric == "auroc") & (df.model_spec.isin(["baseline", "ckd_augmented"]))]
        lines.append(sub.to_markdown(index=False))
        lines.append("")
        lines.append("## Paired AUROC deltas (augmented − baseline)")
        lines.append("")
        dsub = df[df.metric == "auroc_delta"]
        lines.append(dsub.to_markdown(index=False))
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    all_rows: list[dict] = []
    for scen_name, src, tgt in SCENARIOS:
        all_rows.extend(run_scenario(scen_name, src, tgt, seeds=seeds))
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "cross_prediction_metrics.csv", index=False)
    write_summary(df, OUT / "CROSS_PREDICTION_SUMMARY.md")
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
