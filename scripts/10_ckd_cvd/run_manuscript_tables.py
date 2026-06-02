"""Generate manuscript tables (Tables 1-5 + Supplementary S1-S3)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import load_seeds
from design_bootstrap import CONFIG_BY_PREFIX
from f1_threshold_utils import f1_optimal_threshold
from feature_sets import feature_list_for_outcome
from manuscript_common import (
    CLASS_METRICS,
    MODEL,
    OUT,
    OUTCOME_LABELS,
    OUTCOMES,
    PRIMARY_OUTCOMES,
    PROB_METRICS,
    TABLE_DIR,
    load_f1_optimal_threshold,
    load_test_predictions,
    test_counts,
    weighted_quantile,
)
from metrics_utils import bootstrap_confusion_cis, bootstrap_probabilistic_cis
from model_runner import fit_model_probs, load_hp_map
from outcome_definitions import construct_outcomes
from phase4_runner import N_BOOT, _weights, load_primary_split_indices
from prep_data import get_outcome_y
from run_ckd_cvd_transport import SCENARIOS, fit_transport_probs
from run_comparative_stage4 import intersection_features, or_combine, stacked_probs
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}
DEMO_CONTINUOUS = ["age", "bmi", "sbp_mean", "fasting_glucose", "total_cholesterol", "egfr_ckd_epi_2021"]
DEMO_CATEGORICAL = ["sex", "smoking_current", "has_diabetes", "has_hypertension"]


def _ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def table1_cohort_characteristics() -> pd.DataFrame:
    rows: list[dict] = []
    prev = pd.read_csv(OUT / "descriptive" / "outcome_prevalence.csv")
    for prefix, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        w = df[cfg.weight_col].astype(float)
        n = len(df)
        rows.append({
            "cohort": prefix, "section": "sample", "variable": "n_analytic",
            "level": "", "value": str(n),
        })
        rows.append({
            "cohort": prefix, "section": "sample", "variable": "weighted_n",
            "level": "", "value": f"{w.sum():.0f}",
        })
        for v in DEMO_CONTINUOUS:
            if v not in df.columns:
                continue
            vals = pd.to_numeric(df[v], errors="coerce").to_numpy(dtype=float)
            med = weighted_quantile(vals, w.to_numpy(), 0.5)
            q1 = weighted_quantile(vals, w.to_numpy(), 0.25)
            q3 = weighted_quantile(vals, w.to_numpy(), 0.75)
            rows.append({
                "cohort": prefix, "section": "demographic", "variable": v,
                "level": "median [Q1, Q3]", "value": f"{med:.2f} [{q1:.2f}, {q3:.2f}]",
            })
        for v in DEMO_CATEGORICAL:
            if v not in df.columns:
                continue
            for level in sorted(df[v].dropna().unique()):
                mask = df[v] == level
                n_lvl = int(mask.sum())
                pct = 100.0 * w[mask].sum() / w.sum()
                rows.append({
                    "cohort": prefix, "section": "demographic", "variable": v,
                    "level": str(level), "value": f"{n_lvl} ({pct:.1f}%)",
                })
        for outcome_key in PRIMARY_OUTCOMES:
            label = OUTCOME_LABELS[outcome_key]
            pr = prev[(prev.cohort.str.upper() == cfg.name.upper()) & (prev.outcome == outcome_key)]
            if pr.empty:
                continue
            outcomes_df = construct_outcomes(df, cohort=cfg.name)
            y = get_outcome_y(outcomes_df, outcome_key)
            rows.append({
                "cohort": prefix, "section": "outcome", "variable": label,
                "level": "n_events", "value": str(int(y.sum())),
            })
            rows.append({
                "cohort": prefix, "section": "outcome", "variable": label,
                "level": "unweighted_prevalence_pct",
                "value": f"{float(pr.iloc[0].unweighted_prev_pct):.2f}",
            })
            rows.append({
                "cohort": prefix, "section": "outcome", "variable": label,
                "level": "weighted_prevalence_pct",
                "value": f"{float(pr.iloc[0].weighted_prev_pct):.2f}",
            })
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table1_cohort_characteristics.csv", index=False)
    return out


def _load_primary() -> pd.DataFrame:
    path = OUT / "manuscript_primary_cis.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run naive weighted bootstrap first: {path}")
    return pd.read_csv(path)


def table2_discrimination(seeds: dict) -> pd.DataFrame:
    primary = _load_primary()
    sub = primary[
        (primary.threshold_type == "probabilistic")
        & (primary.metric.isin(["auroc", "auprc", "brier"]))
    ].copy()
    counts = []
    for prefix, cfg in CONFIGS.items():
        for outcome in OUTCOMES:
            n, ev = test_counts(cfg, outcome, seeds)
            counts.append({"cohort": prefix, "outcome": outcome, "n_test": n, "n_events": ev})
    counts_df = pd.DataFrame(counts)
    out = sub.merge(counts_df, on=["cohort", "outcome"], how="left")
    out["outcome_label"] = out["outcome"].map(OUTCOME_LABELS)
    out.to_csv(TABLE_DIR / "table2_discrimination.csv", index=False)
    return out


def table3_f1_optimal() -> pd.DataFrame:
    primary = _load_primary()
    out = primary[
        (primary.threshold_type == "f1_optimal")
        & (primary.metric.isin(CLASS_METRICS))
    ].copy()
    out["outcome_label"] = out["outcome"].map(OUTCOME_LABELS)
    out.to_csv(TABLE_DIR / "table3_f1_optimal_operating.csv", index=False)
    return out


def table4_transport(seeds: dict) -> pd.DataFrame:
    rows: list[dict] = []
    transport_metrics = ["auroc", "calibration_intercept", "calibration_slope"]
    for scenario, src_cfg, tgt_cfg in SCENARIOS:
        tgt_df = pd.read_parquet(tgt_cfg.data_path)
        _, tgt_te = load_primary_split_indices(tgt_cfg, tgt_df)
        sw = _weights(tgt_cfg, tgt_df, tgt_te, weighted=True)
        for outcome in PRIMARY_OUTCOMES:
            y_tr, p_tr, y_te, p_te = fit_transport_probs(
                src_cfg, tgt_cfg, outcome, weighted=False, seed=seeds["torch_seed"],
            )
            cis = bootstrap_probabilistic_cis(
                y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
            )
            for metric in transport_metrics:
                point, lo, hi = cis[metric]
                direction = scenario
                rows.append({
                    "scenario": scenario,
                    "direction": direction,
                    "train_cohort": src_cfg.output_prefix,
                    "test_cohort": tgt_cfg.output_prefix,
                    "outcome": outcome,
                    "outcome_label": OUTCOME_LABELS[outcome],
                    "metric": metric,
                    "point_estimate": point,
                    "ci_lower": lo,
                    "ci_upper": hi,
                    "ci_method": "naive_weighted",
                })
            print(f"Transport naive_weighted {scenario} {outcome}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table4_transport.csv", index=False)
    return out


def _phase_f_probs(cfg, seeds: dict) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    df = pd.read_parquet(cfg.data_path)
    outcomes = construct_outcomes(df, cohort=cfg.name)
    y_s4 = get_outcome_y(outcomes, "stage4_ckm")
    y_ckd = get_outcome_y(outcomes, "ckd_severe")
    y_cvd = get_outcome_y(outcomes, "cvd")
    train_idx, test_idx = load_primary_split_indices(cfg, df)
    feats = intersection_features()
    hp = load_hp_map(cfg.hp_path).get("logistic_regression", {"C": 1.0})

    y_tr, p_direct_tr, y_te, p_direct = fit_model_probs(
        cfg, df, train_idx, test_idx, y_s4, feats, "logistic_regression", hp,
        seed=seeds["torch_seed"], use_gpu=False, device_name=None, weighted=False,
    )
    _, p_ckd_tr, _, p_ckd_te = fit_model_probs(
        cfg, df, train_idx, test_idx, y_ckd, feats, "logistic_regression", hp,
        seed=seeds["torch_seed"], use_gpu=False, device_name=None, weighted=False,
    )
    _, p_cvd_tr, _, p_cvd_te = fit_model_probs(
        cfg, df, train_idx, test_idx, y_cvd, feats, "logistic_regression", hp,
        seed=seeds["torch_seed"], use_gpu=False, device_name=None, weighted=False,
    )
    p_or_tr = or_combine(p_ckd_tr, p_cvd_tr)
    p_or_te = or_combine(p_ckd_te, p_cvd_te)
    p_stack_te = stacked_probs(
        p_ckd_tr, p_cvd_tr, y_s4[train_idx], p_ckd_te, p_cvd_te, seed=seeds["torch_seed"],
    )
    p_stack_tr = stacked_probs(
        p_ckd_tr, p_cvd_tr, y_s4[train_idx], p_ckd_tr, p_cvd_tr, seed=seeds["torch_seed"],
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
    return y_tr, y_te, train_probs, test_probs


def table5_phase_f(seeds: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for prefix, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw = _weights(cfg, df, test_idx, weighted=True)
        y_tr, y_te, train_probs, test_probs = _phase_f_probs(cfg, seeds)

        for model_name, p_te in test_probs.items():
            p_tr = train_probs[model_name]
            if model_name == "direct_stage4":
                t_f1 = load_f1_optimal_threshold(prefix, "stage4_ckm")
            else:
                t_f1, _ = f1_optimal_threshold(y_tr, p_tr, sample_weight=None)

            prob_cis = bootstrap_probabilistic_cis(
                y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
            )
            for metric in ["auroc", "auprc", "brier", "calibration_slope"]:
                point, lo, hi = prob_cis[metric]
                rows.append({
                    "cohort": prefix, "model": model_name, "metric": metric,
                    "threshold_type": "probabilistic", "threshold_value": np.nan,
                    "point_estimate": point, "ci_lower": lo, "ci_upper": hi,
                    "ci_method": "naive_weighted",
                })
            cm_cis = bootstrap_confusion_cis(
                y_te, p_te, t_f1, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
            )
            point, lo, hi = cm_cis["f1"]
            rows.append({
                "cohort": prefix, "model": model_name, "metric": "f1",
                "threshold_type": "f1_optimal", "threshold_value": t_f1,
                "point_estimate": point, "ci_lower": lo, "ci_upper": hi,
                "ci_method": "naive_weighted",
            })
            print(f"Phase F naive_weighted {prefix} {model_name}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table5_phase_f_comparison.csv", index=False)
    return out


def supplementary_s1() -> pd.DataFrame:
    frames = []
    for outcome in PRIMARY_OUTCOMES:
        path = OUT / f"threshold_metrics_{outcome}_all.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError("threshold_metrics_*_all.csv missing")
    all_df = pd.concat(frames, ignore_index=True)
    out = all_df[all_df.weight_spec == "unweighted"].copy()
    out.to_csv(TABLE_DIR / "supplementary_table_s1_all_models.csv", index=False)
    return out


def supplementary_s2() -> pd.DataFrame:
    path = OUT / "F1_IMPROVEMENT_SUMMARY.md"
    # structured from underlying comparison CSVs
    rows = []
    for fname in ["class_balance_comparison.csv", "tree_vs_lr_comparison.csv",
                  "interaction_lr_results.csv", "smote_results.csv"]:
        p = OUT / fname
        if p.exists():
            sub = pd.read_csv(p)
            sub["source_file"] = fname
            rows.append(sub)
    if rows:
        out = pd.concat(rows, ignore_index=True, sort=False)
    else:
        out = pd.DataFrame({"note": ["See F1_IMPROVEMENT_SUMMARY.md"]})
    out.to_csv(TABLE_DIR / "supplementary_table_s2_f1_improvement.csv", index=False)
    return out


def supplementary_s3() -> pd.DataFrame:
    comp_path = OUT / "ci_spec_comparison.csv"
    if not comp_path.exists():
        raise FileNotFoundError(comp_path)
    out = pd.read_csv(comp_path)
    out["footnote"] = (
        "Design-aware CIs use PSU-within-stratum resampling on individual-level test splits; "
        "interpret as approximate sensitivity analysis."
    )
    out.to_csv(TABLE_DIR / "supplementary_table_s3_design_sensitivity.csv", index=False)
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["1", "2", "3", "4", "5", "s1", "s2", "s3", "all"], default="all")
    args = ap.parse_args()
    _ensure_dirs()
    seeds = load_seeds()["phase4"]

    steps = {
        "1": table1_cohort_characteristics,
        "2": lambda: table2_discrimination(seeds),
        "3": table3_f1_optimal,
        "4": lambda: table4_transport(seeds),
        "5": lambda: table5_phase_f(seeds),
        "s1": supplementary_s1,
        "s2": supplementary_s2,
        "s3": supplementary_s3,
    }
    run = list(steps.keys()) if args.only == "all" else [args.only]
    for key in run:
        steps[key]()
        print(f"Wrote table {key}", flush=True)
    print(f"Manuscript tables -> {TABLE_DIR}", flush=True)


if __name__ == "__main__":
    main()
