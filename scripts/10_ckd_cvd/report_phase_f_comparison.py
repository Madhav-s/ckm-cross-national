"""One-off Phase F metrics: composite vs Ndumele-only Stage 4 (for comparison report)."""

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

import pandas as pd

from common import load_seeds
from f1_threshold_utils import f1_optimal_threshold
from manuscript_common import load_f1_optimal_threshold
from metrics_utils import bootstrap_confusion_cis, bootstrap_probabilistic_cis
from outcome_definitions import construct_outcomes
from phase4_runner import N_BOOT, _weights, load_primary_split_indices
from prep_data import get_outcome_y
from run_manuscript_tables import CONFIGS, _phase_f_probs
from run_comparative_stage4 import or_combine, stacked_probs
from model_runner import fit_model_probs, load_hp_map
from feature_sets import feature_list_for_outcome


def _phase_f_probs_ndumele(cfg, seeds: dict):
    """Same as table5 Phase F but y = stage4_ckm_ndumele."""
    import numpy as np

    df = pd.read_parquet(cfg.data_path)
    outcomes = construct_outcomes(df, cohort=cfg.name)
    y_s4 = outcomes["stage4_ckm_ndumele"].fillna(0).astype(int).to_numpy()
    y_ckd = get_outcome_y(outcomes, "ckd_severe")
    y_cvd = get_outcome_y(outcomes, "cvd")
    train_idx, test_idx = load_primary_split_indices(cfg, df)
    from run_manuscript_tables import intersection_features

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
    train_probs = {"direct_stage4": p_direct_tr, "or_combined": p_or_tr, "stacked_meta": p_stack_tr}
    test_probs = {"direct_stage4": p_direct, "or_combined": p_or_te, "stacked_meta": p_stack_te}
    return y_tr, y_te, train_probs, test_probs


def metrics_table(label: str, cfg, seeds: dict, *, ndumele: bool) -> pd.DataFrame:
    df = pd.read_parquet(cfg.data_path)
    _, test_idx = load_primary_split_indices(cfg, df)
    sw = _weights(cfg, df, test_idx, weighted=True)
    if ndumele:
        y_tr, y_te, train_probs, test_probs = _phase_f_probs_ndumele(cfg, seeds)
        prefix = cfg.output_prefix
    else:
        y_tr, y_te, train_probs, test_probs = _phase_f_probs(cfg, seeds)
        prefix = cfg.output_prefix

    rows = []
    for model_name, p_te in test_probs.items():
        p_tr = train_probs[model_name]
        if model_name == "direct_stage4" and not ndumele:
            t_f1 = load_f1_optimal_threshold(prefix, "stage4_ckm")
        else:
            t_f1, _ = f1_optimal_threshold(y_tr, p_tr, sample_weight=None)
        prob_cis = bootstrap_probabilistic_cis(
            y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
        )
        cm_cis = bootstrap_confusion_cis(
            y_te, p_te, t_f1, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw,
        )
        for metric in ("auroc", "auprc", "calibration_slope"):
            pt, lo, hi = prob_cis[metric]
            rows.append({
                "definition": label, "cohort": prefix, "model": model_name,
                "metric": metric, "point_estimate": pt, "ci_lower": lo, "ci_upper": hi,
            })
        pt, lo, hi = cm_cis["f1"]
        rows.append({
            "definition": label, "cohort": prefix, "model": model_name,
            "metric": "f1", "point_estimate": pt, "ci_lower": lo, "ci_upper": hi,
        })
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = ROOT / "outputs" / "ckd_cvd" / "comparative"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    frames = []
    for prefix, cfg in CONFIGS.items():
        frames.append(metrics_table("pre_Ndumele_CVD_only", cfg, seeds, ndumele=True))
        print(f"Pre-fix metrics {prefix}", flush=True)
        frames.append(metrics_table("post_composite_CVD_or_eGFR30", cfg, seeds, ndumele=False))
        print(f"Post-fix metrics {prefix}", flush=True)
    full = pd.concat(frames, ignore_index=True)
    full.to_csv(out_dir / "phase_f_definition_comparison.csv", index=False)
    print(f"Wrote {out_dir / 'phase_f_definition_comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
