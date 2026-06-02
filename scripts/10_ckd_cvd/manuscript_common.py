"""Shared helpers for manuscript CI production."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
PRED_DIR = OUT / "predictions"
MANUSCRIPT = ROOT / "manuscript"
TABLE_DIR = MANUSCRIPT / "tables"
FIG_DIR = MANUSCRIPT / "figures"

OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm", "advanced_ckm"]
PRIMARY_OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]
OUTCOME_LABELS = {
    "ckd_lab": "CKD-lab",
    "cvd": "CVD",
    "stage4_ckm": "Stage4_CKM",
    "advanced_ckm": "Stage34_CKM",
}
THRESHOLDS = [("fixed_0.3", 0.3), ("fixed_0.5", 0.5)]
MODEL = "logistic_regression"
PROB_METRICS = ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"]
CLASS_METRICS = ["sensitivity", "specificity", "ppv", "npv", "f1", "balanced_accuracy"]


def load_f1_optimal_threshold(cohort: str, outcome: str) -> float:
    lookup = "stage4_ckm" if outcome == "advanced_ckm" else outcome
    t = pd.read_csv(OUT / "f1_optimal_thresholds.csv")
    row = t[
        (t.cohort == cohort)
        & (t.outcome == lookup)
        & (t.model == MODEL)
        & (t.weight_spec == "unweighted")
    ]
    if row.empty:
        raise KeyError(f"Missing f1_optimal threshold for {cohort} {lookup}")
    return float(row.iloc[0].f1_optimal_threshold)


def load_test_predictions(cfg, outcome: str, seeds: dict) -> tuple[np.ndarray, np.ndarray]:
    from feature_sets import feature_list_for_outcome
    from model_runner import fit_model_probs, load_hp_map
    from outcome_definitions import construct_outcomes
    from phase4_runner import load_primary_split_indices
    from prep_data import get_outcome_y

    if outcome == "advanced_ckm":
        df = pd.read_parquet(cfg.data_path)
        outcomes_df = construct_outcomes(df, cohort=cfg.name)
        y = get_outcome_y(outcomes_df, outcome)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        features = feature_list_for_outcome("stage4_ckm")
        hp = load_hp_map(cfg.hp_path).get(MODEL, {"C": 1.0})
        _, _, y_te, p_te = fit_model_probs(
            cfg, df, train_idx, test_idx, y, features, MODEL, hp,
            seed=seeds["torch_seed"], use_gpu=False, device_name=None,
            weighted=False,
        )
        return y_te, p_te

    path = PRED_DIR / f"{cfg.output_prefix}_{outcome}_{MODEL}.csv"
    pred = pd.read_csv(path)
    te = pred[pred.split == "test"]
    return te.true_label.to_numpy(dtype=int), te.predicted_probability.to_numpy(dtype=float)


def test_counts(cfg, outcome: str, seeds: dict) -> tuple[int, int]:
    y_te, _ = load_test_predictions(cfg, outcome, seeds)
    return len(y_te), int(y_te.sum())


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    mask = ~np.isnan(values) & ~np.isnan(weights) & (weights > 0)
    v = values[mask]
    w = weights[mask]
    if v.size == 0:
        return np.nan
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cw = np.cumsum(w)
    cw_norm = (cw - 0.5 * w) / w.sum()
    return float(np.interp(q, cw_norm, v))
