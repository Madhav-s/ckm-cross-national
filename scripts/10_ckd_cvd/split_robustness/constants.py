"""Paths and constants for split robustness pass."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "outputs" / "ckd_cvd" / "split_robustness"

import os

SEED = 42
N_BOOT = int(os.environ.get("CKM_SPLIT_ROBUST_N_BOOT", "1000"))
OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]
MODELS = ["logistic_regression", "random_forest", "xgboost"]
WEIGHT_SPECS = ["unweighted", "weighted"]
TRAIN_FRAC = 1.0 / 3.0
TRAIN_FRAC_TOLERANCE = 0.02
STRATIFY_PP_TOLERANCE = 0.01
DELTA_AUROC_FLAG = 0.03
LEARNING_FRACS = [0.10, 0.20, 0.33, 0.50, 0.67, 0.80, 0.90]
HOLDOUT_FRAC = 0.10

EXCLUDED_PRIMARY_SUBDIRS = frozenset(
    {"methodological_fixes", "supplementary_ml", "split_robustness"}
)
