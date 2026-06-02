"""Constants for F1-push experiment (isolated from primary pipeline)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "outputs" / "ckd_cvd" / "f1_push"

SEED = 42
N_BOOT = int(os.environ.get("CKM_F1_PUSH_N_BOOT", "1000"))
F1_WIN_DELTA = 0.02
AUROC_MAX_DROP = 0.02

# Priority order (target cells first)
CELLS = [
    ("knhanes", "cvd"),
    ("knhanes", "stage4_ckm"),
    ("knhanes", "ckd_lab"),
    ("nhanes", "cvd"),
    ("nhanes", "stage4_ckm"),
    ("nhanes", "ckd_lab"),
]

OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]

EXCLUDED_PRIMARY_SUBDIRS = frozenset(
    {
        "methodological_fixes",
        "supplementary_ml",
        "split_robustness",
        "f1_push",
        "diagnostics",
    }
)

CASCADE_STAGE1_THRESHOLD = 0.3
UTILITY_FN_FP_RATIOS = list(range(1, 11))  # w_FN / w_FP = 1..10
