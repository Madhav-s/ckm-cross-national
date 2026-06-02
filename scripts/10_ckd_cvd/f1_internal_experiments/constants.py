"""Constants for F1 internal experiments (NHANES CKD-lab only)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = ROOT / "outputs" / "ckd_cvd" / "f1_internal_experiments"

SEED = 42
N_BOOT = int(os.environ.get("CKM_F1_INTERNAL_N_BOOT", "1000"))
OUTCOME = "ckd_lab"
COHORT = "nhanes"

# Primary baseline (NHANES CKD-lab LR, unweighted, f1_optimal)
PRIMARY_F1 = 0.5138339920948617
PRIMARY_AUROC = 0.8017996545851308
PRIMARY_THRESHOLD = 0.6000000000000002
PRIMARY_TRAIN_N = 4661
PRIMARY_TEST_N = 2331
PRIMARY_SENSITIVITY = 0.5882352941176471
PRIMARY_SPECIFICITY = 0.8358920063525676
PRIMARY_PPV = 0.4561403508771929

# Primary RF baseline (NHANES CKD-lab, unweighted, f1_optimal)
PRIMARY_RF_F1 = 0.5064478311840562
PRIMARY_RF_AUROC = 0.8017613283860598
PRIMARY_RF_SENSITIVITY = 0.4886877828054298
PRIMARY_RF_SPECIFICITY = 0.8967707781895182
PRIMARY_RF_PPV = 0.5255474452554745

LR_C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
COST_FN_FP_RATIOS = [1, 2, 3, 5, 7, 10]
F1_WIN_VS_RF = 0.02

TARGET_PSU_SAMPLE = 30
SMOTE_REPRO_TOLERANCE = 0.01

EXCLUDED_PRIMARY_SUBDIRS = frozenset(
    {
        "methodological_fixes",
        "supplementary_ml",
        "split_robustness",
        "f1_push",
        "f1_internal_experiments",
        "diagnostics",
    }
)

EXP3_WARNING = """\
WARNING — READ THIS FIRST

This experiment manipulates the test set distribution. The resulting
F1 score is NOT comparable to the primary F1. F1 is mathematically
dependent on positive class proportion in the evaluation set; removing
true negatives artificially raises the positive proportion, which
mechanically inflates PPV and therefore F1, with NO change to the
underlying model or its actual discriminative ability.

This number reflects "F1 on an artificially enriched test population,"
not "model improvement." Do not present this number in any document
without this caveat. This experiment is for internal curiosity only.

The correct interpretation: this shows what F1 WOULD be in a
hypothetical population where CKD prevalence was higher. It does NOT
show that any modeling change improved the model.
"""

EXP3_INTERPRETATION_NOTE = (
    "F1 inflated by test-set manipulation (50% TN removal); not model improvement"
)
