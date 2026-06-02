"""Central paths for forward_v7_1 enhancement pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V7_1 = ROOT / "outputs" / "forward_v7_1"
OUT_ARTIFACTS = OUT_V7_1 / "_artifacts"
OUT_SURVEY = OUT_V7_1 / "survey"
OUT_SUBGROUPS = OUT_V7_1 / "subgroups"
OUT_PREVENT = OUT_V7_1 / "prevent"
OUT_MANUSCRIPT = OUT_V7_1 / "manuscript"

# Frozen read-only references
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_V3 = ROOT / "outputs" / "forward_v3"
OUT_V4 = ROOT / "outputs" / "forward_v4"
OUT_V5 = ROOT / "outputs" / "forward_v5"
OUT_V6 = ROOT / "outputs" / "forward_v6"
OUT_V6_1 = ROOT / "outputs" / "forward_v6_1"
OUT_V6_2 = ROOT / "outputs" / "forward_v6_2"
OUT_V6_3 = ROOT / "outputs" / "forward_v6_3"
OUT_V7 = ROOT / "outputs" / "forward_v7"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"

V2_SPLITS = OUT_V2 / "splits"
VERIFIED_SEEDS = OUT_V3 / "audit" / "verified_seeds.json"
NHANES_V6_3 = OUT_V6_3 / "processed" / "nhanes_processed_v6_3.parquet"
TUNED_CONFIG_V6_3 = OUT_V6_3 / "internal" / "tuned_config.json"
TABLE1_V6_3 = OUT_V6_3 / "manuscript" / "table1_nhanes_internal.csv"
V7_PREVENT_CSV = OUT_V7 / "prevent_comparison" / "prevent_vs_ordinal.csv"

HASH_BASELINE_GUARD = OUT_ARTIFACTS / "hash_baseline_guard.csv"

GUARD_DIRS = [
    OUT_V2,
    OUT_CKD_CVD,
    OUT_V3,
    OUT_V4,
    OUT_V5,
    OUT_V6,
    OUT_V6_1,
    OUT_V6_2,
    OUT_V6_3,
    OUT_V7,
]

LABEL_4_ECG = "ckm_stage_4class_ecg"
NUM_CLASS = 4
V6_3_BASELINE_QWK = 0.656
QWK_GATE_TOLERANCE = 0.005
PSU_COL = "SDMVPSU"

PREDICTIONS_PARQUET = OUT_SURVEY / "nhanes_test_predictions.parquet"
IMPUTER_AUDIT_JSON = OUT_SURVEY / "imputer_audit.json"
TUNED_CONFIG_NESTED = OUT_SURVEY / "tuned_config_nested_impute.json"
PSU_HOLDOUT_CSV = OUT_SURVEY / "psu_holdout_qwk.csv"
DESIGN_CI_MD = OUT_SURVEY / "design_ci_method.md"

DIABETIC_CALIB_CSV = OUT_SUBGROUPS / "diabetic_calibration.csv"
DIABETIC_CALIB_PNG = OUT_SUBGROUPS / "diabetic_calibration.png"

PREVENT_NONCIRCULAR_CSV = OUT_PREVENT / "non_circular_comparison.csv"
PREVENT_CONFUSION_CSV = OUT_PREVENT / "prevent_confusion_matrix.csv"

FINAL_CHECKPOINT = OUT_V7_1 / "FINAL_CHECKPOINT_v7_1.md"
