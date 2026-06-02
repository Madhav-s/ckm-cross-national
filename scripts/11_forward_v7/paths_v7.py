"""Central paths for forward_v7 enhancement pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V7 = ROOT / "outputs" / "forward_v7"
OUT_ARTIFACTS = OUT_V7 / "_artifacts"
OUT_AUDIT = OUT_V7 / "audit"
OUT_RECALIBRATION = OUT_V7 / "recalibration"
OUT_CALIBRATION = OUT_V7 / "calibration"
OUT_TEMPORAL = OUT_V7 / "temporal"
OUT_DCA = OUT_V7 / "dca"
OUT_TRANSPORT_DECOMP = OUT_V7 / "transport_decomposition"
OUT_PREVENT = OUT_V7 / "prevent_comparison"
OUT_PROCESSED = OUT_V7 / "processed"

# Frozen read-only references (v2–v6_3)
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_V3 = ROOT / "outputs" / "forward_v3"
OUT_V4 = ROOT / "outputs" / "forward_v4"
OUT_V5 = ROOT / "outputs" / "forward_v5"
OUT_V6 = ROOT / "outputs" / "forward_v6"
OUT_V6_1 = ROOT / "outputs" / "forward_v6_1"
OUT_V6_2 = ROOT / "outputs" / "forward_v6_2"
OUT_V6_3 = ROOT / "outputs" / "forward_v6_3"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"

V2_SPLITS = OUT_V2 / "splits"
VERIFIED_SEEDS = OUT_V3 / "audit" / "verified_seeds.json"
SET_B_V2 = OUT_V2 / "set_b_v2_intersection_final.csv"

DATA_RAW_NHANES = ROOT / "data" / "raw" / "nhanes"
NHANES_FILES_PY = ROOT / "scripts" / "01_nhanes_acquisition" / "nhanes_files.py"

NHANES_V6_3 = OUT_V6_3 / "processed" / "nhanes_processed_v6_3.parquet"
KNHANES_V6_3 = OUT_V6_3 / "processed" / "knhanes_processed_v6_3.parquet"
TUNED_CONFIG_V6_3 = OUT_V6_3 / "internal" / "tuned_config.json"
RECAL_CONFIG_V6_3 = OUT_V6_3 / "transport" / "recalibrated_config.json"
V5_THRESHOLD_JSON = OUT_V5 / "internal" / "threshold.json"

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
]

LABEL_4 = "ckm_stage_4class"
LABEL_4_ECG = "ckm_stage_4class_ecg"
NUM_CLASS = 4
N_BOOT = 2000
V6_3_BASELINE_QWK = 0.656
V6_3_QWK_TOLERANCE = 0.002
DIABETIC_CAL_SEED_OFFSET = 1
