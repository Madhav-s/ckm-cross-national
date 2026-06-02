"""Central paths for forward_v6_3 enhancement pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V6_3 = ROOT / "outputs" / "forward_v6_3"
OUT_ARTIFACTS = OUT_V6_3 / "_artifacts"
OUT_AUDIT = OUT_V6_3 / "audit"
OUT_PROCESSED = OUT_V6_3 / "processed"
OUT_INTERNAL = OUT_V6_3 / "internal"
OUT_TRANSPORT = OUT_V6_3 / "transport"
OUT_SENSITIVITY = OUT_V6_3 / "sensitivity"
OUT_DCA = OUT_V6_3 / "dca"
OUT_MANUSCRIPT = OUT_V6_3 / "manuscript"

# Frozen read-only references
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_V3 = ROOT / "outputs" / "forward_v3"
OUT_V4 = ROOT / "outputs" / "forward_v4"
OUT_V5 = ROOT / "outputs" / "forward_v5"
OUT_V6 = ROOT / "outputs" / "forward_v6"
OUT_V6_1 = ROOT / "outputs" / "forward_v6_1"
OUT_V6_2 = ROOT / "outputs" / "forward_v6_2"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"
V2_SPLITS = OUT_V2 / "splits"
VERIFIED_SEEDS = OUT_V3 / "audit" / "verified_seeds.json"
SET_B_V2 = OUT_V2 / "set_b_v2_intersection_final.csv"

DATA_RAW_NHANES = ROOT / "data" / "raw" / "nhanes"
DATA_RAW_KNHANES = ROOT / "data" / "raw" / "knhanes"
NHANES_MANIFEST = DATA_RAW_NHANES / "manifest.sha256"
NHANES_FILES_PY = ROOT / "scripts" / "01_nhanes_acquisition" / "nhanes_files.py"
CODEBOOK_INVENTORY = ROOT / "outputs" / "codebook_comparison" / "full_variable_inventory.csv"

NHANES_V6_2 = OUT_V6_2 / "processed" / "nhanes_processed_v6_2.parquet"
KNHANES_V6_2 = OUT_V6_2 / "processed" / "knhanes_processed_v6_2.parquet"
NHANES_V6_3 = OUT_PROCESSED / "nhanes_processed_v6_3.parquet"
KNHANES_V6_3 = OUT_PROCESSED / "knhanes_processed_v6_3.parquet"
HASH_BASELINE_GUARD = OUT_ARTIFACTS / "hash_baseline_guard.csv"

GUARD_DIRS = [OUT_V2, OUT_CKD_CVD, OUT_V3, OUT_V4, OUT_V5, OUT_V6, OUT_V6_1, OUT_V6_2]

LABEL_4 = "ckm_stage_4class"
LABEL_4_ECG = "ckm_stage_4class_ecg"
LABEL_4_SEVERE_ALB = "ckm_stage_4class_severe_alb"
ECG_FLAG = "ecg_subclinical_cvd"
UACR_COL = "uacr"
NUM_CLASS = 4
V6_LOCKED_THRESHOLDS = [0.65, 0.55, 0.35]
V6_2_BASELINE_QWK = 0.656
V6_3_GATE_QWK = 0.660
V6_3_RECAL_STAGE3_GATE = 0.15
N_BOOT = 2000

# ECG audit gate thresholds (Fix v6.3.0)
ECG_GATE_MIN_VALID = 5000
ECG_GATE_MIN_ABNORMAL = 500
