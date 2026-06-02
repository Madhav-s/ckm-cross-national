"""Central paths for forward_v6_1 derived-feature ordinal pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V6_1 = ROOT / "outputs" / "forward_v6_1"
OUT_ARTIFACTS = OUT_V6_1 / "_artifacts"
OUT_AUDIT = OUT_V6_1 / "audit"
OUT_PROCESSED = OUT_V6_1 / "processed"
OUT_INTERNAL = OUT_V6_1 / "internal"
OUT_TRANSPORT = OUT_V6_1 / "transport"
OUT_SENSITIVITY = OUT_V6_1 / "sensitivity"
OUT_DCA = OUT_V6_1 / "dca"
OUT_MANUSCRIPT = OUT_V6_1 / "manuscript"

# Frozen read-only references
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_V3 = ROOT / "outputs" / "forward_v3"
OUT_V4 = ROOT / "outputs" / "forward_v4"
OUT_V5 = ROOT / "outputs" / "forward_v5"
OUT_V6 = ROOT / "outputs" / "forward_v6"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"
V2_SPLITS = OUT_V2 / "splits"
VERIFIED_SEEDS = OUT_V3 / "audit" / "verified_seeds.json"
SET_B_V2 = OUT_V2 / "set_b_v2_intersection_final.csv"

NHANES_V6 = OUT_V6 / "processed" / "nhanes_processed_v6.parquet"
KNHANES_V6 = OUT_V6 / "processed" / "knhanes_processed_v6.parquet"
NHANES_V6_1 = OUT_PROCESSED / "nhanes_processed_v6_1.parquet"
KNHANES_V6_1 = OUT_PROCESSED / "knhanes_processed_v6_1.parquet"
HASH_BASELINE_GUARD = OUT_ARTIFACTS / "hash_baseline_v6_1_guard.csv"

GUARD_DIRS = [OUT_V2, OUT_CKD_CVD, OUT_V3, OUT_V4, OUT_V5, OUT_V6]

LABEL_4 = "ckm_stage_4class"
UACR_COL = "uacr"
NUM_CLASS = 4
V6_LOCKED_THRESHOLDS = [0.65, 0.55, 0.35]
V6_LOCKED_ALPHA = 0.5
N_BOOT = 2000

SCRIPTS_V3 = ROOT / "scripts" / "11_forward_v3"
SCRIPTS_V2 = ROOT / "scripts" / "11_forward_v2"
SCRIPTS_V5 = ROOT / "scripts" / "11_forward_v5"

# v6 baseline reference (read-only)
V6_BASELINE_QWK = 0.578
V6_BASELINE_QWK_CI = (0.545, 0.609)
