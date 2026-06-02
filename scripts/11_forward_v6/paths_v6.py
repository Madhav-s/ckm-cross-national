"""Central paths for forward_v6 4-class ordinal CKM pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V6 = ROOT / "outputs" / "forward_v6"
OUT_ARTIFACTS = OUT_V6 / "_artifacts"
OUT_DATA_AUDIT = OUT_V6 / "data_audit"
OUT_PROCESSED = OUT_V6 / "processed"
OUT_INTERNAL = OUT_V6 / "internal"
OUT_TRANSPORT = OUT_V6 / "transport"
OUT_SENSITIVITY = OUT_V6 / "sensitivity"
OUT_DCA = OUT_V6 / "dca"
OUT_MANUSCRIPT = OUT_V6 / "manuscript"

# Frozen read-only references
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_V3 = ROOT / "outputs" / "forward_v3"  # frozen read-only
OUT_V4 = ROOT / "outputs" / "forward_v4"
OUT_V5 = ROOT / "outputs" / "forward_v5"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"
V2_SPLITS = OUT_V2 / "splits"
VERIFIED_SEEDS = OUT_V3 / "audit" / "verified_seeds.json"

DATA_NHANES = ROOT / "data" / "processed" / "nhanes_processed.parquet"
DATA_KNHANES = ROOT / "data" / "processed" / "knhanes_processed.parquet"

NHANES_V6 = OUT_PROCESSED / "nhanes_processed_v6.parquet"
KNHANES_V6 = OUT_PROCESSED / "knhanes_processed_v6.parquet"
HASH_BASELINE_GUARD = OUT_ARTIFACTS / "hash_baseline_v6_guard.csv"

GUARD_DIRS = [OUT_V2, OUT_CKD_CVD, OUT_V3, OUT_V4, OUT_V5]

LABEL_5 = "ckm_stage_option_b"
LABEL_4 = "ckm_stage_4class"
UACR_COL = "uacr"
NUM_CLASS = 4
V34_ALPHA = 0.5
N_BOOT = 2000

SCRIPTS_V3 = ROOT / "scripts" / "11_forward_v3"
SCRIPTS_V2 = ROOT / "scripts" / "11_forward_v2"
