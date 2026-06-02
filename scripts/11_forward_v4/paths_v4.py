"""Central paths for forward_v4 albuminuria pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V4 = ROOT / "outputs" / "forward_v4"
OUT_ARTIFACTS = OUT_V4 / "_artifacts"
OUT_DATA_AUDIT = OUT_V4 / "data_audit"
OUT_PROCESSED = OUT_V4 / "processed"
OUT_INTERNAL = OUT_V4 / "internal"
OUT_TRANSPORT = OUT_V4 / "transport"
OUT_SENSITIVITY = OUT_V4 / "sensitivity"
OUT_DCA = OUT_V4 / "dca"
OUT_MANUSCRIPT = OUT_V4 / "manuscript"

# Frozen read-only references
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_V3 = ROOT / "outputs" / "forward_v3"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"
V2_SPLITS = OUT_V2 / "splits"
SET_B_V2_INTERSECTION = OUT_V2 / "set_b_v2_intersection_final.csv"
FEATURE_SETS_V2 = OUT_V2 / "feature_sets_v2.yaml"
VERIFIED_SEEDS = OUT_V3 / "audit" / "verified_seeds.json"

DATA_NHANES = ROOT / "data" / "processed" / "nhanes_processed.parquet"
DATA_KNHANES = ROOT / "data" / "processed" / "knhanes_processed.parquet"
DATA_NHANES_CSV = ROOT / "data" / "processed" / "nhanes_processed.csv"
DATA_KNHANES_CSV = ROOT / "data" / "processed" / "knhanes_processed.csv"

NHANES_V4 = OUT_PROCESSED / "nhanes_processed_v4.parquet"
KNHANES_V4 = OUT_PROCESSED / "knhanes_processed_v4.parquet"
FEATURE_SET_V4 = OUT_V4 / "feature_set_v4.yaml"
HASH_BASELINE_GUARD = OUT_ARTIFACTS / "hash_baseline_v4_guard.csv"

GUARD_DIRS = [OUT_V2, OUT_CKD_CVD, OUT_V3]

EGFR_COL = "egfr_ckd_epi_2021"
LABEL_COL = "albuminuria_uacr30"
UACR_COL = "uacr"

SCRIPTS_V3 = ROOT / "scripts" / "11_forward_v3"
SCRIPTS_V2 = ROOT / "scripts" / "11_forward_v2"
