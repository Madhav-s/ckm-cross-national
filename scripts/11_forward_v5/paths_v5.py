"""Central paths for forward_v5 cardio-metabolic disease pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V5 = ROOT / "outputs" / "forward_v5"
OUT_ARTIFACTS = OUT_V5 / "_artifacts"
OUT_DATA_AUDIT = OUT_V5 / "data_audit"
OUT_PROCESSED = OUT_V5 / "processed"
OUT_INTERNAL = OUT_V5 / "internal"
OUT_TRANSPORT = OUT_V5 / "transport"
OUT_SENSITIVITY = OUT_V5 / "sensitivity"
OUT_DCA = OUT_V5 / "dca"
OUT_MANUSCRIPT = OUT_V5 / "manuscript"

# Frozen read-only references
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_V3 = ROOT / "outputs" / "forward_v3"
OUT_V4 = ROOT / "outputs" / "forward_v4"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"
V2_SPLITS = OUT_V2 / "splits"
SET_B_V2_INTERSECTION = OUT_V2 / "set_b_v2_intersection_final.csv"
FEATURE_SETS_V2 = OUT_V2 / "feature_sets_v2.yaml"
VERIFIED_SEEDS = OUT_V3 / "audit" / "verified_seeds.json"

RAW_NHANES = ROOT / "data" / "raw" / "nhanes"
RAW_KNHANES = ROOT / "data" / "raw" / "knhanes"

NHANES_V4 = OUT_V4 / "processed" / "nhanes_processed_v4.parquet"
KNHANES_V4 = OUT_V4 / "processed" / "knhanes_processed_v4.parquet"
NHANES_V5 = OUT_PROCESSED / "nhanes_processed_v5.parquet"
KNHANES_V5 = OUT_PROCESSED / "knhanes_processed_v5.parquet"
FEATURE_SET_V5 = OUT_V5 / "feature_set_v5.yaml"
HASH_BASELINE_GUARD = OUT_ARTIFACTS / "hash_baseline_v5_guard.csv"

GUARD_DIRS = [OUT_V2, OUT_CKD_CVD, OUT_V3, OUT_V4]

EGFR_COL = "egfr_ckd_epi_2021"
UACR_COL = "uacr"
LABEL_COL = "cardio_metabolic_disease"
DM_COL = "self_report_diabetes"
CVD_COL = "cvd_harmonized_3item"

SCRIPTS_V3 = ROOT / "scripts" / "11_forward_v3"
SCRIPTS_V2 = ROOT / "scripts" / "11_forward_v2"
SCRIPTS_CKD = ROOT / "scripts" / "10_ckd_cvd"
