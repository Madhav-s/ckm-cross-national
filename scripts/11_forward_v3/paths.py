"""Central paths for forward_v3 pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_V3 = ROOT / "outputs" / "forward_v3"
OUT_ARTIFACTS = OUT_V3 / "_artifacts"
OUT_LOGS = OUT_V3 / "logs"
OUT_SPLITS_V3 = OUT_V3 / "splits"
OUT_MODELS = OUT_V3 / "models"
OUT_METRICS = OUT_V3 / "metrics"
OUT_MANUSCRIPT = OUT_V3 / "manuscript_tables"
OUT_FIGURES = OUT_V3 / "figures"
OUT_TRANSPORT = OUT_V3 / "transport"
OUT_CALIBRATION = OUT_V3 / "calibration"
OUT_DCA = OUT_V3 / "dca"
OUT_DIAGNOSTICS = OUT_V3 / "diagnostics"
OUT_AUDIT = OUT_V3 / "audit"
OUT_AUDIT_TABLES = OUT_AUDIT / "manuscript_tables_audited"
OOF_THRESHOLDS_V34 = OUT_V3 / "fix_v3_4" / "oof_thresholds.json"

# Frozen v2 references (read-only)
OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_CKD_CVD = ROOT / "outputs" / "ckd_cvd"
V2_SPLITS = OUT_V2 / "splits"
SET_B_V2_INTERSECTION = OUT_V2 / "set_b_v2_intersection_final.csv"
FEATURE_SETS_V3 = OUT_V3 / "feature_sets_v3.yaml"
HASH_BASELINE = OUT_ARTIFACTS / "hash_baseline.csv"
BEST_MODEL_CONFIG = OUT_ARTIFACTS / "best_ordinal_model.json"

DATA_NHANES = ROOT / "data" / "processed" / "nhanes_processed.parquet"
DATA_KNHANES = ROOT / "data" / "processed" / "knhanes_processed.parquet"

SCRIPTS_V2 = ROOT / "scripts" / "11_forward_v2"

CATEGORICAL_V3 = ["alcohol_category", "pa_category", "education_2level", "on_ras_blocker", "on_statin"]

ORDINAL_MAPS = {
    "alcohol_category": {"none": 0, "moderate": 1, "heavy": 2},
    "pa_category": {"inactive": 0, "meets": 1, "exceeds": 2},
    "education_2level": {"<=HS": 0, "college_plus": 1},
}

CKD_EXCLUDE = {
    "serum_creatinine",
    "egfr_ckd_epi_2021",
    "urine_albumin",
    "urine_creatinine",
    "uacr",
    "bun",
    "bun_creatinine_ratio",
}
CVD_EXCLUDE = {
    "self_reported_mi",
    "self_reported_angina",
    "self_reported_stroke",
    "self_reported_chd",
    "self_reported_hf",
    "on_antihypertensive",
    "on_lipid_lowering",
    "on_glucose_lowering",
    "on_ras_blocker",
    "on_statin",
    "prevent_10yr_total_cvd",
}
