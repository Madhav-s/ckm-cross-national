"""Central paths for forward_v2 pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def ensure_import_paths() -> None:
    import sys

    for p in (
        ROOT / "scripts" / "03_harmonization",
        ROOT / "scripts" / "10_ckd_cvd",
        ROOT / "scripts" / "06_phase4",
        ROOT / "scripts" / "08_phase6",
    ):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


ensure_import_paths()
SCRIPTS_HARM = ROOT / "scripts" / "03_harmonization"
SCRIPTS_CKD = ROOT / "scripts" / "10_ckd_cvd"
SCRIPTS_PHASE4 = ROOT / "scripts" / "06_phase4"
SCRIPTS_PHASE6 = ROOT / "scripts" / "08_phase6"

OUT_V2 = ROOT / "outputs" / "forward_v2"
OUT_BASELINE = OUT_V2 / "baseline_snapshot"
OUT_SPLITS = OUT_V2 / "splits"
OUT_MODELS = OUT_V2 / "models"
OUT_METRICS = OUT_V2 / "metrics"
OUT_TRANSPORT = OUT_V2 / "transport"
OUT_CALIBRATION = OUT_V2 / "calibration"
OUT_MANUSCRIPT = OUT_V2 / "manuscript_tables"
OUT_DCA = OUT_V2 / "dca"

DATA_NHANES = ROOT / "data" / "processed" / "nhanes_processed.parquet"
DATA_KNHANES = ROOT / "data" / "processed" / "knhanes_processed.parquet"

SET_B_V2_INTERSECTION = OUT_V2 / "set_b_v2_intersection_final.csv"
FEATURE_SETS_V2 = OUT_V2 / "feature_sets_v2.yaml"

# Locked Phase 4 / CKD-CVD Set B (23 features)
SET_B_BASE = [
    "bun",
    "bun_creatinine_ratio",
    "tg_hdl_ratio",
    "tc_hdl_ratio",
    "ldl_hdl_ratio",
    "non_hdl",
    "alt",
    "ast",
    "hemoglobin",
    "hematocrit",
    "rbc",
    "wbc",
    "platelets",
    "alcohol_category",
    "pa_met_min_week",
    "pa_category",
    "education_2level",
    "indfmpir",
    "income_quintile_harmonized",
    "uric_acid",
    "mcv",
    "mch",
    "mchc",
]

SET_B_V2_CANDIDATES = [
    "homa_ir",
    "hscrp_mg_l",
    "bp_sbp_sd",
    "bp_dbp_sd",
    "waist_height_ratio",
    "on_ras_blocker",
    "on_statin",
    "on_sglt2i",
    "on_glp1ra",
]

CATEGORICAL_V2 = ["alcohol_category", "pa_category", "education_2level"]

ORDINAL_MAPS = {
    "alcohol_category": {"none": 0, "moderate": 1, "heavy": 2},
    "pa_category": {"inactive": 0, "meets": 1, "exceeds": 2},
    "education_2level": {"<=HS": 0, "college_plus": 1},
}
