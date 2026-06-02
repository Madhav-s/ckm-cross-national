"""D5 - side-by-side missingness comparison.

For every shared analytic variable across NHANES and KNHANES processed
datasets, compute n_missing and pct_missing in each dataset, sorted by the
maximum percentage missing across the two. Flag variables with >30%
missingness in either dataset.

Output:
    outputs/joint_qa/missingness_comparison.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "joint_qa"


SET_A_VARS = [
    "age",
    "sex",
    "is_asian",
    "bmi",
    "waist",
    "sbp_mean",
    "dbp_mean",
    "total_cholesterol",
    "hdl",
    "triglycerides",
    "ldl_martin_hopkins",
    "fasting_glucose",
    "hba1c",
    "serum_creatinine",
    "egfr_ckd_epi_2021",
    "urine_albumin",
    "urine_creatinine",
    "uacr",
    "kdigo_category",
    "smoking_current",
    "smoking_status",
    "has_diabetes",
    "has_hypertension",
    "on_antihypertensive",
    "on_lipid_lowering",
    "on_glucose_lowering",
    "self_reported_mi",
    "self_reported_angina",
    "self_reported_stroke",
    "prevent_10yr_total_cvd",
    "ckm_stage",
    "ckm_stage_sensitivity_prevent10",
]


SET_B_VARS = [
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


AUDIT_VARS = [
    "fasting_hours",
    "fasting_8h_plus",
    "cancer_history",
    "cancer_active_treatment",
    "analytic_sample_no_cancer",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")

    rows = []
    for var in SET_A_VARS + SET_B_VARS + AUDIT_VARS:
        in_nh = var in nhanes.columns
        in_kn = var in knhanes.columns
        n_nh = len(nhanes)
        n_kn = len(knhanes)
        miss_nh = int(nhanes[var].isna().sum()) if in_nh else n_nh
        miss_kn = int(knhanes[var].isna().sum()) if in_kn else n_kn
        pct_nh = 100.0 * miss_nh / n_nh if in_nh else 100.0
        pct_kn = 100.0 * miss_kn / n_kn if in_kn else 100.0
        max_pct = max(pct_nh, pct_kn)
        flagged = max_pct > 30
        rows.append(
            {
                "variable": var,
                "set": (
                    "A"
                    if var in SET_A_VARS
                    else ("B" if var in SET_B_VARS else "audit")
                ),
                "in_nhanes": in_nh,
                "in_knhanes": in_kn,
                "nhanes_n_missing": miss_nh,
                "nhanes_pct_missing": pct_nh,
                "knhanes_n_missing": miss_kn,
                "knhanes_pct_missing": pct_kn,
                "max_pct_missing": max_pct,
                "flagged_gt_30pct": flagged,
            }
        )
    out = pd.DataFrame(rows).sort_values(
        ["max_pct_missing", "variable"], ascending=[False, True]
    )
    out.to_csv(OUT / "missingness_comparison.csv", index=False)
    flagged = out[out["flagged_gt_30pct"]]
    print(f"D5: total variables={len(out)}; flagged (>30% missing in either)={len(flagged)}")
    if not flagged.empty:
        print(
            flagged[
                [
                    "variable",
                    "set",
                    "nhanes_pct_missing",
                    "knhanes_pct_missing",
                    "max_pct_missing",
                ]
            ]
            .head(40)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
