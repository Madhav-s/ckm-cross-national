"""Fix v5.0 — label creation and audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cardio_metabolic_v5 import (  # noqa: E402
    CVD_COL,
    DM_COL,
    LABEL_COL,
    add_cmd_columns,
    adults_mask,
    label_leakage_assertion,
    load_v4_processed,
)
from checkpoint_v5 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v5 import write_baseline_guard  # noqa: E402
from paths_v5 import (  # noqa: E402
    KNHANES_V4,
    KNHANES_V5,
    NHANES_V4,
    NHANES_V5,
    OUT_DATA_AUDIT,
    OUT_PROCESSED,
)

PREV_CSV = OUT_DATA_AUDIT / "label_prevalence.csv"
CROSSTAB_CSV = OUT_DATA_AUDIT / "cvd_diabetes_crosstab.csv"


def prevalence_table(df: pd.DataFrame, cohort: str) -> list[dict]:
    ad = adults_mask(df) & df[LABEL_COL].notna()
    rows = []
    sub = df.loc[ad, LABEL_COL]
    rows.append(
        {
            "cohort": cohort,
            "survey_year": "overall",
            "n": int(sub.shape[0]),
            "prevalence": float(sub.mean()),
        }
    )
    if "survey_year" in df.columns:
        for yr, g in df.loc[ad].groupby("survey_year", dropna=False):
            s = g[LABEL_COL]
            rows.append(
                {
                    "cohort": cohort,
                    "survey_year": str(yr),
                    "n": int(len(s)),
                    "prevalence": float(s.mean()),
                }
            )
    return rows


def crosstab_rows(df: pd.DataFrame, cohort: str) -> list[dict]:
    ad = adults_mask(df) & df[LABEL_COL].notna()
    sub = df.loc[ad]
    rows = []
    for cvd in (0, 1):
        for dm in (0, 1):
            n = int(((sub[CVD_COL] == cvd) & (sub[DM_COL] == dm)).sum())
            rows.append({"cohort": cohort, "cvd": cvd, "diabetes": dm, "n": n})
    return rows


def main() -> int:
    print("Fix v5.0 — LABEL CREATION AND AUDIT")

    print("\nSource v4 parquet SHA-256 (read-only):")
    for path in (NHANES_V4, KNHANES_V4):
        print(f"  {path}: {file_sha256(path)}")

    baseline = write_baseline_guard()
    print(f"\nWrote guard baseline: {baseline}")

    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT_DATA_AUDIT.mkdir(parents=True, exist_ok=True)

    touched = []
    hashes_before = {}
    hashes_after = {}
    prev_rows = []
    cross_rows = []
    surprises = []

    for cohort, out_path, v4_path in (
        ("NHANES", NHANES_V5, NHANES_V4),
        ("KNHANES", KNHANES_V5, KNHANES_V4),
    ):
        df = load_v4_processed(cohort)
        labeled = add_cmd_columns(df, cohort)
        hashes_before[str(out_path)] = hash_file_before_write(out_path)
        labeled.to_parquet(out_path, index=False)
        hashes_after[str(out_path)] = hash_file_before_write(out_path)
        touched.append(out_path)

        prev_rows.extend(prevalence_table(labeled, cohort))
        cross_rows.extend(crosstab_rows(labeled, cohort))

        ad = adults_mask(labeled) & labeled[LABEL_COL].notna()
        overall_prev = labeled.loc[ad, LABEL_COL].mean()
        print(f"\n{cohort} overall prevalence (adults >=20): {overall_prev:.4f} (N={ad.sum()})")

    prev_df = pd.DataFrame(prev_rows)
    cross_df = pd.DataFrame(cross_rows)

    print("\nPrevalence by cohort / survey year:")
    print(prev_df.to_string(index=False))

    print("\n2x2 CVD x self_report_diabetes:")
    print(cross_df.to_string(index=False))

    leakage_ok = label_leakage_assertion()
    print(f"\nLeakage assertion (eGFR/UACR not in label): {'PASS' if leakage_ok else 'FAIL'}")

    print(
        "\nLabel definition: cardio_metabolic_disease = 1 if "
        "(cvd_harmonized_3item==1) OR (self_report_diabetes==1); "
        "0 otherwise; NaN if both components NaN"
    )
    print("self_report_diabetes: NHANES DIQ010 (1=yes, 2=no); KNHANES DE1_dg (_yes_no_10)")

    for path in (PREV_CSV, CROSSTAB_CSV):
        hashes_before[str(path)] = hash_file_before_write(path)
    prev_df.to_csv(PREV_CSV, index=False)
    cross_df.to_csv(CROSSTAB_CSV, index=False)
    for path in (PREV_CSV, CROSSTAB_CSV):
        hashes_after[str(path)] = hash_file_before_write(path)
        touched.append(path)

    nhanes_prev = prev_df.loc[
        (prev_df["cohort"] == "NHANES") & (prev_df["survey_year"] == "overall"), "prevalence"
    ].iloc[0]
    knhanes_prev = prev_df.loc[
        (prev_df["cohort"] == "KNHANES") & (prev_df["survey_year"] == "overall"), "prevalence"
    ].iloc[0]
    gate_pass = (0.15 <= nhanes_prev <= 0.40) and (0.15 <= knhanes_prev <= 0.40)
    gate_detail = (
        f"NHANES prev={nhanes_prev:.4f}, KNHANES prev={knhanes_prev:.4f} "
        "(gate 0.15-0.40 both cohorts)"
    )

    if not gate_pass:
        print(f"\nGATE FAIL — stopping: {gate_detail}")
        print_checkpoint("v5.0", touched, hashes_before, hashes_after, prev_df, False, gate_detail, surprises)
        return 1

    print_checkpoint("v5.0", touched, hashes_before, hashes_after, prev_df, gate_pass, gate_detail, surprises)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
