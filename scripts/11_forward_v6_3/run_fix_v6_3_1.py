"""Fix v6.3.1 — Stage 3 definition (Option B + ECG) with kidney-only fallback."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_3 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_3 import guard_verdict  # noqa: E402
from labels_v6_3 import (  # noqa: E402
    ECG_FLAG,
    LABEL_4,
    LABEL_4_ECG,
    attach_ecg_labels,
    distribution_tables,
    ecg_uplift_counts,
    load_ecg_augmentation_flag,
)
from paths_v6_3 import (  # noqa: E402
    KNHANES_V6_2,
    KNHANES_V6_3,
    NHANES_V6_2,
    NHANES_V6_3,
    OUT_AUDIT,
    OUT_PROCESSED,
)

DIST_CSV = OUT_AUDIT / "stage_distribution_ecg_vs_v62.csv"
UPLIFT_CSV = OUT_AUDIT / "stage3_ecg_uplift.csv"
STATUS_MD = OUT_AUDIT / "ecg_label_augmentation_status.md"
GATE_MIN_MERGED_TEST = 1200
GATE_MIN_ECG_UPLIFT = 50


def main() -> int:
    print("Fix v6.3.1 — NEW STAGE 3 DEFINITION (Option B + ECG)")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    for path in (NHANES_V6_2, KNHANES_V6_2):
        print(f"Source v6.2 parquet SHA-256: {file_sha256(path)}  {path}")

    ecg_active = load_ecg_augmentation_flag()
    print(f"\nECG label augmentation active: {ecg_active}")

    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)

    touched: list[Path] = [NHANES_V6_3, KNHANES_V6_3, DIST_CSV, UPLIFT_CSV, STATUS_MD]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    dist_parts = []
    uplift_rows = []
    surprises: list[str] = []

    for cohort, src, dst in (
        ("NHANES", NHANES_V6_2, NHANES_V6_3),
        ("KNHANES", KNHANES_V6_2, KNHANES_V6_3),
    ):
        df = pd.read_parquet(src)
        ecg = pd.Series(np.nan, index=df.index, dtype="float64")
        enriched = attach_ecg_labels(df, ecg, cohort=cohort, ecg_augmentation_active=ecg_active)
        enriched.to_parquet(dst, index=False)

        dist_parts.append(distribution_tables(enriched, cohort, LABEL_4, "4class_v62_kidney_only"))
        dist_parts.append(distribution_tables(enriched, cohort, LABEL_4_ECG, "4class_ecg_augmented"))
        uplift_rows.append(ecg_uplift_counts(enriched, cohort, split="test"))

        identical = enriched[LABEL_4].equals(enriched[LABEL_4_ECG])
        print(f"\n{cohort}: ckm_stage_4class_ecg identical to v6.2 kidney-only: {identical}")

    dist_df = pd.concat(dist_parts, ignore_index=True)
    uplift_df = pd.DataFrame(uplift_rows)

    dist_df.to_csv(DIST_CSV, index=False)
    uplift_df.to_csv(UPLIFT_CSV, index=False)

    nhanes_uplift = int(uplift_df.loc[uplift_df["cohort"] == "NHANES", "n_promoted_stage2_to_stage3_ecg"].iloc[0])
    nhanes_merged = int(uplift_df.loc[uplift_df["cohort"] == "NHANES", "merged_class2_n_ecg_label"].iloc[0])

    status = f"""# ECG label augmentation status (Fix v6.3.1)

## v6.3.0 gate outcome
- ECG data unavailable for NHANES 2017–March 2020 and KNHANES VIII public files.
- `ecg_subclinical_cvd` set to NaN for all participants; **not used as a predictor**.

## Label asymmetry (documented)
- **NHANES training/evaluation label (`ckm_stage_4class_ecg`):** kidney-only Option B
  (identical to v6.2 `ckm_stage_4class`) because ECG augmentation was skipped.
- **KNHANES transport evaluation label:** kidney-only Option B (unchanged from v6.2).
- No cross-cohort label asymmetry beyond the planned ECG-enriched-NHANES design; both
  cohorts use kidney-defined Stage 3 in this run.

## Stage 3 uplift from ECG
- NHANES test participants promoted from Option B stage 2 → stage 3 by ECG: **{nhanes_uplift}**
- Required for full ECG gate: >= {GATE_MIN_ECG_UPLIFT}

## NHANES test merged class (stage 2+3)
- n = **{nhanes_merged}** (gate >= {GATE_MIN_MERGED_TEST})
"""
    STATUS_MD.write_text(status, encoding="utf-8")

    ha = {str(p): hash_file_before_write(p) for p in touched}

    gate_merged = nhanes_merged >= GATE_MIN_MERGED_TEST
    gate_ecg_uplift = nhanes_uplift >= GATE_MIN_ECG_UPLIFT
    gate_pass = gate_merged and gate_ecg_uplift

    if not ecg_active:
        surprises.append(
            "ECG augmentation inactive (v6.3.0 gate FAIL) — ckm_stage_4class_ecg equals v6.2 kidney-only labels."
        )
    if not gate_ecg_uplift:
        surprises.append(
            f"ECG uplift gate FAIL: {nhanes_uplift} promoted (need >= {GATE_MIN_ECG_UPLIFT}); "
            "downstream fixes proceed with kidney-only labels."
        )

    gate_detail = (
        f"NHANES test merged class n={nhanes_merged} (gate >= {GATE_MIN_MERGED_TEST}); "
        f"ECG stage2→3 uplift n={nhanes_uplift} (gate >= {GATE_MIN_ECG_UPLIFT})"
    )

    print("\nStage distribution comparison (NHANES test, 4-class):")
    cmp = dist_df[
        (dist_df["cohort"] == "NHANES")
        & (dist_df["split"] == "test")
        & (dist_df["label_scheme"].isin(["4class_v62_kidney_only", "4class_ecg_augmented"]))
    ]
    print(cmp.to_string(index=False))

    summary = uplift_df
    print_checkpoint("v6.3.1", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
