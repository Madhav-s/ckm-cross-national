"""Fix v6.0 — 4-class label creation and audit."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6 import write_baseline_guard  # noqa: E402
from labels_v6 import build_v6_frame, distribution_tables, merged_class_test_count  # noqa: E402
from paths_v6 import (  # noqa: E402
    DATA_KNHANES,
    DATA_NHANES,
    KNHANES_V6,
    NHANES_V6,
    OUT_DATA_AUDIT,
    OUT_PROCESSED,
)

DIST_CSV = OUT_DATA_AUDIT / "stage_distribution.csv"


def main() -> int:
    print("Fix v6.0 — LABEL CREATION AND AUDIT")

    print("\nSource processed parquet SHA-256 (read-only):")
    for path in (DATA_NHANES, DATA_KNHANES):
        print(f"  {path}: {file_sha256(path)}")

    baseline = write_baseline_guard()
    print(f"\nWrote guard baseline: {baseline}")

    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT_DATA_AUDIT.mkdir(parents=True, exist_ok=True)

    touched = []
    hashes_before = {}
    hashes_after = {}
    dist_rows = []

    for cohort, out_path in (("NHANES", NHANES_V6), ("KNHANES", KNHANES_V6)):
        df = build_v6_frame(cohort)
        hashes_before[str(out_path)] = hash_file_before_write(out_path)
        df.to_parquet(out_path, index=False)
        hashes_after[str(out_path)] = hash_file_before_write(out_path)
        touched.append(out_path)
        dist_rows.append(distribution_tables(df, cohort))
        merged_n = merged_class_test_count(df, cohort)
        print(f"\n{cohort}: merged class (stage 2+3) test count = {merged_n}")

    dist_df = pd.concat(dist_rows, ignore_index=True)
    print("\nStage distribution (test split, 4-class):")
    print(
        dist_df[(dist_df["split"] == "test") & (dist_df["label_scheme"] == "4class")].to_string(
            index=False
        )
    )

    hashes_before[str(DIST_CSV)] = hash_file_before_write(DIST_CSV)
    dist_df.to_csv(DIST_CSV, index=False)
    hashes_after[str(DIST_CSV)] = hash_file_before_write(DIST_CSV)
    touched.append(DIST_CSV)

    nhanes_merged = merged_class_test_count(build_v6_frame("NHANES"), "NHANES")
    gate_pass = nhanes_merged >= 200
    gate_detail = f"NHANES test merged class (ckm_stage_4class==2) n={nhanes_merged} (gate >= 200)"

    summary = dist_df[
        (dist_df["cohort"] == "NHANES")
        & (dist_df["split"] == "test")
        & (dist_df["label_scheme"] == "4class")
        & (dist_df["stage"] == 2)
    ]

    if not gate_pass:
        print(f"\nGATE FAIL — stopping: {gate_detail}")
        print_checkpoint("v6.0", touched, hashes_before, hashes_after, summary, False, gate_detail, [])
        return 1

    print_checkpoint("v6.0", touched, hashes_before, hashes_after, summary, gate_pass, gate_detail, [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
