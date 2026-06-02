"""Fix v6.1.1 — MetS derived features and enriched v6.1 processed parquets."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_1 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from derived_features_v6_1 import enrich_v6_frame, verify_ratio_columns  # noqa: E402
from paths_v6_1 import (  # noqa: E402
    KNHANES_V6,
    KNHANES_V6_1,
    NHANES_V6,
    NHANES_V6_1,
    OUT_AUDIT,
    OUT_PROCESSED,
)

SUMMARY_CSV = OUT_AUDIT / "derived_feature_summary.csv"


def summary_row(df: pd.DataFrame, cohort: str) -> dict:
    return {
        "cohort": cohort,
        "n": len(df),
        "mets_component_mean": df["mets_component_count"].mean(),
        "mets_component_std": df["mets_component_count"].std(),
        "mets_fasting_missing_pct": df["mets_fasting_missing"].mean() * 100,
        "mets_z_mean": df["mets_z_score"].mean(),
        "mets_z_std": df["mets_z_score"].std(),
        "mets_z_missing_pct": df["mets_z_missing"].mean() * 100,
    }


def main() -> int:
    print("Fix v6.1.1 — DERIVED FEATURE CREATION")

    print("\nSource v6 processed parquet SHA-256 (read-only):")
    for path in (NHANES_V6, KNHANES_V6):
        print(f"  {path}: {file_sha256(path)}")

    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)

    touched = [NHANES_V6_1, KNHANES_V6_1, SUMMARY_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    surprises = []
    summary_rows = []

    for cohort, src, dst in (
        ("NHANES", NHANES_V6, NHANES_V6_1),
        ("KNHANES", KNHANES_V6, KNHANES_V6_1),
    ):
        df = pd.read_parquet(src)
        ratio_logs = verify_ratio_columns(df)
        for msg in ratio_logs:
            surprises.append(f"{cohort}: {msg}")
        enriched = enrich_v6_frame(df, cohort)
        enriched.to_parquet(dst, index=False)
        summary_rows.append(summary_row(enriched, cohort))
        print(f"\n{cohort}: wrote {dst} (n={len(enriched)})")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    print("\nDerived feature summary:")
    print(summary_df.to_string(index=False))

    print_checkpoint(
        "v6.1.1",
        touched,
        hb,
        ha,
        summary_df,
        True,
        "MetS component count + Gurka MetS-Z + missingness indicators written to v6.1 processed",
        surprises,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
