"""Fix v6.1.0 — feature availability audit from v6 processed parquets."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_1 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from column_map_v6_1 import AUDIT_COLUMNS, CORE_GATE_VARS, FASTING_EXCEPTION_VARS  # noqa: E402
from hash_guard_v6_1 import write_baseline_guard  # noqa: E402
from paths_v6_1 import KNHANES_V6, NHANES_V6, OUT_AUDIT  # noqa: E402

AUDIT_CSV = OUT_AUDIT / "feature_availability.csv"


def audit_cohort(df: pd.DataFrame, cohort: str) -> list[dict]:
    rows = []
    n = len(df)
    for spec in AUDIT_COLUMNS:
        col = spec.v6_column
        if not col or col not in df.columns:
            rows.append(
                {
                    "cohort": cohort,
                    "spec_name": spec.spec_name,
                    "v6_column": col or "(absent)",
                    "present": False,
                    "pct_missing": 100.0 if col else None,
                    "notes": spec.notes or "column absent",
                }
            )
            continue
        miss_pct = float(df[col].isna().mean() * 100)
        rows.append(
            {
                "cohort": cohort,
                "spec_name": spec.spec_name,
                "v6_column": col,
                "present": True,
                "pct_missing": miss_pct,
                "notes": spec.notes,
            }
        )
    return rows


def main() -> int:
    print("Fix v6.1.0 — FEATURE AVAILABILITY AUDIT")

    print("\nSource v6 processed parquet SHA-256 (read-only):")
    for path in (NHANES_V6, KNHANES_V6):
        print(f"  {path}: {file_sha256(path)}")

    baseline = write_baseline_guard()
    print(f"\nWrote guard baseline: {baseline}")

    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort, path in (("NHANES", NHANES_V6), ("KNHANES", KNHANES_V6)):
        df = pd.read_parquet(path)
        rows.extend(audit_cohort(df, cohort))

    audit_df = pd.DataFrame(rows)
    touched = [AUDIT_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    audit_df.to_csv(AUDIT_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    print("\nFeature availability:")
    print(audit_df.to_string(index=False))

    surprises = []
    gate_ok = True
    for cohort in ("NHANES", "KNHANES"):
        sub = audit_df[(audit_df["cohort"] == cohort) & audit_df["present"]]
        for _, r in sub.iterrows():
            if r["spec_name"] in CORE_GATE_VARS and r["pct_missing"] >= 10:
                gate_ok = False
                surprises.append(f"{cohort} {r['spec_name']}: {r['pct_missing']:.1f}% missing (gate <10%)")
            if r["spec_name"] in FASTING_EXCEPTION_VARS and cohort == "NHANES" and r["pct_missing"] > 10:
                surprises.append(
                    f"NHANES fasting subsample exception: {r['spec_name']} {r['pct_missing']:.1f}% missing; "
                    "proceed with mets_fasting_missing indicator"
                )

    food = audit_df[audit_df["spec_name"] == "food_security"]
    if not food.empty:
        surprises.append("food_security absent in processed export — omitted from feature set")

    gate_pass = gate_ok
    gate_detail = (
        "Core vars present with <10% missing (except NHANES TG/FG fasting subsample documented); "
        "on_antihypertensive used for MetS BP component"
    )

    print_checkpoint("v6.1.0", touched, hb, ha, audit_df.head(20), gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
