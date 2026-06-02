"""Fix v5.1 — feature set v5 manifest and audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cardio_metabolic_v5 import adults_mask, label_leakage_assertion, load_v5_processed  # noqa: E402
from checkpoint_v5 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v5 import load_feature_set_v5, write_feature_set_v5_manifest  # noqa: E402
from paths_v5 import EGFR_COL, FEATURE_SET_V5, UACR_COL  # noqa: E402

AUDIT_CSV = FEATURE_SET_V5.parent / "feature_audit_v5.csv"


def audit_kidney_markers(df: pd.DataFrame, cohort: str) -> list[dict]:
    ad = adults_mask(df)
    rows = []
    for col in (EGFR_COL, UACR_COL):
        s = pd.to_numeric(df.loc[ad, col], errors="coerce")
        rows.append(
            {
                "cohort": cohort,
                "feature": col,
                "pct_missing": float(s.isna().mean() * 100),
                "min": float(s.min()) if s.notna().any() else np.nan,
                "median": float(s.median()) if s.notna().any() else np.nan,
                "max": float(s.max()) if s.notna().any() else np.nan,
            }
        )
    return rows


def main() -> int:
    print("Fix v5.1 — FEATURE SET v5")
    feats = write_feature_set_v5_manifest()
    print(f"feature_set_v5: {len(feats)} features")
    print(f"  Set B v2 (25) + {EGFR_COL} + {UACR_COL}")

    print("\nUACR formula:")
    print("  NHANES: harmonized uacr = URXUMA/URXUCR*100 mg/g (URDACT not in processed export)")
    print("  KNHANES: harmonized uacr = urine_albumin/urine_creatinine*100 mg/g")

    audit_rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_v5_processed(cohort)
        for col in (EGFR_COL, UACR_COL):
            if col not in df.columns:
                raise ValueError(f"Missing required column {col} in {cohort} v5 processed")
        audit_rows.extend(audit_kidney_markers(df, cohort))

    audit_df = pd.DataFrame(audit_rows)
    print("\nKidney marker audit (adults >=20):")
    print(audit_df.to_string(index=False))

    leakage_ok = label_leakage_assertion()
    print(f"\nLeakage assertion (eGFR/UACR not used in label): {'PASS' if leakage_ok else 'FAIL'}")
    if not leakage_ok:
        return 1

    touched = [FEATURE_SET_V5, AUDIT_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    audit_df.to_csv(AUDIT_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = pd.DataFrame([{"n_features": len(feats), "leakage_assertion": "PASS"}])

    print_checkpoint(
        "v5.1",
        touched,
        hb,
        ha,
        summary,
        True,
        f"27-feature set written; leakage assertion PASS",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
