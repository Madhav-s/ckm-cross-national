"""Publication tables for forward v2 (no F1 in primary table)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import OUT_CALIBRATION, OUT_MANUSCRIPT, OUT_METRICS, OUT_TRANSPORT


def main() -> int:
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)

    ordinal = pd.read_csv(OUT_METRICS / "ordinal_metrics_internal.csv")
    ordinal.to_csv(OUT_MANUSCRIPT / "table1_ordinal_discrimination.csv", index=False)

    binary = pd.read_csv(OUT_METRICS / "binary_secondary_internal.csv")
    primary_cols = [
        "cohort", "outcome", "model", "auroc", "auprc", "prevalence",
        "auprc_baseline", "brier", "calibration_intercept", "calibration_slope",
        "sensitivity", "specificity",
    ]
    binary[primary_cols].to_csv(OUT_MANUSCRIPT / "table2_binary_discrimination.csv", index=False)
    binary[["cohort", "outcome", "f1", "threshold"]].to_csv(
        OUT_MANUSCRIPT / "table_s1_f1_supplementary.csv", index=False
    )

    transport = pd.read_csv(OUT_TRANSPORT / "transport_metrics_v2.csv")
    transport.to_csv(OUT_MANUSCRIPT / "table3_transport.csv", index=False)

    cal = pd.read_csv(OUT_CALIBRATION / "calibration_summary_v2.csv")
    cal.to_csv(OUT_MANUSCRIPT / "table4_calibration.csv", index=False)

    print("Manuscript tables written to", OUT_MANUSCRIPT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
