"""Fix v7.8 — diabetic calibration evidence."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v6_3"))

from checkpoint_v7_1 import hash_file_before_write, print_checkpoint  # noqa: E402
from diabetic_calibration_v7_1 import run_diabetic_calibration  # noqa: E402
from hash_guard_v7_1 import guard_verdict  # noqa: E402
from ordinal_v6_3 import cohort_indices, load_analytic  # noqa: E402
from paths_v7_1 import DIABETIC_CALIB_CSV, DIABETIC_CALIB_PNG, OUT_SUBGROUPS, PREDICTIONS_PARQUET  # noqa: E402


def main() -> int:
    print("Fix v7.8 — DIABETIC CALIBRATION EVIDENCE")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_SUBGROUPS.mkdir(parents=True, exist_ok=True)
    touched = [DIABETIC_CALIB_CSV, DIABETIC_CALIB_PNG]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    if not PREDICTIONS_PARQUET.exists():
        raise FileNotFoundError(f"Run v7.7 first: {PREDICTIONS_PARQUET}")

    nhanes = load_analytic("NHANES")
    _, test_idx = cohort_indices("NHANES", nhanes)
    pred_df = pd.read_parquet(PREDICTIONS_PARQUET)

    cal_df, slope_ge2 = run_diabetic_calibration(pred_df, nhanes, test_idx)
    cal_df.to_csv(DIABETIC_CALIB_CSV, index=False)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    cal_sub = cal_df[cal_df.get("metric_type") == "calibration_in_large"] if "metric_type" in cal_df.columns else cal_df
    dm_yes_ge2 = cal_sub[
        (cal_sub["subgroup"] == "diabetes_yes") & (cal_sub["cut"] == "stage_ge2")
    ]
    dm_yes_ge3 = cal_sub[
        (cal_sub["subgroup"] == "diabetes_yes") & (cal_sub["cut"] == "stage_ge3")
    ]
    if len(dm_yes_ge2) and pd.notna(dm_yes_ge2["calibration_slope"].iloc[0]):
        slope_gate = float(dm_yes_ge2["calibration_slope"].iloc[0])
        gate_note = "cut>=2"
    elif len(dm_yes_ge3) and pd.notna(dm_yes_ge3["calibration_slope"].iloc[0]):
        slope_gate = float(dm_yes_ge3["calibration_slope"].iloc[0])
        gate_note = "cut>=3 (cut>=2 degenerate: all diabetics stage>=2 on test)"
    else:
        slope_gate = float("nan")
        gate_note = "no valid slope"

    gate_pass = pd.notna(slope_gate) and 0.8 <= slope_gate <= 1.2
    gate_detail = f"diabetic calibration slope ({gate_note}): {slope_gate:.4f} (gate 0.8–1.2)"
    surprises = [
        "Calibration plot uses mean predicted vs observed at each cumulative cut",
        gate_note if "degenerate" in gate_note else "",
    ]

    print_checkpoint("v7.8", touched, hb, ha, cal_sub, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
