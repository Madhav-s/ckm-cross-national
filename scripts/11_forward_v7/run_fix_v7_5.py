"""Fix v7.5 — transport calibration-drift decomposition."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v6_3"))

from checkpoint_v7 import hash_file_before_write, print_checkpoint  # noqa: E402
from debray_v7 import run_debray_decomposition  # noqa: E402
from hash_guard_v7 import guard_verdict  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4,
    cohort_indices,
    fit_ensemble,
    knhanes_cal_eval_split,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
)
from paths_v7 import OUT_TRANSPORT_DECOMP  # noqa: E402

DRIFT_CSV = OUT_TRANSPORT_DECOMP / "calibration_drift.csv"


def main() -> int:
    print("Fix v7.5 — CALIBRATION-DRIFT DECOMPOSITION")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_TRANSPORT_DECOMP.mkdir(parents=True, exist_ok=True)
    touched = [DRIFT_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    cfg = load_tuned_config()
    thresholds = cfg["thresholds"]
    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES")
    tr_idx, _ = cohort_indices("NHANES", nhanes)
    _, te_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(
        nhanes,
        tr_idx,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=thresholds,
        label_col="ckm_stage_4class_ecg",
    )
    _, cum_kn = predict_ensemble(art, knhanes, te_kn)
    y_kn = knhanes.iloc[te_kn][LABEL_4].astype(int).to_numpy()
    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)

    drift_df = run_debray_decomposition(
        y_kn[cal_idx],
        cum_kn[cal_idx],
        cum_kn[eval_idx],
        y_kn[eval_idx],
    )
    drift_df.to_csv(DRIFT_CSV, index=False)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    gate_pass = len(drift_df) == 3 and drift_df["intercept"].notna().all()
    gate_detail = f"3 cumulative margins decomposed; rows={len(drift_df)}"
    surprises = ["Decomposition on KNHANES cal/eval split; strict (unrecalibrated) ensemble probs"]

    print("\nCalibration drift:")
    print(drift_df.to_string(index=False))

    print_checkpoint("v7.5", touched, hb, ha, drift_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
