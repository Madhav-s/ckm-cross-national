"""Fix v7.2 — vector/temperature and beta calibration comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v6_3"))

from calibration_v7 import (  # noqa: E402
    apply_beta_recal,
    apply_temperature_nll_recal,
    eval_calibration_row,
    v63_platt_rethreshold,
)
from checkpoint_v7 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v7 import guard_verdict  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4,
    LABEL_4_ECG,
    cohort_indices,
    fit_ensemble,
    knhanes_cal_eval_split,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
)
from paths_v7 import OUT_CALIBRATION, V6_3_BASELINE_QWK, V6_3_QWK_TOLERANCE  # noqa: E402
from seeds_v7 import load_seeds_v7  # noqa: E402

COMPARISON_CSV = OUT_CALIBRATION / "method_comparison.csv"


def _nhanes_cal_split(y: np.ndarray, fraction: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    seeds = load_seeds_v7()
    idx = np.arange(len(y))
    cal, ev = train_test_split(
        idx,
        test_size=fraction,
        random_state=seeds["knhanes_cal_holdout_seed"],
        stratify=y,
    )
    return np.sort(cal), np.sort(ev)


def main() -> int:
    print("Fix v7.2 — CALIBRATION METHOD COMPARISON")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_CALIBRATION.mkdir(parents=True, exist_ok=True)
    touched = [COMPARISON_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    cfg = load_tuned_config()
    thresholds = np.asarray(cfg["thresholds"], dtype=float)
    rows = []

    # NHANES internal
    nhanes = load_analytic("NHANES")
    tr_idx, te_idx = cohort_indices("NHANES", nhanes)
    art = fit_ensemble(
        nhanes, tr_idx, tune=False, alpha=cfg["alpha"], thresholds=thresholds, label_col=LABEL_4_ECG
    )
    pred_nh, cum_nh = predict_ensemble(art, nhanes, te_idx)
    y_nh = nhanes.iloc[te_idx][LABEL_4_ECG].astype(int).to_numpy()
    rows.append(eval_calibration_row(y_nh, pred_nh, cum_nh, method="v6_3_strict", cohort="NHANES_test"))

    cal_nh, ev_nh = _nhanes_cal_split(y_nh)
    pred_t, cum_t, _, _ = apply_temperature_nll_recal(
        y_nh[cal_nh], cum_nh[cal_nh], cum_nh[ev_nh], thresholds
    )
    rows.append(
        eval_calibration_row(y_nh[ev_nh], pred_t, cum_t, method="temperature_nll", cohort="NHANES_test")
    )
    pred_b, cum_b, _, _ = apply_beta_recal(y_nh[cal_nh], cum_nh[cal_nh], cum_nh[ev_nh], thresholds)
    rows.append(eval_calibration_row(y_nh[ev_nh], pred_b, cum_b, method="beta", cohort="NHANES_test"))

    # KNHANES transport
    knhanes = load_analytic("KNHANES")
    _, te_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)
    art_kn = fit_ensemble(
        nhanes, tr_idx, tune=False, alpha=cfg["alpha"], thresholds=thresholds, label_col=LABEL_4_ECG
    )
    pred_kn, cum_kn = predict_ensemble(art_kn, knhanes, te_kn)
    y_kn = knhanes.iloc[te_kn][LABEL_4].astype(int).to_numpy()
    cal_kn, ev_kn = knhanes_cal_eval_split(y_kn)

    pred_platt, cum_platt = v63_platt_rethreshold(
        y_kn[cal_kn], cum_kn[cal_kn], cum_kn[ev_kn], thresholds
    )
    rows.append(
        eval_calibration_row(
            y_kn[ev_kn], pred_platt, cum_platt, method="v6_3_platt_rethreshold", cohort="KNHANES_eval"
        )
    )
    pred_kt, cum_kt, _, _ = apply_temperature_nll_recal(
        y_kn[cal_kn], cum_kn[cal_kn], cum_kn[ev_kn], thresholds
    )
    rows.append(
        eval_calibration_row(y_kn[ev_kn], pred_kt, cum_kt, method="temperature_nll", cohort="KNHANES_eval")
    )
    pred_kb, cum_kb, _, _ = apply_beta_recal(y_kn[cal_kn], cum_kn[cal_kn], cum_kn[ev_kn], thresholds)
    rows.append(eval_calibration_row(y_kn[ev_kn], pred_kb, cum_kb, method="beta", cohort="KNHANES_eval"))

    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(COMPARISON_CSV, index=False)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    strict_qwk = float(cmp_df.loc[cmp_df["method"] == "v6_3_strict", "qwk"].iloc[0])
    gate_pass = len(cmp_df) >= 4 and abs(strict_qwk - V6_3_BASELINE_QWK) <= V6_3_QWK_TOLERANCE
    gate_detail = (
        f"rows={len(cmp_df)}; strict_qwk={strict_qwk:.4f} "
        f"(baseline {V6_3_BASELINE_QWK} ± {V6_3_QWK_TOLERANCE})"
    )
    surprises = ["v6.3 metrics not overwritten; comparison written to forward_v7 only"]

    print("\nCalibration comparison:")
    print(cmp_df.to_string(index=False))

    print_checkpoint("v7.2", touched, hb, ha, cmp_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
