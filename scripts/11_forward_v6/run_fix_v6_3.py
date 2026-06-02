"""Fix v6.3 — optional CORN ordinal upgrade (conditional on baseline QWK)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6 import hash_file_before_write, print_checkpoint  # noqa: E402  # used in skip path
from ordinal_v6 import (  # noqa: E402
    cohort_indices,
    corn_available,
    eval_ordinal_row,
    fit_baseline_xgb,
    fit_corn_fallback,
    knhanes_cal_eval_split,
    load_analytic,
    load_baseline_qwk,
    load_thresholds,
    predict_corn_fallback,
    predict_from_artifact,
    recalibrate_cumulative_platt,
)
from paths_v6 import OUT_INTERNAL, OUT_TRANSPORT  # noqa: E402

CORN_INTERNAL = OUT_INTERNAL / "corn_metrics.csv"
CORN_STRICT = OUT_TRANSPORT / "corn_strict_metrics.csv"
CORN_RECAL = OUT_TRANSPORT / "corn_recalibrated_metrics.csv"
SKIP_MARKER = OUT_INTERNAL / "corn_skipped.json"


def main() -> int:
    print("Fix v6.3 — OPTIONAL CORN ORDINAL UPGRADE")
    baseline_qwk = load_baseline_qwk()
    print(f"Baseline NHANES QWK: {baseline_qwk:.4f}")

    if baseline_qwk >= 0.62:
        msg = f"Baseline QWK={baseline_qwk:.4f} >= 0.62; skipping CORN (go to v6.4/v6.5 with baseline)"
        SKIP_MARKER.parent.mkdir(parents=True, exist_ok=True)
        SKIP_MARKER.write_text(
            f'{{"skipped": true, "reason": "baseline_qwk>={baseline_qwk}", "use_baseline": true}}',
            encoding="utf-8",
        )
        print_checkpoint("v6.3", [SKIP_MARKER], {str(SKIP_MARKER): "(missing)"}, {str(SKIP_MARKER): hash_file_before_write(SKIP_MARKER)}, None, True, msg, [])
        return 0

    if baseline_qwk < 0.58:
        msg = f"Baseline QWK={baseline_qwk:.4f} < 0.58; skipping CORN (v6.1 gate not met)"
        SKIP_MARKER.parent.mkdir(parents=True, exist_ok=True)
        SKIP_MARKER.write_text(
            f'{{"skipped": true, "reason": "baseline_qwk_below_0.58", "baseline_qwk": {baseline_qwk}}}',
            encoding="utf-8",
        )
        print_checkpoint(
            "v6.3",
            [SKIP_MARKER],
            {str(SKIP_MARKER): "(missing)"},
            {str(SKIP_MARKER): hash_file_before_write(SKIP_MARKER)},
            None,
            False,
            msg,
            [],
        )
        return 0

    # 0.58 <= QWK < 0.62: run CORN fallback
    use_coral = corn_available()
    surprise = [f"coral-pytorch available: {use_coral}; using K-1 binary XGB fallback"]

    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES", uacr_subset=True)
    train_idx, test_idx_nh = cohort_indices("NHANES", nhanes)
    _, test_idx_kn = cohort_indices("KNHANES", knhanes)

    art = fit_corn_fallback(nhanes, train_idx, tune_thr=True)
    pred_nh, cum_nh = predict_corn_fallback(art, nhanes, test_idx_nh)
    y_nh = nhanes.iloc[test_idx_nh]["ckm_stage_4class"].astype(int).to_numpy()
    internal_row = eval_ordinal_row(
        y_nh, pred_nh, cum_nh, cohort="NHANES", evaluation="internal", model_kind="corn_xgb_fallback"
    )

    pred_kn, cum_kn = predict_corn_fallback(art, knhanes, test_idx_kn)
    y_kn = knhanes.iloc[test_idx_kn]["ckm_stage_4class"].astype(int).to_numpy()
    strict_row = eval_ordinal_row(
        y_kn, pred_kn, cum_kn, cohort="KNHANES", evaluation="transport_strict", model_kind="corn_xgb_fallback"
    )

    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    thresholds = load_thresholds()
    pred_cal, cum_cal = recalibrate_cumulative_platt(
        y_kn[cal_idx], cum_kn[cal_idx], cum_kn[eval_idx], thresholds
    )
    recal_row = eval_ordinal_row(
        y_kn[eval_idx],
        pred_cal,
        cum_cal,
        cohort="KNHANES",
        evaluation="transport_recalibrated",
        model_kind="corn_xgb_fallback",
        recalibration="platt",
    )

    corn_qwk = internal_row["qwk"]
    gate_pass = corn_qwk >= baseline_qwk + 0.02
    gate_detail = f"CORN QWK={corn_qwk:.4f} vs baseline={baseline_qwk:.4f} (gate +0.02)"

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)
    touched = [CORN_INTERNAL, CORN_STRICT, CORN_RECAL]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame([internal_row]).to_csv(CORN_INTERNAL, index=False)
    pd.DataFrame([strict_row]).to_csv(CORN_STRICT, index=False)
    pd.DataFrame([recal_row]).to_csv(CORN_RECAL, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = pd.DataFrame(
        [{"model": "baseline", "qwk": baseline_qwk}, {"model": "corn", "qwk": corn_qwk}]
    )

    if not gate_pass:
        surprise.append("CORN did not beat baseline by 0.02; baseline remains primary")

    print_checkpoint("v6.3", touched, hb, ha, summary, gate_pass, gate_detail, surprise)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
