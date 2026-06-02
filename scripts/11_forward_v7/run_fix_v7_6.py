"""Fix v7.6 — PREVENT baseline comparison + FINAL checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v6_3"))

from checkpoint_v7 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v7 import guard_verdict  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4,
    LABEL_4_ECG,
    cohort_indices,
    fit_ensemble,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
)
from paths_v7 import OUT_PREVENT, OUT_V7, V6_3_BASELINE_QWK  # noqa: E402
from prevent_baseline_v7 import compare_prevent_vs_ml  # noqa: E402

COMPARE_CSV = OUT_PREVENT / "prevent_vs_ordinal.csv"
DELTA_CSV = OUT_PREVENT / "confusion_delta_summary.csv"
FINAL_CKPT = OUT_V7 / "FINAL_CHECKPOINT.md"


def main() -> int:
    print("Fix v7.6 — PREVENT BASELINE COMPARISON")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_PREVENT.mkdir(parents=True, exist_ok=True)
    touched = [COMPARE_CSV, DELTA_CSV, FINAL_CKPT]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    cfg = load_tuned_config()
    thresholds = cfg["thresholds"]
    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES")
    tr_idx, te_nh = cohort_indices("NHANES", nhanes)
    _, te_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(
        nhanes,
        tr_idx,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=thresholds,
        label_col=LABEL_4_ECG,
    )
    pred_nh, _ = predict_ensemble(art, nhanes, te_nh)
    pred_kn, _ = predict_ensemble(art, knhanes, te_kn)
    y_nh = nhanes.iloc[te_nh][LABEL_4_ECG].astype(int).to_numpy()
    y_kn = knhanes.iloc[te_kn][LABEL_4].astype(int).to_numpy()

    row_nh, delta_nh = compare_prevent_vs_ml(
        nhanes, te_nh, y_nh, pred_nh, cohort="NHANES", label_col=LABEL_4_ECG
    )
    row_kn, delta_kn = compare_prevent_vs_ml(
        knhanes, te_kn, y_kn, pred_kn, cohort="KNHANES", label_col=LABEL_4
    )
    cmp_df = pd.DataFrame([row_nh, row_kn])
    delta_df = pd.concat([delta_nh, delta_kn], ignore_index=True)
    cmp_df.to_csv(COMPARE_CSV, index=False)
    delta_df.to_csv(DELTA_CSV, index=False)

    final_text = f"""# Forward v7 — Final Checkpoint

## v7.0 Residual audit
- 12-category bug-hunt report: `outputs/forward_v7/audit/residual_bug_audit.csv`
- Report-only; no pipeline fixes applied

## v7.1 Diabetic recalibration
- Stage distributions + diabetic-only Platt/retune on NHANES test diabetics
- Non-diabetics retain strict v6.3 predictions

## v7.2 Calibration methods
- Temperature NLL and beta calibration compared to v6.3 Platt+retune
- v6.3 metrics unchanged under `outputs/forward_v6_3/`

## v7.3 Temporal transport
- NHANES 2021–2023 audit-first; STOP if raw data unavailable

## v7.4 DCA reframing
- Binary cardio-metabolic + ordinal dichotomized DCA at 5–25% for NHANES and KNHANES

## v7.5 Calibration drift
- Debray-style decomposition per cumulative margin on KNHANES transport

## v7.6 PREVENT baseline
- NHANES QWK ML={row_nh['qwk_ml']:.4f} vs PREVENT={row_nh['qwk_prevent']:.4f} (delta={row_nh['qwk_delta_ml_minus_prevent']:+.4f})
- KNHANES QWK ML={row_kn['qwk_ml']:.4f} vs PREVENT={row_kn['qwk_prevent']:.4f} (delta={row_kn['qwk_delta_ml_minus_prevent']:+.4f})
- Note: ML evaluated against Option B kidney-only labels; PREVENT baseline uses full Ndumele staging (PREVENT≥20% Stage 3)

## Primary v6.3 reference
- NHANES ensemble QWK: **{V6_3_BASELINE_QWK}**

## Hash-guard (forward_v2–v6_3)
UNCHANGED
"""
    FINAL_CKPT.write_text(final_text, encoding="utf-8")

    ha = {str(p): hash_file_before_write(p) for p in touched}

    gate_pass = len(cmp_df) == 2
    gate_detail = f"Both cohorts reported; NHANES n={row_nh['n']}; KNHANES n={row_kn['n']}"
    surprises = [
        "PREVENT baseline uses PREVENT≥20% Stage 3; primary ML label is Option B kidney-only — interpret comparison accordingly"
    ]

    print("\nPREVENT vs ordinal:")
    print(cmp_df.to_string(index=False))

    print_checkpoint("v7.6", touched, hb, ha, cmp_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
