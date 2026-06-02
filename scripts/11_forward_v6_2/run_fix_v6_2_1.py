"""Fix v6.2.1 — CRITICAL FIX C3: KNHANES transport index remapping."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_2 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_2 import guard_verdict  # noqa: E402
from ordinal_v6_2 import (  # noqa: E402
    adults_uacr_mask,
    cohort_indices,
    cohort_indices_buggy_uacr,
    eval_ordinal_row,
    fit_ensemble,
    knhanes_cal_eval_split,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
    recalibrate_cumulative_platt,
)
from paths_v6_2 import LABEL_4, OUT_AUDIT, OUT_TRANSPORT  # noqa: E402

ORDINAL_V6_2 = Path(__file__).resolve().parent / "ordinal_v6_2.py"
SPLIT_AUDIT_CSV = OUT_AUDIT / "knhanes_uacr_split_index_audit.csv"
STRICT_CSV = OUT_TRANSPORT / "strict_metrics.csv"
RECAL_CSV = OUT_TRANSPORT / "recalibrated_metrics.csv"
V61_STRICT_QWK = 0.692
GATE_MIN_QWK = 0.68


def main() -> int:
    print("Fix v6.2.1 — CRITICAL FIX C3: KNHANES transport index remapping")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"ordinal_v6_2.py SHA-256 (pre-edit reference): {file_sha256(ORDINAL_V6_2)}")

    knhanes = load_analytic("KNHANES")
    n_uacr = int(adults_uacr_mask(knhanes).sum())

    tr_bug, te_bug = cohort_indices_buggy_uacr("KNHANES", knhanes)
    tr_fix, te_fix = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    audit = pd.DataFrame(
        [
            {
                "pattern": "buggy_reset_index",
                "n_frame": int(adults_uacr_mask(knhanes).sum()),
                "n_train": len(tr_bug),
                "n_test": len(te_bug),
            },
            {
                "pattern": "fixed_valid_mask",
                "n_frame": n_uacr,
                "n_train": len(tr_fix),
                "n_test": len(te_fix),
            },
        ]
    )
    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    audit.to_csv(SPLIT_AUDIT_CSV, index=False)

    print("\nKNHANES UACR-subset split sizes (before vs after C3 fix):")
    print(audit.to_string(index=False))
    print(f"Train/test counts match: {len(tr_bug) == len(tr_fix) and len(te_bug) == len(te_fix)}")

    overlap_train = len(set(tr_bug) & set(tr_fix)) / max(len(tr_fix), 1)
    overlap_test = len(set(te_bug) & set(te_fix)) / max(len(te_fix), 1)
    surprises = []
    if len(tr_bug) == len(tr_fix) and len(te_bug) == len(te_fix):
        surprises.append(
            f"Split N unchanged ({len(te_fix)} test); index sets differ — "
            f"train overlap with buggy iloc={overlap_train:.1%}, test overlap={overlap_test:.1%}"
        )
    else:
        surprises.append(f"Split N changed: train {len(tr_bug)}->{len(tr_fix)}, test {len(te_bug)}->{len(te_fix)}")

    cfg = load_tuned_config()
    thresholds = np.asarray(cfg["thresholds"], dtype=float)
    model_kind = "ensemble_xgb_lgb"

    nhanes = load_analytic("NHANES")
    train_idx_nh, _ = cohort_indices("NHANES", nhanes)
    art = fit_ensemble(nhanes, train_idx_nh, tune=False, alpha=cfg["alpha"], thresholds=thresholds)

    pred_strict, cum_strict = predict_ensemble(art, knhanes, te_fix)
    y_te = knhanes.iloc[te_fix][LABEL_4].astype(int).to_numpy()

    strict_row = eval_ordinal_row(
        y_te,
        pred_strict,
        cum_strict,
        cohort="KNHANES",
        evaluation="transport_strict",
        model_kind=model_kind,
    )

    cal_idx, eval_idx = knhanes_cal_eval_split(y_te)
    pred_cal, cum_cal = recalibrate_cumulative_platt(
        y_te[cal_idx], cum_strict[cal_idx], cum_strict[eval_idx], thresholds
    )
    recal_row = eval_ordinal_row(
        y_te[eval_idx],
        pred_cal,
        cum_cal,
        cohort="KNHANES",
        evaluation="transport_recalibrated",
        model_kind=model_kind,
        recalibration="platt",
    )

    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)
    touched = [SPLIT_AUDIT_CSV, STRICT_CSV, RECAL_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame([strict_row]).to_csv(STRICT_CSV, index=False)
    pd.DataFrame([recal_row]).to_csv(RECAL_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    strict_qwk = float(strict_row["qwk"])
    recal_qwk = float(recal_row["qwk"])
    delta = strict_qwk - V61_STRICT_QWK
    gate_pass = strict_qwk >= GATE_MIN_QWK

    if abs(delta) > 0.03:
        surprises.append(
            f"Strict QWK shifted {delta:+.4f} vs v6.1 misaligned report ({V61_STRICT_QWK:.3f}) — "
            "expected after C3 index correction"
        )

    gate_detail = (
        f"Strict transport QWK={strict_qwk:.4f} (gate >= {GATE_MIN_QWK}); "
        f"recalibrated QWK={recal_qwk:.4f}; delta vs v6.1={delta:+.4f}"
    )

    summary = pd.DataFrame(
        [
            {
                "evaluation": "strict",
                "qwk": strict_qwk,
                "qwk_ci_lower": strict_row["qwk_ci_lower"],
                "qwk_ci_upper": strict_row["qwk_ci_upper"],
                "n_test": strict_row["n_test"],
                "recall_stage3": strict_row["recall_stage3"],
            },
            {
                "evaluation": "recalibrated",
                "qwk": recal_qwk,
                "qwk_ci_lower": recal_row["qwk_ci_lower"],
                "qwk_ci_upper": recal_row["qwk_ci_upper"],
                "n_test": recal_row["n_test"],
                "recall_stage3": recal_row["recall_stage3"],
            },
        ]
    )

    print(f"\nordinal_v6_2.py SHA-256 (post-edit): {file_sha256(ORDINAL_V6_2)}")
    print_checkpoint("v6.2.1", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
