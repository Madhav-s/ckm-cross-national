"""Fix v6.2.5 — forward ordinal subgroup analysis (H21)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from checkpoint_v6_2 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_2 import guard_verdict  # noqa: E402
from ordinal_v6_2 import (  # noqa: E402
    LABEL_4,
    cohort_indices,
    fit_ensemble,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
)
from seeds_v6_2 import load_seeds_v6_2  # noqa: E402
from subgroups_v6_2 import (  # noqa: E402
    MIN_SUBGROUP_N,
    _qwk,
    _recall_stage,
    _within_one,
    bh_fdr,
    build_stratifiers,
    paired_delta_metric,
    point_metrics,
)

SUBGROUPS_PY = Path(__file__).resolve().parent / "subgroups_v6_2.py"
OUT_SUB = Path(__file__).resolve().parents[2] / "outputs" / "forward_v6_2" / "subgroups"
METRICS_CSV = OUT_SUB / "subgroup_metrics.csv"
SUMMARY_CSV = OUT_SUB / "subgroup_qwk_summary.csv"

METRIC_FNS = {
    "qwk": _qwk,
    "within_one_accuracy": _within_one,
    **{f"recall_stage{s}": _recall_stage(s) for s in range(4)},
}


def _evaluate_cohort(
    df: pd.DataFrame,
    test_idx: np.ndarray,
    y_pred: np.ndarray,
    cohort: str,
    evaluation: str,
    seed: int,
) -> list[dict]:
    y = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()
    sub_df = df.iloc[test_idx].reset_index(drop=True)
    stratifiers = build_stratifiers(sub_df, cohort)
    rows: list[dict] = []

    for strat_name, strat_ser in stratifiers.items():
        for level in sorted(strat_ser.dropna().unique()):
            mask = (strat_ser == level).to_numpy()
            if mask.sum() < MIN_SUBGROUP_N:
                continue
            pts = point_metrics(y[mask], y_pred[mask])
            row_base = {
                "cohort": cohort,
                "evaluation": evaluation,
                "stratifier": strat_name,
                "level": str(level),
                "n_subgroup": int(mask.sum()),
                "valid": True,
            }
            for metric_name, fn in METRIC_FNS.items():
                delta, d_lo, d_hi, p_raw = paired_delta_metric(
                    y, y_pred, mask, fn, seed=seed + hash(metric_name) % 10000
                )
                rows.append(
                    {
                        **row_base,
                        "metric": metric_name,
                        "point": pts[metric_name],
                        "delta_vs_overall": delta,
                        "delta_ci_lower": d_lo,
                        "delta_ci_upper": d_hi,
                        "p_value_raw": p_raw,
                    }
                )
    return rows


def main() -> int:
    print("Fix v6.2.5 — FORWARD ORDINAL SUBGROUP ANALYSIS")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"subgroups_v6_2.py SHA-256: {file_sha256(SUBGROUPS_PY)}")

    seeds = load_seeds_v6_2()
    cfg = load_tuned_config()
    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES")
    train_idx, test_idx_nh = cohort_indices("NHANES", nhanes)
    _, test_idx_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(
        nhanes,
        train_idx,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=cfg["thresholds"],
    )

    pred_nh, _ = predict_ensemble(art, nhanes, test_idx_nh)
    pred_kn, _ = predict_ensemble(art, knhanes, test_idx_kn)

    rows = []
    rows.extend(
        _evaluate_cohort(nhanes, test_idx_nh, pred_nh, "NHANES", "internal", seeds["bootstrap_seed"])
    )
    rows.extend(
        _evaluate_cohort(
            knhanes,
            test_idx_kn,
            pred_kn,
            "KNHANES",
            "transport_strict",
            seeds["bootstrap_seed"] + 1,
        )
    )

    metrics_df = pd.DataFrame(rows)
    pvals = metrics_df["p_value_raw"].to_numpy(dtype=float)
    reject, qvals = bh_fdr(pvals, q=0.10)
    metrics_df["p_value_bh_q10"] = qvals
    metrics_df["significant_bh_q10"] = reject

    qwk_summary = metrics_df[metrics_df["metric"] == "qwk"].sort_values(
        ["cohort", "stratifier", "level"]
    )

    OUT_SUB.mkdir(parents=True, exist_ok=True)
    touched = [METRICS_CSV, SUMMARY_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    metrics_df.to_csv(METRICS_CSV, index=False)
    qwk_summary.to_csv(SUMMARY_CSV, index=False)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    n_sig = int(reject.sum())
    surprises = [
        f"Global BH-FDR @ q=0.10: {n_sig}/{len(reject)} subgroup×metric tests significant.",
    ]
    nh_dm = qwk_summary[
        (qwk_summary["cohort"] == "NHANES") & (qwk_summary["stratifier"] == "diabetes_status")
    ]
    if len(nh_dm):
        surprises.append("NHANES QWK by diabetes: " + nh_dm[["level", "point", "p_value_bh_q10"]].to_string(index=False))

    gate_pass = len(metrics_df) > 0 and len(qwk_summary) >= 4
    gate_detail = f"Subgroup rows={len(metrics_df)}; QWK summary rows={len(qwk_summary)}; BH-significant={n_sig}"

    print("\nQWK subgroup summary (head):")
    print(qwk_summary.head(12).to_string(index=False))
    print_checkpoint("v6.2.5", touched, hb, ha, qwk_summary.head(20), gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
