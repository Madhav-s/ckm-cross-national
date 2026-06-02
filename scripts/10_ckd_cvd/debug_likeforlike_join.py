"""Dump like-for-like join mismatches for debugging."""

from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "outputs" / "ckd_cvd"
MODEL = "logistic_regression"

comp = pd.read_csv(OUT / "design_bootstrap_comparison.csv")
big = comp[comp["ci_upper_delta_likeforlike"].abs() > 0.5].head(5)

print("=== 5 rows with |ci_upper_delta_likeforlike| > 0.5 ===\n")
for n, (_, r) in enumerate(big.iterrows(), 1):
    print(f"--- Example {n} ---")
    print("DESIGN-AWARE (comparison file):")
    print(
        {
            "cohort": r.cohort,
            "outcome": r.outcome,
            "threshold_type": r.threshold_type,
            "metric": r.metric,
            "point_estimate": r.point_estimate,
            "ci_lower": r.ci_lower_design,
            "ci_upper": r.ci_upper_design,
        }
    )

    path = OUT / f"threshold_metrics_{r.outcome}_{r.cohort}.csv"
    tm = pd.read_csv(path)
    w = tm[
        (tm.model == MODEL)
        & (tm.weight_spec == "weighted")
        & (tm.metric == r.metric)
        & (tm.threshold_type == r.threshold_type)
    ]
    print(f"NAIVE WEIGHTED candidates in {path.name} (n={len(w)}):")
    for _, x in w.iterrows():
        print(
            {
                "cohort": x.dataset,
                "outcome": x.outcome,
                "threshold_type": x.threshold_type,
                "threshold_value": x.threshold_value,
                "metric": x.metric,
                "point_estimate": x.point_estimate,
                "ci_lower": x.ci_lower,
                "ci_upper": x.ci_upper,
            }
        )

    # show what design_df had for threshold_value
    design = pd.read_csv(OUT / "design_aware_bootstrap_cis.csv")
    drow = design[
        (design.cohort == r.cohort)
        & (design.outcome == r.outcome)
        & (design.threshold_type == r.threshold_type)
        & (design.metric == r.metric)
    ]
    if len(drow):
        print("DESIGN source row threshold_value:", drow.iloc[0].threshold_value)
    print()
