"""Generate unified logreg performance table for CKD/CVD extension."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))

import pandas as pd

PRIMARY = ["ckd_lab", "cvd", "stage4_ckm"]
COHORTS = ["nhanes", "knhanes"]


def main() -> None:
    rows = []
    for outcome in PRIMARY:
        for cohort in COHORTS:
            p = OUT / f"threshold_metrics_{outcome}_{cohort}.csv"
            if not p.exists():
                continue
            m = pd.read_csv(p)
            lr = m[m.model == "logistic_regression"]
            prob_u = lr[(lr.weight_spec == "unweighted") & (lr.threshold_type == "probabilistic")]
            youden = lr[(lr.threshold_type == "youden_train")]
            row = {"outcome": outcome, "cohort": cohort.upper()}
            for metric in ["auroc", "auprc", "brier"]:
                sub = prob_u[prob_u.metric == metric]
                if len(sub):
                    row[f"{metric}_unweighted"] = sub.iloc[0].point_estimate
            for ws in ["unweighted", "weighted"]:
                sub = youden[youden.weight_spec == ws]
                for metric in ["f1", "sensitivity", "specificity", "ppv", "npv"]:
                    r = sub[sub.metric == metric]
                    if len(r):
                        row[f"{metric}_{ws}"] = r.iloc[0].point_estimate
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "logreg_performance_summary.csv", index=False)
    print(f"Wrote {OUT / 'logreg_performance_summary.csv'}")


if __name__ == "__main__":
    main()
