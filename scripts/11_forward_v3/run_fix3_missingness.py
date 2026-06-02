"""Fix 3: cohort missingness audit + v3 preparer + refit best ordinal model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from hash_guard import assert_unchanged  # noqa: E402
from metrics_v3 import extended_ordinal_metrics  # noqa: E402
from model_dispatch import load_best_model_name, predict_best  # noqa: E402
from paths import OUT_V3  # noqa: E402
from prep_features_v3 import FeaturePreparerV3, load_harmonized_features, missingness_audit  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from v3_log import log_step  # noqa: E402


def main() -> int:
    features = load_harmonized_features()
    audit = missingness_audit(features)
    n_indicators = int(audit["either_cohort_gt5pct"].sum())

    model_name = load_best_model_name()
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort)
        sub = df[df["ckm_stage"].notna()].reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        prep = FeaturePreparerV3(features, audit=audit).fit(sub.iloc[train_idx])
        X_train = prep.transform(sub.iloc[train_idx])
        X_test = prep.transform(sub.iloc[test_idx])
        y_train = sub.iloc[train_idx]["ckm_stage"].astype(int).to_numpy()
        y_test = sub.iloc[test_idx]["ckm_stage"].astype(int).to_numpy()
        pred = predict_best(model_name, X_train, y_train, X_test)
        met = extended_ordinal_metrics(y_test, pred)
        met.update(
            {
                "cohort": cohort,
                "model": model_name,
                "n_base_features": len(features),
                "n_model_features": prep.n_features_out,
                "n_missingness_indicators": len(prep.miss_indicator_cols),
            }
        )
        rows.append(met)

    out = OUT_V3 / "fix3_missingness_metrics.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Audit indicators (either cohort >5%): {n_indicators}")

    summary = {
        "n_base": len(features),
        "n_indicators_cohort_rule": n_indicators,
        "indicator_cols": "see preparer miss_indicator_cols in log",
        "metrics": rows,
    }
    log_step("fix3_missingness", summary)

    ok, _ = assert_unchanged()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
