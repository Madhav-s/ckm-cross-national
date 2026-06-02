"""Fix 2: compare ordinal model families on harmonized_v3 features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from hash_guard import assert_unchanged  # noqa: E402
from metrics_v3 import extended_ordinal_metrics, ordinal_cut_aurocs  # noqa: E402
from ordinal_models_v3 import (  # noqa: E402
    HAS_MORD,
    HAS_ORDERED,
    predict_mord_at,
    predict_ordered_model,
    predict_xgb_cumulative,
    predict_xgb_standard,
)
from paths import BEST_MODEL_CONFIG, OUT_V3  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from v3_feature_sets import load_harmonized_v3  # noqa: E402
from v3_log import log_step  # noqa: E402


def main() -> int:
    features = load_harmonized_v3()
    rows = []
    best_qwk = -1.0
    best_name = "xgboost_softmax"

    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort)
        sub = df[df["ckm_stage"].notna()].reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        y_train = sub.iloc[train_idx]["ckm_stage"].astype(int).to_numpy()
        y_test = sub.iloc[test_idx]["ckm_stage"].astype(int).to_numpy()
        prep = FeaturePreparer(features).fit(sub.iloc[train_idx])
        X_train = prep.transform(sub.iloc[train_idx])
        X_test = prep.transform(sub.iloc[test_idx])

        candidates: list[tuple[str, np.ndarray]] = [
            ("xgboost_softmax", predict_xgb_standard(X_train, y_train, X_test)),
            ("xgboost_cumulative_isotonic", predict_xgb_cumulative(X_train, y_train, X_test)[0]),
        ]
        if HAS_ORDERED:
            try:
                candidates.append(
                    ("ordered_logit", predict_ordered_model(X_train, y_train, X_test))
                )
            except Exception as exc:
                log_step("fix2_ordered_fail", {"cohort": cohort, "error": str(exc)})
        if HAS_MORD:
            try:
                candidates.append(("mord_logistic_at", predict_mord_at(X_train, y_train, X_test)))
            except Exception as exc:
                log_step("fix2_mord_fail", {"cohort": cohort, "error": str(exc)})

        for name, pred in candidates:
            assert not np.any(np.isnan(pred)), f"NaN predictions: {name} {cohort}"
            met = extended_ordinal_metrics(y_test, pred)
            met.update(ordinal_cut_aurocs(y_test, pred))
            met.update({"cohort": cohort, "model": name})
            rows.append(met)
            if cohort == "NHANES" and met["qwk"] > best_qwk:
                best_qwk = met["qwk"]
                best_name = name

    out = OUT_V3 / "ordinal_model_comparison.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    BEST_MODEL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_CONFIG.write_text(
        json.dumps({"model": best_name, "nhanes_qwk": best_qwk}, indent=2),
        encoding="utf-8",
    )
    print(f"Best NHANES model: {best_name} QWK={best_qwk:.4f}")

    ok, _ = assert_unchanged()
    log_step("fix2_ordinal_comparison", {"best": best_name, "best_qwk": best_qwk, "hash_pass": ok})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
