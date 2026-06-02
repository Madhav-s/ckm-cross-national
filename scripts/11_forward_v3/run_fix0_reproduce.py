"""Fix 0: hash baseline + reproduce v2 NHANES harmonized XGBoost QWK without touching v2 outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from v3_feature_sets import build_feature_sets_v3, load_harmonized_v3  # noqa: E402
from hash_guard import assert_unchanged, write_baseline  # noqa: E402
from metrics_v3 import extended_ordinal_metrics  # noqa: E402
from paths import OUT_V3  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import fit_predict_ordinal  # noqa: E402
from v3_log import log_step  # noqa: E402


def main() -> int:
    fix0_dir = OUT_V3 / "fix0"
    fix0_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = write_baseline()
    print(f"Hash baseline: {baseline_path} ({len(pd.read_csv(baseline_path))} CSV files)")

    build_feature_sets_v3()
    features = load_harmonized_v3()
    nhanes = load_cohort("NHANES")
    sub = nhanes[nhanes["ckm_stage"].notna()].reset_index(drop=True)
    train_idx, test_idx = load_v2_split("NHANES")

    _, _, pred, _, _, y_test = fit_predict_ordinal(sub, features, train_idx, test_idx)
    met = extended_ordinal_metrics(y_test, pred)
    met.update(
        {
            "cohort": "NHANES",
            "model_class": "harmonized",
            "model": "xgboost",
            "objective": "multi:softprob",
            "n_features": len(features),
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "v2_baseline_qwk": 0.4731997674939058,
        }
    )
    out = fix0_dir / "reproduction_metrics.csv"
    pd.DataFrame([met]).to_csv(out, index=False)
    print(pd.DataFrame([met]).to_string(index=False))

    log_step(
        "fix0_reproduce",
        {
            "rows_in": len(sub),
            "rows_train": len(train_idx),
            "rows_test": len(test_idx),
            "features": features,
            "metrics": met,
        },
    )

    ok, changed = assert_unchanged(baseline_path)
    pd.DataFrame([{"hash_check": "PASS" if ok else "FAIL"}]).to_csv(
        fix0_dir / "hash_check.csv", index=False
    )
    if not ok:
        print("HASH FAIL", changed)
        return 1

    qwk = met["qwk"]
    if not (0.472 <= qwk <= 0.474):
        print(f"WARNING: QWK {qwk:.6f} outside 0.472-0.474 reproduction band")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
