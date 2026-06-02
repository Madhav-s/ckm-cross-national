"""Fix v3.1: cumulative decoder bug fix verification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_util import file_sha256, print_checkpoint, unified_diff  # noqa: E402
from data_io import load_cohort  # noqa: E402
from ordinal_models_v3 import (  # noqa: E402
    decode_cumulative_legacy_buggy,
    decode_cumulative,
    predict_xgb_cumulative,
)
from paths import OUT_V3  # noqa: E402
from prep_features_v2 import FeaturePreparer, load_set_b_v2  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402

ORDINAL_PATH = Path(__file__).resolve().parent / "ordinal_models_v3.py"


def main() -> int:
    out_dir = OUT_V3 / "fix_v3_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    hb = file_sha256(ORDINAL_PATH)

    features = load_set_b_v2()
    sub = load_cohort("NHANES")
    sub = sub[sub["ckm_stage"].notna()].reset_index(drop=True)
    train_idx, test_idx = load_v2_split("NHANES")
    prep = FeaturePreparer(features).fit(sub.iloc[train_idx])
    X_train = prep.transform(sub.iloc[train_idx])
    X_test = prep.transform(sub.iloc[test_idx])
    y_train = sub.iloc[train_idx]["ckm_stage"].astype(int).to_numpy()
    y_test = sub.iloc[test_idx]["ckm_stage"].astype(int).to_numpy()

    model = build_xgb_classifier()
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)

    pred_old = decode_cumulative_legacy_buggy(proba)
    pred_new, cum, ge = decode_cumulative(proba)
    qwk_old = cohen_kappa_score(y_test, pred_old, weights="quadratic")
    qwk_new = cohen_kappa_score(y_test, pred_new, weights="quadratic")

    row = pd.DataFrame(
        [
            {"decoder": "legacy_ks0", "nhanes_qwk": qwk_old},
            {"decoder": "fixed_cumulative", "nhanes_qwk": qwk_new},
        ]
    )
    row.to_csv(out_dir / "decoder_qwk_before_after.csv", index=False)

    if qwk_new < 0.45:
        i = 0
        dump = pd.DataFrame(
            {
                "proba": list(proba[i]),
                "ge": list(ge[i]),
                "cum": list(cum[i]),
            }
        )
        dump.to_csv(out_dir / "debug_one_row.csv", index=False)
        print("GATE FAIL: dumping proba/ge/cum for row 0", dump)

    metrics = pd.DataFrame(
        [
            {
                "cohort": "NHANES",
                "decoder": "legacy",
                "qwk": qwk_old,
                "within_one_accuracy": (np.abs(y_test - pred_old) <= 1).mean(),
            },
            {
                "cohort": "NHANES",
                "decoder": "fixed",
                "qwk": qwk_new,
                "within_one_accuracy": (np.abs(y_test - pred_new) <= 1).mean(),
            },
        ]
    )

    ha = file_sha256(ORDINAL_PATH)
    gate = qwk_new >= 0.45
    print(unified_diff(ORDINAL_PATH))
    print_checkpoint(
        "v3.1",
        [ORDINAL_PATH],
        {str(ORDINAL_PATH): hb},
        {str(ORDINAL_PATH): ha},
        metrics,
        gate,
        f"NHANES QWK fixed={qwk_new:.4f} (need >=0.45), legacy={qwk_old:.4f}",
        [f"Legacy QWK {qwk_old:.3f} matches diagnostic ~0.07" if qwk_old < 0.15 else "Legacy higher than expected"],
    )
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
