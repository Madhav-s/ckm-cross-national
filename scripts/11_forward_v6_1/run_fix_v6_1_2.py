"""Fix v6.1.2 — extended feature set, joint alpha/threshold tuning, XGB eval."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_1 import hash_file_before_write, print_checkpoint  # noqa: E402
from feature_set_v6_1 import feature_set_v6_1  # noqa: E402
from ordinal_v6_1 import (  # noqa: E402
    TUNED_CONFIG_JSON,
    cohort_indices,
    eval_ordinal_row,
    fit_tuned_xgb,
    load_analytic,
    predict_cumulative,
    save_tuned_config,
)
from paths_v6_1 import LABEL_4, OUT_INTERNAL  # noqa: E402
from seeds_v6_1 import load_seeds_v6_1  # noqa: E402

METRICS_CSV = OUT_INTERNAL / "xgboost_tuned_metrics.csv"


def main() -> int:
    print("Fix v6.1.2 — JOINT ALPHA/THRESHOLD TUNING + XGBOOST")
    seeds = load_seeds_v6_1()
    feats = feature_set_v6_1()
    print(f"Feature set v6.1 (n={len(feats)}): Set B v2 + MetS derived")
    print(
        "XGBoost: multi:softprob, num_class=4, n_estimators=200, lr=0.05, "
        f"random_state={seeds['ordinal_model_seed']}"
    )
    print("Alpha grid: [0.3, 0.5, 0.7, 1.0]; threshold grid: v6 locked ±0.10 step 0.01")

    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)
    art = fit_tuned_xgb(df, train_idx, features=feats, tune=True)
    print(f"Locked alpha={art['alpha']}, thresholds={art['thresholds'].tolist()}")
    print(f"OOF QWK (train): {art['oof_qwk']:.6f}")

    pred, cum, _ = predict_cumulative(art, df, test_idx)
    y_te = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()
    row = eval_ordinal_row(
        y_te, pred, cum, cohort="NHANES", evaluation="internal", model_kind="xgboost_tuned"
    )

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    touched = [METRICS_CSV, TUNED_CONFIG_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame([row]).to_csv(METRICS_CSV, index=False)
    save_tuned_config(art, TUNED_CONFIG_JSON)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    qwk = row["qwk"]
    gate_pass = qwk >= 0.59
    gate_detail = f"NHANES test QWK={qwk:.4f} (gate >= 0.59)"
    summary = pd.DataFrame(
        [
            {
                "qwk": qwk,
                "qwk_ci_lower": row["qwk_ci_lower"],
                "qwk_ci_upper": row["qwk_ci_upper"],
                "alpha": art["alpha"],
                "thresholds": str(art["thresholds"].tolist()),
                "oof_qwk": art["oof_qwk"],
            }
        ]
    )

    if not gate_pass:
        print(f"\nGATE FAIL — v6.1.3+ report-only: {gate_detail}")
    print_checkpoint("v6.1.2", touched, hb, ha, summary, gate_pass, gate_detail, [])
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
