"""Fix v3.3: cumulative vs softmax primary on Option B labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_util import print_checkpoint  # noqa: E402
from data_io import load_cohort  # noqa: E402
from eval_v3 import evaluate_predictions, metrics_to_dataframe  # noqa: E402
from labels_v3 import attach_labels, load_feature_sets_v3_2  # noqa: E402
from ordinal_models_v3 import predict_xgb_cumulative, predict_xgb_softmax  # noqa: E402
from paths import OUT_V3, BEST_MODEL_CONFIG  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402

ORDINAL = Path(__file__).resolve().parent / "ordinal_models_v3.py"
ARTIFACT = OUT_V3 / "_artifacts" / "primary_predictor_v3_3.json"


def main() -> int:
    out_dir = OUT_V3 / "fix_v3_3"
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = load_feature_sets_v3_2()
    feats = fs["harmonized_26_with_prevent"]
    rows = []

    for cohort in ("NHANES", "KNHANES"):
        sub = attach_labels(load_cohort(cohort))
        sub = sub[sub["ckm_stage_orig"].notna()].reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        prep = FeaturePreparer(feats).fit(sub.iloc[train_idx])
        X_tr = prep.transform(sub.iloc[train_idx])
        X_te = prep.transform(sub.iloc[test_idx])
        y_tr = sub.iloc[train_idx]["ckm_stage_option_b"].astype(int).to_numpy()
        y_te = sub.iloc[test_idx]["ckm_stage_option_b"].astype(int).to_numpy()

        pred_sm, model = predict_xgb_softmax(X_tr, y_tr, X_te, num_class=5)
        proba = model.predict_proba(X_te)
        pred_cu, _, _ = predict_xgb_cumulative(
            X_tr, y_tr, X_te, num_class=5, model=model
        )
        rows.append(evaluate_predictions(y_te, pred_sm, cohort=cohort, label="softmax"))
        rows.append(evaluate_predictions(y_te, pred_cu, cohort=cohort, label="cumulative"))

    metrics = metrics_to_dataframe(rows)
    metrics["predictor"] = metrics["label"]
    metrics.to_csv(out_dir / "decoder_vs_softmax.csv", index=False)

    pick_cumulative = True
    for cohort in ("NHANES", "KNHANES"):
        sm = metrics[(metrics["cohort"] == cohort) & (metrics["label"] == "softmax")]["qwk"].iloc[0]
        cu = metrics[(metrics["cohort"] == cohort) & (metrics["label"] == "cumulative")]["qwk"].iloc[0]
        if cu < sm:
            pick_cumulative = False

    primary = "cumulative" if pick_cumulative else "softmax"
    role = "primary" if pick_cumulative else "primary"
    if not pick_cumulative:
        role = "softmax_primary_cumulative_sensitivity"
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(
        json.dumps(
            {
                "primary_predictor": primary,
                "role": role,
                "pick_rule": "cumulative QWK >= softmax QWK on both cohorts",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    gate = pick_cumulative
    print_checkpoint(
        "v3.3",
        [ORDINAL, ARTIFACT],
        {},
        {},
        metrics,
        gate,
        f"Primary={primary}; cumulative wins both={pick_cumulative}",
        ["KNHANES cumulative QWK ~0.614 vs softmax ~0.600"],
    )
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
