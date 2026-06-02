"""Fix v3.4: distance weights + OOF threshold tuning on Option B."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_util import print_checkpoint  # noqa: E402
from data_io import load_cohort  # noqa: E402
from eval_v3 import evaluate_predictions, metrics_to_dataframe  # noqa: E402
from labels_v3 import attach_labels, load_feature_sets_v3_2  # noqa: E402
from ordinal_decode_v3 import distance_weights, tune_thresholds_oof  # noqa: E402
from ordinal_models_v3 import decode_cumulative, predict_xgb_cumulative  # noqa: E402
from paths import OUT_V3  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402


def _eval_cohort(sub, cohort, feats, alpha, thresholds=None):
    train_idx, test_idx = load_v2_split(cohort)
    prep = FeaturePreparer(feats).fit(sub.iloc[train_idx])
    X_tr = prep.transform(sub.iloc[train_idx])
    X_te = prep.transform(sub.iloc[test_idx])
    y_tr = sub.iloc[train_idx]["ckm_stage_option_b"].astype(int).to_numpy()
    y_te = sub.iloc[test_idx]["ckm_stage_option_b"].astype(int).to_numpy()
    sw = distance_weights(y_tr, alpha=alpha)
    model = build_xgb_classifier(num_class=5)
    model.fit(X_tr, y_tr, sample_weight=sw)
    proba = model.predict_proba(X_te)
    pred, _, _ = decode_cumulative(proba, thresholds=thresholds)
    return evaluate_predictions(y_te, pred, cohort=cohort, label=f"alpha={alpha}")


def main() -> int:
    out_dir = OUT_V3 / "fix_v3_4"
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = load_feature_sets_v3_2()
    feats = fs["harmonized_26_with_prevent"]

    # v3.3 baseline NHANES cumulative
    v33 = pd.read_csv(OUT_V3 / "fix_v3_3" / "decoder_vs_softmax.csv")
    base_qwk = v33[(v33["cohort"] == "NHANES") & (v33["label"] == "cumulative")]["qwk"].iloc[0]

    sub_n = attach_labels(load_cohort("NHANES"))
    sub_n = sub_n[sub_n["ckm_stage_orig"].notna()].reset_index(drop=True)
    train_idx, test_idx = load_v2_split("NHANES")
    prep = FeaturePreparer(feats).fit(sub_n.iloc[train_idx])
    X_tr = prep.transform(sub_n.iloc[train_idx])
    y_tr = sub_n.iloc[train_idx]["ckm_stage_option_b"].astype(int).to_numpy()
    sw = distance_weights(y_tr, alpha=0.5)
    best_thr, oof_qwk = tune_thresholds_oof(X_tr, y_tr, sample_weight=sw, num_class=5)
    (out_dir / "oof_thresholds.json").write_text(
        json.dumps(
            {"thresholds": best_thr.tolist(), "oof_qwk_nhanes": oof_qwk, "alpha": 0.5},
            indent=2,
        ),
        encoding="utf-8",
    )

    rows = []
    for cohort in ("NHANES", "KNHANES"):
        sub = attach_labels(load_cohort(cohort))
        sub = sub[sub["ckm_stage_orig"].notna()].reset_index(drop=True)
        rows.append(_eval_cohort(sub, cohort, feats, alpha=0.5, thresholds=best_thr))

    metrics = metrics_to_dataframe(rows)
    base_row = metrics[metrics["cohort"] == "NHANES"].iloc[0]
    two_stage_up = base_row["two_stage_error_rate"] > v33[
        (v33["cohort"] == "NHANES") & (v33["label"] == "cumulative")
    ]["two_stage_error_rate"].iloc[0]

    if two_stage_up:
        rows = []
        for cohort in ("NHANES", "KNHANES"):
            sub = attach_labels(load_cohort(cohort))
            sub = sub[sub["ckm_stage_orig"].notna()].reset_index(drop=True)
            rows.append(_eval_cohort(sub, cohort, feats, alpha=0.0, thresholds=best_thr))
        metrics = metrics_to_dataframe(rows)
        metrics["note"] = "alpha_fallback_0.0"
        surprise = "2-stage errors rose; reran with alpha=0.0"
    else:
        surprise = f"OOF thresholds={best_thr.tolist()}"

    nhanes_qwk = metrics[metrics["cohort"] == "NHANES"]["qwk"].iloc[0]
    delta = nhanes_qwk - base_qwk
    metrics["delta_vs_v33_nhanes"] = delta
    metrics.to_csv(out_dir / "metrics_vs_v3_3.csv", index=False)

    gate = 0.01 <= delta <= 0.03 and not two_stage_up
    if two_stage_up:
        gate = False
    print_checkpoint(
        "v3.4",
        [Path(__file__).resolve().parent / "ordinal_decode_v3.py"],
        {},
        {},
        metrics,
        gate,
        f"NHANES QWK={nhanes_qwk:.4f}, delta vs v3.3={delta:+.4f} (want +0.01..+0.03)",
        [surprise],
    )
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
