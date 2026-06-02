"""Fix v3.2: Option B KDIGO-only labels + A/B/C panels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_util import file_sha256, print_checkpoint, unified_diff  # noqa: E402
from data_io import load_cohort  # noqa: E402
from eval_v3 import evaluate_predictions, metrics_to_dataframe  # noqa: E402
from labels_v3 import attach_labels, load_feature_sets_v3_2, stage3_composition_table  # noqa: E402
from ordinal_models_v3 import decode_cumulative, predict_xgb_cumulative, predict_xgb_softmax  # noqa: E402
from paths import OUT_V3  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402

DERIVED = Path(__file__).resolve().parents[1] / "03_harmonization" / "derived_variables.py"


def _run_panel(
    sub: pd.DataFrame,
    cohort: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y_col: str,
    features: list[str],
    panel: str,
    decoder: str,
    num_class: int = 5,
) -> dict:
    prep = FeaturePreparer(features).fit(sub.iloc[train_idx])
    X_train = prep.transform(sub.iloc[train_idx])
    X_test = prep.transform(sub.iloc[test_idx])
    y_train = sub.iloc[train_idx][y_col].astype(int).to_numpy()
    y_test = sub.iloc[test_idx][y_col].astype(int).to_numpy()
    stages = list(range(num_class))

    if decoder == "softmax":
        pred, model = predict_xgb_softmax(
            X_train, y_train, X_test, num_class=num_class
        )
    else:
        pred, _, model = predict_xgb_cumulative(
            X_train, y_train, X_test, num_class=num_class
        )
    met = evaluate_predictions(
        y_test, pred, cohort=cohort, label=f"{panel}_{decoder}", stages=stages
    )
    met["panel"] = panel
    met["decoder"] = decoder
    met["n_features"] = len(features)
    met["model"] = "xgboost"
    return met


def main() -> int:
    out_dir = OUT_V3 / "fix_v3_2"
    out_dir.mkdir(parents=True, exist_ok=True)

    hb_d = file_sha256(DERIVED) if DERIVED.exists() else "N/A"
    fs = load_feature_sets_v3_2()
    rows = []
    comp_parts = []

    for cohort in ("NHANES", "KNHANES"):
        df = attach_labels(load_cohort(cohort))
        sub = df[df["ckm_stage_orig"].notna()].reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        comp_parts.append(stage3_composition_table(df, cohort))

        rows.append(
            _run_panel(
                sub,
                cohort,
                train_idx,
                test_idx,
                "ckm_stage_orig",
                fs["harmonized_25"],
                "A",
                "softmax",
                5,
            )
        )
        rows.append(
            _run_panel(
                sub,
                cohort,
                train_idx,
                test_idx,
                "ckm_stage_option_b",
                fs["harmonized_26_with_prevent"],
                "B",
                "softmax",
                5,
            )
        )
        rows.append(
            _run_panel(
                sub,
                cohort,
                train_idx,
                test_idx,
                "ckm_stage_option_b",
                fs["harmonized_26_with_prevent"],
                "B",
                "cumulative",
                5,
            )
        )
        rows.append(
            _run_panel(
                sub,
                cohort,
                train_idx,
                test_idx,
                "ckm_stage_option_c",
                fs["harmonized_26_with_prevent"],
                "C",
                "softmax",
                4,
            )
        )

        # Option B confusion NHANES only export both cohorts
        prep = FeaturePreparer(fs["harmonized_26_with_prevent"]).fit(sub.iloc[train_idx])
        X_tr = prep.transform(sub.iloc[train_idx])
        X_te = prep.transform(sub.iloc[test_idx])
        yt = sub.iloc[test_idx]["ckm_stage_option_b"].astype(int).to_numpy()
        pred, _, _ = predict_xgb_cumulative(
            X_tr,
            sub.iloc[train_idx]["ckm_stage_option_b"].astype(int).to_numpy(),
            X_te,
            num_class=5,
        )
        cm = confusion_matrix(yt, pred, labels=[0, 1, 2, 3, 4])
        pd.DataFrame(
            cm,
            index=[f"true_{i}" for i in range(5)],
            columns=[f"pred_{i}" for i in range(5)],
        ).to_csv(out_dir / f"{cohort.lower()}_confusion_option_b.csv")

    pd.concat(comp_parts, ignore_index=True).to_csv(
        out_dir / "stage3_composition_prevent_kdigo.csv", index=False
    )
    metrics = metrics_to_dataframe(rows)
    metrics.to_csv(out_dir / "checkpoint_metrics.csv", index=False)
    metrics[["cohort", "panel", "decoder", "qwk", "recall_stage3"]].to_csv(
        out_dir / "abc_qwk_panel.csv", index=False
    )

    nhanes_b = metrics[(metrics["cohort"] == "NHANES") & (metrics["panel"] == "B") & (metrics["decoder"] == "softmax")].iloc[0]
    gate_qwk = nhanes_b["qwk"] >= 0.50
    gate_s3 = nhanes_b["recall_stage3"] >= 0.30
    gate = gate_qwk and gate_s3

    ha_d = file_sha256(DERIVED)
    print(unified_diff(DERIVED))
    print_checkpoint(
        "v3.2",
        [DERIVED],
        {str(DERIVED): hb_d},
        {str(DERIVED): ha_d},
        metrics,
        gate,
        f"Option B NHANES softmax QWK={nhanes_b['qwk']:.4f} (need>=0.50), S3 recall={nhanes_b['recall_stage3']:.3f} (need>=0.30)",
        [
            f"Stage 3 test count Option B: {(load_cohort('NHANES').pipe(attach_labels)['ckm_stage_option_b']==3).sum()}",
        ],
    )
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
