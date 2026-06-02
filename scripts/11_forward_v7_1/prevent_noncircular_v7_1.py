"""Non-circular PREVENT vs ML comparison for forward v7.1."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v7"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))

from prevent_baseline_v7 import assign_prevent_4class  # noqa: E402

STAGES = [0, 1, 2, 3]


def modal_stage2_predictions(n: int) -> np.ndarray:
    return np.full(n, 2, dtype=int)


def run_non_circular_comparison(
    df: pd.DataFrame,
    test_idx: np.ndarray,
    y_ml: np.ndarray,
    *,
    v7_prevent_csv: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sub = df.iloc[test_idx]
    y_prevent_label = assign_prevent_4class(sub).astype("Int64")
    valid = y_prevent_label.notna().to_numpy()
    y_true = y_prevent_label[valid].astype(int).to_numpy()
    y_pred_ml = y_ml[valid].astype(int)
    n = len(y_true)

    qwk_ml = float(cohen_kappa_score(y_true, y_pred_ml, weights="quadratic"))
    y_modal = modal_stage2_predictions(n)
    qwk_modal = float(cohen_kappa_score(y_true, y_modal, weights="quadratic"))
    within_one = float((np.abs(y_true - y_pred_ml) <= 1).mean())

    cm = confusion_matrix(y_true, y_pred_ml, labels=STAGES)
    cm_rows = []
    for i, ts in enumerate(STAGES):
        for j, ps in enumerate(STAGES):
            cm_rows.append({"true_stage": ts, "pred_stage": ps, "n": int(cm[i, j])})

    audit = {
        "v7_6_ground_truth_label": "ckm_stage_4class_ecg (Option B kidney-only)",
        "v7_6_prevent_baseline": "assign_ckm_stage (PREVENT>=20%) -> map_to_4class",
        "v7_6_qwk_prevent_vs_optionB": "≈1.0 on NHANES — label equivalence after 4-class merge, NOT feature circularity",
        "features_in_model": "Set B v2 + MetS derived (no prevent_10yr_total_cvd)",
        "v7_9_comparison": "y_true=PREVENT 4-class; y_pred=ML trained on Option B",
    }
    if v7_prevent_csv and v7_prevent_csv.exists():
        v76 = pd.read_csv(v7_prevent_csv)
        nh = v76[v76["cohort"] == "NHANES"]
        if len(nh):
            audit["v7_6_reported_qwk_prevent"] = float(nh["qwk_prevent"].iloc[0])
            audit["v7_6_reported_qwk_ml"] = float(nh["qwk_ml"].iloc[0])

    cmp_rows = [
        {
            "classifier": "ml_optionB_model_vs_prevent_label",
            "n": n,
            "qwk": qwk_ml,
            "within_one_accuracy": within_one,
            "description": "Ensemble trained Option B; evaluated vs PREVENT-inclusive 4-class label",
        },
        {
            "classifier": "modal_stage2_baseline",
            "n": n,
            "qwk": qwk_modal,
            "within_one_accuracy": float((np.abs(y_true - y_modal) <= 1).mean()),
            "description": "Naive all Stage 2 vs PREVENT-inclusive label",
        },
    ]
    return pd.DataFrame(cmp_rows), pd.DataFrame(cm_rows), audit
