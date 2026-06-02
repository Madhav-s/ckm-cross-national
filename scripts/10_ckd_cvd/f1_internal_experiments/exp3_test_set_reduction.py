"""Experiment 3: remove 50% of test true negatives (no retrain)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from metrics_utils import confusion_metrics  # noqa: E402

from f1_internal_experiments.constants import (  # noqa: E402
    EXP3_INTERPRETATION_NOTE,
    EXP3_WARNING,
    OUT_ROOT,
    PRIMARY_F1,
    PRIMARY_THRESHOLD,
    SEED,
)
from f1_internal_experiments.metrics import comparison_to_primary, write_comparison_csv  # noqa: E402

EXP3_ROOT = OUT_ROOT / "exp3_test_set_reduction"
PRED_PATH = ROOT / "outputs" / "ckd_cvd" / "predictions" / "nhanes_ckd_lab_logistic_regression.csv"


def run_exp3() -> dict[str, Any]:
    EXP3_ROOT.mkdir(parents=True, exist_ok=True)
    (EXP3_ROOT / "WARNING.md").write_text(EXP3_WARNING, encoding="utf-8")

    pred = pd.read_csv(PRED_PATH)
    test = pred[pred["split"] == "test"].copy()
    y = test["true_label"].to_numpy(dtype=int)
    p = test["predicted_probability"].to_numpy(dtype=float)

    tn_idx = np.where(y == 0)[0]
    pos_idx = np.where(y == 1)[0]
    rng = np.random.default_rng(SEED)
    n_remove = len(tn_idx) // 2
    remove_idx = set(rng.choice(tn_idx, size=n_remove, replace=False).tolist())
    keep_idx = np.array([i for i in range(len(y)) if i not in remove_idx])

    y_red = y[keep_idx]
    p_red = p[keep_idx]
    test_prev = float(y_red.mean())
    test_n = len(y_red)

    tval = PRIMARY_THRESHOLD
    cm = confusion_metrics(y_red, p_red, tval)
    auroc = float(roc_auc_score(y_red, p_red)) if len(np.unique(y_red)) > 1 else np.nan

    m = {
        "threshold": tval,
        "auroc": auroc,
        "auprc": np.nan,
        "f1": cm["f1"],
        "sensitivity": cm["sensitivity"],
        "specificity": cm["specificity"],
        "ppv": cm["ppv"],
        "npv": cm["npv"],
        "tp": cm["tp"],
        "fp": cm["fp"],
        "tn": cm["tn"],
        "fn": cm["fn"],
    }

    result_row = {
        "experiment": "exp3_test_set_reduction",
        "train_n": np.nan,
        "test_n_original": len(y),
        "test_n_reduced": test_n,
        "n_tn_removed": n_remove,
        "test_prevalence_original": float(y.mean()),
        "test_prevalence_reduced": test_prev,
        "threshold_fixed_primary": tval,
        **{k: m[k] for k in ["auroc", "f1", "sensitivity", "specificity", "ppv", "npv", "tp", "fp", "tn", "fn"]},
    }
    pd.DataFrame([result_row]).to_csv(EXP3_ROOT / "reduced_test_metrics.csv", index=False)

    cmp = comparison_to_primary(
        m,
        experiment="exp3_test_set_reduction",
        train_n=4661,
        test_n=test_n,
        test_prevalence=test_prev,
        interpretation_note=EXP3_INTERPRETATION_NOTE,
    )
    write_comparison_csv(EXP3_ROOT / "comparison_to_primary.csv", cmp)

    summary = f"""{EXP3_WARNING}

# Experiment 3: Test-set TN reduction (50%)

## Results (model unchanged; fixed threshold {tval:.2f})

| Metric | Reduced test | Primary (full test) |
|--------|--------------|---------------------|
| Test N | {test_n} | {len(y)} |
| Prevalence | {test_prev:.1%} | {y.mean():.1%} |
| F1 | {m['f1']:.3f} | {PRIMARY_F1:.3f} |
| AUROC | {m['auroc']:.3f} | — |
| Sensitivity | {m['sensitivity']:.3f} | — |
| Specificity | {m['specificity']:.3f} | — |
| PPV | {m['ppv']:.3f} | — |

## Interpretation

The F1 increase (Δ = {cmp['delta_f1_vs_primary']:+.3f}) is **mechanical**, not real model improvement.
AUROC shift ({cmp['delta_auroc_vs_primary']:+.3f}) reflects the altered test population.
"""
    (EXP3_ROOT / "SUMMARY.md").write_text(summary, encoding="utf-8")

    print(
        f"  exp3: test_n={test_n} prev={test_prev:.3f} F1={m['f1']:.4f} "
        f"dF1={cmp['delta_f1_vs_primary']:+.4f} (INFLATED)",
        flush=True,
    )
    return {"metrics": m, "comparison": cmp, "result_row": result_row}
