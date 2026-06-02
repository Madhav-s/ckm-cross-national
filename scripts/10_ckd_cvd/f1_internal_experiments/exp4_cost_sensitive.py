"""Experiment 4: cost-sensitive logistic regression (FN:FP ratio sweep)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from feature_sets import feature_list_for_outcome  # noqa: E402
from prep_data import prep_xy_custom  # noqa: E402

from f1_internal_experiments.constants import (  # noqa: E402
    COST_FN_FP_RATIOS,
    LR_C_GRID,
    OUTCOME,
    OUT_ROOT,
    PRIMARY_F1,
    SEED,
)
from f1_internal_experiments.load_data import load_nhanes_ckd_lab  # noqa: E402
from f1_internal_experiments.metrics import (  # noqa: E402
    comparison_to_primary,
    evaluate_test_metrics,
    write_comparison_csv,
)

EXP4_ROOT = OUT_ROOT / "exp4_cost_sensitive"
N_FOLDS = 5


def _cost_weights(y: np.ndarray, fn_fp_ratio: float) -> np.ndarray:
    return np.where(y == 1, float(fn_fp_ratio), 1.0)


def _cv_log_loss_weighted(
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    C: float,
    seed: int,
) -> float:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    losses: list[float] = []
    for tr, va in skf.split(X, y):
        m = LogisticRegression(
            penalty="l2",
            C=C,
            solver="lbfgs",
            max_iter=5000,
            class_weight=None,
            random_state=seed,
        )
        m.fit(X[tr], y[tr], sample_weight=sw[tr])
        p = m.predict_proba(X[va])[:, 1]
        losses.append(float(log_loss(y[va], p, sample_weight=sw[va])))
    return float(np.mean(losses))


def _tune_cost_sensitive_lr(
    X: np.ndarray,
    y: np.ndarray,
    fn_fp_ratio: float,
    seed: int,
) -> tuple[LogisticRegression, float]:
    sw = _cost_weights(y, fn_fp_ratio)
    best_c, best_loss = 1.0, float("inf")
    for c in LR_C_GRID:
        loss = _cv_log_loss_weighted(X, y, sw, c, seed)
        if loss < best_loss:
            best_loss, best_c = loss, c
    model = LogisticRegression(
        penalty="l2",
        C=best_c,
        solver="lbfgs",
        max_iter=5000,
        class_weight=None,
        random_state=seed,
    )
    model.fit(X, y, sample_weight=sw)
    return model, best_c


def _ratio_label(r: float) -> str:
    if abs(r - round(r)) < 1e-6:
        return f"{int(round(r))}to1"
    return f"{r:.3f}to1".replace(".", "p")


def run_exp4(bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    if bundle is None:
        bundle = load_nhanes_ckd_lab()
    EXP4_ROOT.mkdir(parents=True, exist_ok=True)

    df = bundle["df"]
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    y = bundle["y"]
    cfg = bundle["cfg"]

    features = feature_list_for_outcome(OUTCOME)
    X_tr_df, y_tr, imp = prep_xy_custom(df, train_idx, y[train_idx], features)
    X_te_df, y_te, _ = prep_xy_custom(df, test_idx, y[test_idx], features, imp)
    X_tr = X_tr_df.to_numpy(dtype=float)
    X_te = X_te_df.to_numpy(dtype=float)

    train_prev = float(y_tr.mean())
    inv_prev_ratio = round((1.0 - train_prev) / max(train_prev, 1e-9), 3)
    ratios = sorted(set(COST_FN_FP_RATIOS + [inv_prev_ratio]))

    sweep_rows: list[dict[str, Any]] = []
    comparisons: dict[str, dict[str, Any]] = {}

    for ratio in ratios:
        model, best_c = _tune_cost_sensitive_lr(X_tr, y_tr, ratio, SEED)
        p_tr = model.predict_proba(X_tr)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        m = evaluate_test_metrics(
            y_tr, p_tr, y_te, p_te, cfg=cfg, df=df, test_idx=test_idx
        )
        cmp = comparison_to_primary(
            m,
            experiment=f"exp4_cost_sensitive_{_ratio_label(ratio)}",
            train_n=len(train_idx),
            test_n=len(test_idx),
            test_prevalence=float(y_te.mean()),
        )
        sweep_rows.append(
            {
                "cost_fn_fp_ratio": ratio,
                "best_C": best_c,
                "inverse_prevalence_ratio": inv_prev_ratio,
                "is_inverse_prevalence": abs(ratio - inv_prev_ratio) < 1e-6,
                **{k: m[k] for k in ["auroc", "f1", "sensitivity", "specificity", "ppv", "npv", "threshold"]},
                "delta_f1_vs_primary": cmp["delta_f1_vs_primary"],
            }
        )
        if abs(ratio - 1.0) < 1e-6:
            comparisons["1to1"] = {**cmp, "experiment": "exp4_cost_sensitive_1to1"}
        if abs(ratio - 10.0) < 1e-6:
            comparisons["10to1"] = {**cmp, "experiment": "exp4_cost_sensitive_10to1"}

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(EXP4_ROOT / "cost_sensitive_sweep.csv", index=False)

    best_row = sweep_df.loc[sweep_df["f1"].idxmax()]
    best_ratio = float(best_row["cost_fn_fp_ratio"])
    best_cmp = comparison_to_primary(
        {
            "auroc": best_row["auroc"],
            "f1": best_row["f1"],
            "sensitivity": best_row["sensitivity"],
            "specificity": best_row["specificity"],
            "ppv": best_row["ppv"],
            "npv": best_row["npv"],
            "threshold": best_row["threshold"],
        },
        experiment="exp4_cost_sensitive_best",
        train_n=len(train_idx),
        test_n=len(test_idx),
        test_prevalence=float(y_te.mean()),
        interpretation_note=f"Best F1 at FN:FP={best_ratio}:1",
    )
    comparisons["best"] = best_cmp
    write_comparison_csv(EXP4_ROOT / "comparison_to_primary.csv", best_cmp)

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    x = sweep_df["cost_fn_fp_ratio"].to_numpy()
    ax1.plot(x, sweep_df["f1"], "o-", color="#4472C4", label="F1", linewidth=2)
    ax1.axhline(PRIMARY_F1, color="gray", ls="--", label=f"Primary LR F1={PRIMARY_F1:.3f}")
    ax1.axvline(inv_prev_ratio, color="green", ls=":", label=f"Inverse-prev ratio={inv_prev_ratio}")
    ax1.set_xlabel("FN cost : FP cost ratio")
    ax1.set_ylabel("F1 (test)")
    ax2 = ax1.twinx()
    ax2.plot(x, sweep_df["sensitivity"], "s--", color="#C00000", label="Sensitivity")
    ax2.set_ylabel("Sensitivity (test)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)
    ax1.set_title("Cost-sensitive LR: F1 and sensitivity vs FN:FP ratio")
    fig.tight_layout()
    fig.savefig(EXP4_ROOT / "cost_ratio_curve.png", dpi=120)
    plt.close(fig)

    peak_note = (
        f"F1 peaks at ratio {best_ratio}:1 "
        f"({'matches' if abs(best_ratio - inv_prev_ratio) < 0.15 else 'differs from'} "
        f"inverse-prevalence reference {inv_prev_ratio}:1)."
    )
    summary = f"""# Experiment 4: Cost-sensitive LR sweep

## Setup

- Sample weights: `weight = FN_cost` if positive else `FP_cost` (FP=1).
- `class_weight=None` (no double-counting with balanced weights).
- C tuned by 5-fold CV log-loss on training set (grid {LR_C_GRID}).
- Ratios: {ratios} (includes inverse-prevalence {inv_prev_ratio}:1 from train prev {train_prev:.1%}).

## Best result

| Metric | Value | Delta vs primary LR |
|--------|-------|---------------------|
| F1 | {best_row['f1']:.3f} | {best_cmp['delta_f1_vs_primary']:+.3f} |
| AUROC | {best_row['auroc']:.3f} | {best_cmp['delta_auroc_vs_primary']:+.3f} |
| Sensitivity | {best_row['sensitivity']:.3f} | — |

## Interpretation

{peak_note}

F1 range across sweep: {sweep_df['f1'].min():.3f} – {sweep_df['f1'].max():.3f}.
"""
    (EXP4_ROOT / "SUMMARY.md").write_text(summary, encoding="utf-8")

    print(
        f"  exp4: best_ratio={best_ratio} F1={best_row['f1']:.4f} "
        f"dF1={best_cmp['delta_f1_vs_primary']:+.4f}",
        flush=True,
    )
    return {
        "comparisons": comparisons,
        "sweep_df": sweep_df,
        "best_ratio": best_ratio,
        "inv_prev_ratio": inv_prev_ratio,
    }
