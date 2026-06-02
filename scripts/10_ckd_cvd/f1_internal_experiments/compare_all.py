"""Side-by-side summary table and F1 comparison figure."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from f1_internal_experiments.constants import OUT_ROOT, PRIMARY_F1, PRIMARY_TEST_N, PRIMARY_TRAIN_N
from f1_internal_experiments.metrics import load_primary_lr_baseline, load_primary_rf_baseline


def _summary_row_from_comparison(cmp: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment": cmp["experiment"],
        "train_n": cmp["train_n"],
        "test_n": cmp["test_n"],
        "test_prevalence": cmp["test_prevalence"],
        "auroc": cmp["auroc"],
        "f1": cmp["f1"],
        "sensitivity": cmp["sensitivity"],
        "specificity": cmp["specificity"],
        "ppv": cmp["ppv"],
        "delta_f1_vs_primary": cmp["delta_f1_vs_primary"],
        "delta_auroc_vs_primary": cmp.get("delta_auroc_vs_primary", np.nan),
        "interpretation_note": cmp.get("interpretation_note", ""),
    }


def _summary_row_from_baseline(baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment": baseline["experiment"],
        "train_n": baseline["train_n"],
        "test_n": baseline["test_n"],
        "test_prevalence": baseline["test_prevalence"],
        "auroc": baseline["auroc"],
        "f1": baseline["f1"],
        "sensitivity": baseline["sensitivity"],
        "specificity": baseline["specificity"],
        "ppv": baseline["ppv"],
        "delta_f1_vs_primary": baseline["delta_f1_vs_primary"],
        "delta_auroc_vs_primary": baseline["delta_auroc_vs_primary"],
        "interpretation_note": baseline.get("interpretation_note", ""),
    }


def build_summary(
    exp1: dict[str, Any],
    exp2: dict[str, Any],
    exp3: dict[str, Any],
    exp4: dict[str, Any],
    exp5: dict[str, Any],
    bundle: dict[str, Any],
) -> pd.DataFrame:
    y_test = bundle["y"][bundle["test_idx"]]
    test_prev = float(y_test.mean())

    lr_base = load_primary_lr_baseline()
    rf_base = load_primary_rf_baseline()
    lr_base["test_prevalence"] = test_prev
    lr_base["train_n"] = PRIMARY_TRAIN_N
    lr_base["test_n"] = PRIMARY_TEST_N
    rf_base["test_prevalence"] = test_prev
    rf_base["train_n"] = PRIMARY_TRAIN_N
    rf_base["test_n"] = PRIMARY_TEST_N

    exp4_cmp = exp4["comparisons"]
    rows = [
        _summary_row_from_baseline(lr_base),
        _summary_row_from_baseline(rf_base),
        _summary_row_from_comparison(exp1["comparison"]),
        _summary_row_from_comparison(exp2["comparison"]),
        _summary_row_from_comparison(exp3["comparison"]),
        _summary_row_from_comparison(exp4_cmp["best"]),
        _summary_row_from_comparison(exp4_cmp["1to1"]),
        _summary_row_from_comparison(exp4_cmp["10to1"]),
        _summary_row_from_comparison(exp5["comparison"]),
    ]

    df = pd.DataFrame(rows)
    df.to_csv(OUT_ROOT / "all_experiments_summary.csv", index=False)
    return df


def plot_f1_comparison(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    labels = summary["experiment"].tolist()
    f1s = summary["f1"].tolist()
    x = np.arange(len(labels))
    colors = [
        "#4472C4",
        "#5B9BD5",
        "#70AD47",
        "#FFC000",
        "#C00000",
        "#ED7D31",
        "#A5A5A5",
        "#7030A0",
        "#264478",
    ]
    bars = ax.bar(x, f1s, color=colors[: len(labels)], edgecolor="black", linewidth=0.8)

    exp3_idx = labels.index("exp3_test_set_reduction") if "exp3_test_set_reduction" in labels else -1
    if exp3_idx >= 0:
        bars[exp3_idx].set_hatch("///")
        ax.text(
            exp3_idx,
            f1s[exp3_idx] + 0.015,
            "*",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
        )

    ax.axhline(PRIMARY_F1, color="gray", ls="--", lw=1, label=f"Primary LR F1 = {PRIMARY_F1:.3f}")
    ax.set_xticks(x)
    short_labels = [
        "Primary\nLR",
        "Primary\nRF",
        "Exp1\ncluster",
        "Exp2\nSMOTE-NC",
        "Exp3\nTN red.*",
        "Exp4\nbest cost",
        "Exp4\n1:1",
        "Exp4\n10:1",
        "Exp5\nBal RF",
    ]
    ax.set_xticklabels(short_labels[: len(labels)], fontsize=8, rotation=0)
    ax.set_ylabel("F1 (test set)")
    ax.set_ylim(0, max(f1s) * 1.12)
    ax.set_title("NHANES CKD-lab: F1 across internal sensitivity experiments")
    ax.legend(loc="upper right", fontsize=8)

    caption = (
        "Exp 3 F1 is inflated by test-set manipulation (50% true-negative removal), "
        "not model improvement. Model and threshold unchanged for Exp 3."
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=8, style="italic", wrap=True)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    out_path = OUT_ROOT / "all_experiments_f1_comparison.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def compare_all(
    exp1: dict[str, Any],
    exp2: dict[str, Any],
    exp3: dict[str, Any],
    exp4: dict[str, Any],
    exp5: dict[str, Any],
    bundle: dict[str, Any],
) -> pd.DataFrame:
    summary = build_summary(exp1, exp2, exp3, exp4, exp5, bundle)
    plot_f1_comparison(summary)
    print(f"  summary: {OUT_ROOT / 'all_experiments_summary.csv'}", flush=True)
    return summary
