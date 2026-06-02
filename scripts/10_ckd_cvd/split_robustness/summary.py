"""Auto-generate SUMMARY.md from split robustness outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from split_robustness.constants import DELTA_AUROC_FLAG, OUT_ROOT


def write_summary(
    splits: dict,
    split_comparison: pd.DataFrame,
    transport_comparison: pd.DataFrame,
    learning_curve: pd.DataFrame,
) -> None:
    lines: list[str] = [
        "# Split robustness — reversed 33% train / 67% test\n",
        "**Sensitivity analysis only.** Primary 67/33 cohort-level splits and all "
        "headline results are unchanged.\n",
        "## Pre-commitment\n",
        "This analysis is reported **regardless of outcome direction** per "
        "pre-commitment to avoid selective reporting.\n",
        "## Design note\n",
        "- **Primary:** one split per cohort (~67% train) from Phase 4; same train/test "
        "rows for all outcomes.\n",
        "- **This experiment:** new split **per (cohort, outcome)** with exactly "
        "**1/3 train, 2/3 test** per class (`random_state=42`).\n",
        "- Test data never used for imputation, tuning, threshold selection, or CV.\n",
        "\n## Split verification\n",
    ]

    for (cohort, outcome), bundle in sorted(splits.items()):
        s = bundle["stats"]
        lines.append(
            f"- **{cohort} / {outcome}:** train n={s['n_train']} ({s['train_frac']:.3f}), "
            f"test n={s['n_test']}, prevalence train={s['prev_train']:.4f} "
            f"test={s['prev_test']:.4f} "
            f"(`outputs/ckd_cvd/split_robustness/split_indices_{cohort}_{outcome}.csv`)\n"
        )

    lines.append("\n## Primary vs reversed — AUROC / F1 deltas\n")
    lines.append(
        "`delta_auroc = primary_auroc - reversed_auroc` (positive ⇒ primary 67/33 split better).\n"
    )
    if not split_comparison.empty:
        flagged = split_comparison[
            split_comparison["delta_auroc"].abs() > DELTA_AUROC_FLAG
        ]
        lines.append(
            f"- Cells with |ΔAUROC| > {DELTA_AUROC_FLAG}: **{len(flagged)}** / "
            f"{len(split_comparison)} "
            f"(`outputs/ckd_cvd/split_robustness/split_comparison.csv`)\n"
        )
        for weight_spec in ("unweighted", "weighted"):
            sub = split_comparison[split_comparison["weight_spec"] == weight_spec]
            if sub.empty:
                continue
            med = sub["delta_auroc"].median()
            mean = sub["delta_auroc"].mean()
            lines.append(
                f"- **{weight_spec}:** median ΔAUROC={med:+.4f}, mean ΔAUROC={mean:+.4f}\n"
            )
        lines.append("\n### Largest |ΔAUROC| (top 5)\n")
        top = split_comparison.reindex(
            split_comparison["delta_auroc"].abs().sort_values(ascending=False).index
        ).head(5)
        for _, r in top.iterrows():
            lines.append(
                f"- {r['cohort']} {r['outcome']} {r['model']} ({r['weight_spec']}): "
                f"primary={r['primary_auroc']:.4f}, reversed={r['reversed_auroc']:.4f}, "
                f"Δ={r['delta_auroc']:+.4f}\n"
            )

    lines.append("\n## Cross-national transport (LR)\n")
    if not transport_comparison.empty:
        for _, r in transport_comparison.iterrows():
            lines.append(
                f"- {r['direction']} {r['outcome']} ({r['weight_spec']}): "
                f"primary={r['primary_auroc']:.4f}, reversed={r['reversed_auroc']:.4f}, "
                f"Δ={r['delta_auroc']:+.4f}\n"
            )

    lines.append("\n## Learning curves (10% holdout, LR)\n")
    lines.append(
        "Holdout is disjoint from every training subset. "
        "Source: `outputs/ckd_cvd/split_robustness/learning_curve_data.csv`.\n"
    )
    for (cohort, outcome), grp in learning_curve.groupby(["cohort", "outcome"]):
        grp = grp.sort_values("train_frac_of_full_n")
        a33 = grp.loc[grp["train_frac_of_full_n"].sub(0.33).abs().idxmin(), "holdout_auroc"]
        a67 = grp.loc[grp["train_frac_of_full_n"].sub(0.67).abs().idxmin(), "holdout_auroc"]
        a90 = grp.loc[grp["train_frac_of_full_n"].sub(0.90).abs().idxmin(), "holdout_auroc"]
        plateau = abs(a90 - a67) < 0.02
        lines.append(
            f"- **{cohort} {outcome}:** AUROC@~33% train={a33:.4f}, @~67%={a67:.4f}, "
            f"@~90%={a90:.4f} — "
            f"{'plateau suggests limited gain from more data' if plateau else 'still gaining with more training data'}\n"
        )

    lines.append("\n## Interpretation guide\n")
    n_flag = (
        len(split_comparison[split_comparison["delta_auroc"].abs() > DELTA_AUROC_FLAG])
        if not split_comparison.empty
        else 0
    )
    if n_flag >= len(split_comparison) // 2:
        lines.append(
            "Many cells show |ΔAUROC| > 0.03: **training sample size matters** for this "
            "pipeline; the primary 67/33 split is justified.\n"
        )
    else:
        lines.append(
            "Most cells show |ΔAUROC| ≤ 0.03: performance is relatively **stable** when "
            "training size is halved — supports the view that **feature/signal quality**, "
            "not raw N alone, limits gains (consistent with Part 5: tree models did not "
            "beat LR by ≥0.03 F1).\n"
        )

    path = OUT_ROOT / "SUMMARY.md"
    path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {path}", flush=True)
