"""Build comparison_to_primary.csv and write SUMMARY.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from f1_push.constants import CELLS, F1_WIN_DELTA, OUT_ROOT
from f1_push.metrics_helper import load_primary_lr_row


def build_comparison(
    cascaded: pd.DataFrame,
    utility: pd.DataFrame,
    stacked: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cohort, outcome in CELLS:
        prim_f1 = load_primary_lr_row(cohort, outcome, "f1")
        prim_auroc = load_primary_lr_row(cohort, outcome, "auroc")
        for strategy, df in [
            ("cascaded", cascaded),
            ("utility_threshold", utility),
            ("stacked", stacked),
        ]:
            sub = df[(df["cohort"] == cohort) & (df["outcome"] == outcome)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "strategy": strategy,
                    "primary_lr_f1": prim_f1["point"],
                    "primary_lr_f1_ci_lower": prim_f1["ci_lower"],
                    "primary_lr_f1_ci_upper": prim_f1["ci_upper"],
                    "primary_lr_auroc": prim_auroc["point"],
                    "strategy_f1": r["f1"],
                    "strategy_auroc": r["auroc"],
                    "delta_f1": r["f1"] - prim_f1["point"],
                    "delta_auroc": r["auroc"] - prim_auroc["point"],
                    "f1_outside_primary_ci": r.get("f1_outside_primary_ci", False),
                    "strategy_works": r.get("strategy_works", False),
                    "sensitivity": r.get("sensitivity"),
                    "specificity": r.get("specificity"),
                    "ppv": r.get("ppv"),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_ROOT / "comparison_to_primary.csv", index=False)
    return out


def write_summary(comparison: pd.DataFrame) -> None:
    works = comparison[comparison["strategy_works"]]
    fails = comparison[~comparison["strategy_works"]]

    target = comparison[
        comparison["cohort"].eq("knhanes")
        & comparison["outcome"].isin(["cvd", "stage4_ckm"])
    ]

    any_works = len(works) > 0
    target_works = works[
        works["cohort"].eq("knhanes")
        & works["outcome"].isin(["cvd", "stage4_ckm"])
    ]

    lines = [
        "# F1-push experiment summary",
        "",
        "## Pre-commitment statement",
        "",
        "This analysis is reported **regardless of outcome direction**. All three strategies "
        "were evaluated on all six cohort×outcome cells. A strategy that fails everywhere "
        "is reported as such — the deliverable is the analysis, not a win.",
        "",
        f"Success rule: ΔF1 ≥ {F1_WIN_DELTA} vs primary LR, AUROC drop < 0.02, and F1 "
        "outside the primary LR bootstrap CI.",
        "",
        "## Strategy 1 results (cascaded)",
        "",
    ]
    s1 = comparison[comparison["strategy"] == "cascaded"]
    for _, r in s1.iterrows():
        flag = "**WORKS**" if r["strategy_works"] else "no"
        lines.append(
            f"- **{r['cohort']} {r['outcome']}:** F1 {r['strategy_f1']:.3f} "
            f"(primary {r['primary_lr_f1']:.3f}, Δ={r['delta_f1']:+.3f}), "
            f"AUROC {r['strategy_auroc']:.3f} — {flag}"
        )

    lines.extend(["", "## Strategy 2 results (utility threshold)", ""])
    s2 = comparison[comparison["strategy"] == "utility_threshold"]
    for _, r in s2.iterrows():
        flag = "**WORKS**" if r["strategy_works"] else "no"
        lines.append(
            f"- **{r['cohort']} {r['outcome']}:** F1 {r['strategy_f1']:.3f} "
            f"(primary {r['primary_lr_f1']:.3f}, Δ={r['delta_f1']:+.3f}) — {flag}"
        )

    lines.extend(["", "## Strategy 3 results (stacked)", ""])
    s3 = comparison[comparison["strategy"] == "stacked"]
    for _, r in s3.iterrows():
        flag = "**WORKS**" if r["strategy_works"] else "no"
        lines.append(
            f"- **{r['cohort']} {r['outcome']}:** F1 {r['strategy_f1']:.3f} "
            f"(primary {r['primary_lr_f1']:.3f}, Δ={r['delta_f1']:+.3f}) — {flag}"
        )

    lines.extend(["", "## What worked, by cell", ""])
    if works.empty:
        lines.append("No cell met all three success criteria for any strategy.")
    else:
        for _, r in works.iterrows():
            lines.append(
                f"- **{r['cohort']} {r['outcome']}** / {r['strategy']}: "
                f"F1 {r['strategy_f1']:.3f} (Δ={r['delta_f1']:+.3f})"
            )

    lines.extend(["", "## What didn't, by cell", ""])
    for _, r in fails.iterrows():
        lines.append(
            f"- **{r['cohort']} {r['outcome']}** / {r['strategy']}: "
            f"F1 {r['strategy_f1']:.3f} (Δ={r['delta_f1']:+.3f}), "
            f"outside_ci={r['f1_outside_primary_ci']}"
        )

    lines.extend(["", "## Honest conclusion", ""])
    if not any_works:
        lines.append(
            "**F1 ceiling confirmed for these three new strategies.** None improved F1 by "
            "≥0.02 on any cell while preserving AUROC and exceeding the primary LR bootstrap "
            "CI. Prior work (F1-optimal threshold, SMOTE, trees, MLP, etc.) already explored "
            "adjacent ideas; this pass tested cascaded architecture, utility thresholds, and "
            "stacking — all failed the pre-specified win criteria."
        )
    elif target_works.empty:
        lines.append(
            "Some cells improved under loose inspection, but **no target cell** "
            "(KNHANES CVD, KNHANES Stage 4) met all success criteria. F1 gains on NHANES "
            "or KNHANES CKD-lab do not change the headline for the low-prevalence targets."
        )
    else:
        lines.append(
            f"**Partial success:** {len(target_works)} target-cell strategy result(s) met "
            "criteria — see table above. Interpret cautiously; bootstrap CIs overlap primary "
            "for most cells."
        )

    lines.extend(["", "## What this means for the manuscript", ""])
    lines.append(
        "- Continue leading with **AUROC/AUPRC** and DCA; F1 at F1-optimal remains a "
        "reported operating point, not the primary claim."
    )
    lines.append(
        "- KNHANES low-prevalence cells (CVD, Stage 4) show structurally low F1 despite "
        "good discrimination — consistent with `outputs/ckd_cvd/diagnostics/ckd_f1_diagnosis.md`."
    )
    if not any_works:
        lines.append(
            "- **No further F1-focused model architecture changes** are warranted without "
            "changing the prediction task (labels, features, or longitudinal confirmation)."
        )
    lines.append("")
    lines.append("Source: `outputs/ckd_cvd/f1_push/comparison_to_primary.csv`")

    (OUT_ROOT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
