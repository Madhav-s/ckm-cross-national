"""Fix v6.6 — manuscript tables and QWK comparison figure."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6 import guard_verdict  # noqa: E402
from paths_v6 import OUT_DCA, OUT_INTERNAL, OUT_MANUSCRIPT, OUT_SENSITIVITY, OUT_TRANSPORT, OUT_V6, OUT_V3  # noqa: E402

FINAL_CKPT = OUT_V6 / "FINAL_CHECKPOINT.md"
FIG_QWK = OUT_MANUSCRIPT / "figure_qwk_5class_vs_4class.png"

MERGE_RATIONALE = (
    "Stages 2 and 3 merged into single high-risk class (primary prevention goals aligned); "
    "Stage 3 was only 2.7% of NHANES test in 5-class Option B."
)


def main() -> int:
    print("Fix v6.6 — MANUSCRIPT TABLES")
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    touched = []

    def copy_table(src: Path, dst_name: str) -> Path:
        dst = OUT_MANUSCRIPT / dst_name
        if src.exists():
            shutil.copy2(src, dst)
        touched.append(dst)
        return dst

    copy_table(OUT_INTERNAL / "baseline_metrics.csv", "table_v6_1_internal_metrics.csv")
    copy_table(OUT_TRANSPORT / "strict_metrics.csv", "table_v6_2_transport_strict.csv")
    copy_table(OUT_TRANSPORT / "recalibrated_metrics.csv", "table_v6_3_transport_recalibrated.csv")
    copy_table(OUT_SENSITIVITY / "class_compare.csv", "table_v6_4_class_compare.csv")
    copy_table(OUT_DCA / "netbenefit.csv", "table_v6_5_dca_netbenefit.csv")

    corn_internal = OUT_INTERNAL / "corn_metrics.csv"
    if corn_internal.exists():
        copy_table(corn_internal, "table_v6_s1_corn_internal.csv")

    for png in OUT_DCA.glob("dca_*.png"):
        dst = OUT_MANUSCRIPT / png.name
        shutil.copy2(png, dst)
        touched.append(dst)

    compare = pd.read_csv(OUT_SENSITIVITY / "class_compare.csv")
    plot_rows = compare[
        (compare["evaluation"].isin(["internal", "transport"]))
        & (
            ((compare["label_scheme"] == "5class") & (compare["variant"] == "strict"))
            | ((compare["label_scheme"] == "4class") & (compare["evaluation"] == "internal"))
            | (
                (compare["label_scheme"] == "4class")
                & (compare["evaluation"] == "transport_strict")
            )
        )
    ].copy()

    # Build grouped bar chart: NHANES internal + KNHANES transport strict
    chart_data = []
    v3_int = compare[(compare["label_scheme"] == "5class") & (compare["cohort"] == "NHANES") & (compare["evaluation"] == "internal")]
    v6_int = compare[(compare["label_scheme"] == "4class") & (compare["cohort"] == "NHANES") & (compare["evaluation"] == "internal")]
    v3_tr = compare[(compare["label_scheme"] == "5class") & (compare["cohort"] == "KNHANES") & (compare["evaluation"] == "transport")]
    v6_tr = compare[(compare["label_scheme"] == "4class") & (compare["cohort"] == "KNHANES") & (compare["evaluation"] == "transport_strict")]

    for label, df in (
        ("NHANES internal", pd.concat([v3_int, v6_int])),
        ("KNHANES transport", pd.concat([v3_tr, v6_tr])),
    ):
        if df.empty:
            continue
        for _, r in df.iterrows():
            chart_data.append(
                {
                    "panel": label,
                    "scheme": r["label_scheme"],
                    "qwk": r["qwk"],
                    "ci_lo": r.get("qwk_ci_lower"),
                    "ci_hi": r.get("qwk_ci_upper"),
                }
            )

    cdf = pd.DataFrame(chart_data)
    if len(cdf):
        panels = cdf["panel"].unique()
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
        for ax, panel in zip(axes[0], panels):
            sub = cdf[cdf["panel"] == panel]
            x = np.arange(len(sub))
            colors = ["#4C72B0" if s == "5class" else "#55A868" for s in sub["scheme"]]
            ax.bar(x, sub["qwk"], color=colors, alpha=0.85)
            for i, r in sub.iterrows():
                if pd.notna(r["ci_lo"]) and pd.notna(r["ci_hi"]):
                    xi = list(sub.index).index(i)
                    ax.errorbar(xi, r["qwk"], yerr=[[r["qwk"] - r["ci_lo"]], [r["ci_hi"] - r["qwk"]]], fmt="none", color="black", capsize=4)
            ax.set_xticks(x)
            ax.set_xticklabels(sub["scheme"])
            ax.set_ylabel("QWK")
            ax.set_title(panel)
            ax.set_ylim(0, max(0.7, sub["qwk"].max() + 0.05))
        fig.suptitle(f"5-class vs 4-class ordinal QWK\n{MERGE_RATIONALE}", fontsize=10)
        plt.tight_layout()
        plt.savefig(FIG_QWK, dpi=120)
        plt.close()
        touched.append(FIG_QWK)

    note_path = OUT_MANUSCRIPT / "merge_rationale.md"
    note_path.write_text(f"# 4-class merge rationale\n\n{MERGE_RATIONALE}\n", encoding="utf-8")
    touched.append(note_path)

    verdict = guard_verdict()
    FINAL_CKPT.write_text(
        f"# Forward v6 — FINAL CHECKPOINT\n\n"
        f"Hash-guard (forward_v2 + ckd_cvd + forward_v3 + forward_v4 + forward_v5): **{verdict}**\n\n"
        f"4-class label: ckm_stage_4class (merge Option B stages 2+3)\n\n"
        f"Manuscript: `{OUT_MANUSCRIPT}`\n",
        encoding="utf-8",
    )
    touched.append(FINAL_CKPT)

    hb = {str(p): hash_file_before_write(p) for p in touched}
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = pd.read_csv(OUT_INTERNAL / "baseline_metrics.csv")[["cohort", "qwk", "qwk_ci_lower", "qwk_ci_upper"]]

    print_checkpoint(
        "v6.6",
        touched,
        hb,
        ha,
        summary,
        True,
        f"Manuscript bundle written; guard {verdict}",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
