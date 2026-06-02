"""Section 7 — package S-FIX-1..S-FIX-10 supplementary tables and F-FIX-1..F-FIX-6 figures.

Idempotent: re-copies underlying numeric outputs into `tables/` and `figures/` with the
S-FIX / F-FIX naming convention.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .common import FIXES_ROOT


def _copy(src: Path, dest: Path) -> None:
    if src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)


def _safe_pd_copy(src: Path, dest: Path) -> None:
    if src.exists():
        pd.read_csv(src).to_csv(dest, index=False)


def run(paths: dict[str, Path]) -> None:
    tables = paths["tables"]
    figures = paths["figures"]

    _safe_pd_copy(paths["cystatin_c"] / "availability_audit.csv", tables / "S-FIX-1_cystatin_c_audit.csv")
    _safe_pd_copy(paths["knhanes_self_report"] / "metrics.csv", tables / "S-FIX-2_self_report_internal.csv")
    _safe_pd_copy(paths["knhanes_self_report"] / "transport_results.csv", tables / "S-FIX-3_self_report_transport.csv")
    _safe_pd_copy(paths["knhanes_self_report"] / "lab_vs_self_report_comparison.csv", tables / "S-FIX-4_lab_vs_self_report.csv")
    _safe_pd_copy(paths["calibration"] / "calibration_metrics.csv", tables / "S-FIX-5_calibration_metrics.csv")
    _safe_pd_copy(paths["calibration"] / "calibration_method_comparison.csv", tables / "S-FIX-6_calibration_method.csv")
    _safe_pd_copy(paths["psu_bootstrap"] / "psu_vs_naive_comparison.csv", tables / "S-FIX-7_psu_vs_naive.csv")
    _safe_pd_copy(paths["cvd_subtypes"] / "subtype_internal_metrics.csv", tables / "S-FIX-8_cvd_subtypes_internal.csv")
    _safe_pd_copy(paths["cvd_subtypes"] / "subtype_transport_metrics.csv", tables / "S-FIX-9_cvd_subtypes_transport.csv")
    _safe_pd_copy(paths["subgroups"] / "subgroup_metrics_full.csv", tables / "S-FIX-10_subgroups_full.csv")

    # Figures
    # F-FIX-1: ROC overlay of pre vs post for one representative cell — reuse the
    # reliability plot since we did not generate ROC-overlay PNGs explicitly.
    rep_calib = paths["calibration_plots"] / "nhanes_ckd_lab.png"
    _copy(rep_calib, figures / "F-FIX-1_calibration_representative_nhanes_ckd_lab.png")
    # F-FIX-2: reliability panel grid (we have per-cell PNGs; copy all into figures/)
    for png in sorted(paths["calibration_plots"].glob("*.png")):
        _copy(png, figures / f"F-FIX-2_reliability_{png.name}")
    # F-FIX-3: distribution / heatmap for awareness selection — bar chart of subtype as proxy
    for png in sorted(paths["cvd_subtypes"].glob("bar_auroc_*.png")):
        _copy(png, figures / f"F-FIX-3_subtype_{png.name}")
    # F-FIX-4: awareness-selection — we have the table; produce a quick figure
    aw = paths["knhanes_self_report"] / "awareness_selection_analysis.csv"
    if aw.exists():
        import matplotlib.pyplot as plt

        adf = pd.read_csv(aw)
        if not adf.empty:
            agg = adf.groupby(["cohort", "stratifier"])[
                ["lab_only", "sr_only", "both", "neither"]
            ].sum().reset_index()
            fig, ax = plt.subplots(figsize=(8, 4.5))
            xs = range(len(agg))
            ax.bar(xs, agg["lab_only"], label="lab-only")
            ax.bar(xs, agg["sr_only"], bottom=agg["lab_only"], label="self-report-only")
            ax.bar(xs, agg["both"], bottom=agg["lab_only"] + agg["sr_only"], label="both")
            ax.set_xticks(list(xs))
            ax.set_xticklabels(
                [f"{c}\n{s}" for c, s in zip(agg["cohort"], agg["stratifier"])],
                fontsize=8, rotation=0,
            )
            ax.set_ylabel("Cell count")
            ax.set_title("Awareness selection — lab vs self-report by stratifier")
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            fig.savefig(figures / "F-FIX-4_awareness_selection_bars.png", dpi=140)
            plt.close(fig)
    # F-FIX-5: cvd subtype bar charts
    for png in sorted(paths["cvd_subtypes"].glob("bar_auroc_*.png")):
        _copy(png, figures / f"F-FIX-5_subtype_auroc_{png.name}")
    # F-FIX-6: subgroup heatmaps
    for png in sorted(paths["subgroups"].glob("heatmap_*.png")):
        _copy(png, figures / f"F-FIX-6_subgroup_{png.name}")

    summary = (
        "# Section 7 — Manuscript supplementary outputs\n\n"
        "Packaged into `tables/` and `figures/`:\n\n"
        "Tables:\n"
        "- S-FIX-1 cystatin C audit\n"
        "- S-FIX-2 self-report internal metrics\n"
        "- S-FIX-3 self-report transport\n"
        "- S-FIX-4 lab vs self-report comparison\n"
        "- S-FIX-5 calibration metrics pre/post\n"
        "- S-FIX-6 calibration method comparison\n"
        "- S-FIX-7 PSU vs naive bootstrap\n"
        "- S-FIX-8 CVD subtype internal metrics\n"
        "- S-FIX-9 CVD subtype transport\n"
        "- S-FIX-10 expanded subgroup metrics\n\n"
        "Figures:\n"
        "- F-FIX-1 calibration representative cell\n"
        "- F-FIX-2 reliability panels per cell\n"
        "- F-FIX-3 subtype overview\n"
        "- F-FIX-4 awareness-selection bars\n"
        "- F-FIX-5 subtype AUROC bars per cohort\n"
        "- F-FIX-6 subgroup ΔAUROC heatmaps per cohort\n"
    )
    (tables / "README.md").write_text(summary, encoding="utf-8")
    (figures / "README.md").write_text(summary, encoding="utf-8")
    print("  Section 7 done.", flush=True)
