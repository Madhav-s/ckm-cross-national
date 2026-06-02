"""Generate manuscript figures (Figures 1-5)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from common import load_seeds
from manuscript_common import (
    FIG_DIR,
    MODEL,
    OUT,
    OUTCOME_LABELS,
    PRIMARY_OUTCOMES,
    TABLE_DIR,
    load_f1_optimal_threshold,
    load_test_predictions,
)
from metrics_utils import _calibration_stats_w, confusion_metrics, decision_curve_net_benefits
from phase4_runner import _weights, load_primary_split_indices
from run_manuscript_tables import CONFIGS, _phase_f_probs
from run_nhanes import NHANES_CONFIG

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
JOURNAL_RC = {"figure.dpi": 300, "savefig.dpi": 300, "font.size": 9, "axes.grid": False}


def _style_ax(ax) -> None:
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def figure1_roc(seeds: dict) -> None:
    plt.rcParams.update(JOURNAL_RC)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    idx = 0
    for prefix, cfg in CONFIGS.items():
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw = _weights(cfg, df, test_idx, weighted=True)
        for outcome in PRIMARY_OUTCOMES:
            y, p = load_test_predictions(cfg, outcome, seeds)
            fpr, tpr, _ = roc_curve(y, p)
            t_f1 = load_f1_optimal_threshold(prefix, outcome)
            label = f"{prefix.upper()} {OUTCOME_LABELS[outcome]}"
            color = OKABE_ITO[idx % len(OKABE_ITO)]
            ax.plot(fpr, tpr, color=color, lw=1.8, label=label)
            # F1-optimal operating point (survey-weighted sens/spec at primary threshold)
            m = confusion_metrics(y, p, t_f1, sample_weight=sw)
            ax.scatter(
                1 - m["specificity"],
                m["sensitivity"],
                s=28,
                color=color,
                zorder=5,
                edgecolors="white",
                linewidths=0.5,
            )
            idx += 1
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("1 − Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Primary logistic regression ROC")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure1_roc_primary_lr.png", bbox_inches="tight")
    plt.close(fig)


def _binned_cal(y, p, w, n_bins=10):
    order = np.argsort(p)
    p, y = p[order], y[order]
    w = w[order] if w is not None else np.ones(len(p))
    edges = np.linspace(0, 1, n_bins + 1)
    px, py = [], []
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if not mask.any():
            continue
        px.append(np.average(p[mask], weights=w[mask]))
        py.append(np.average(y[mask], weights=w[mask]))
    return np.array(px), np.array(py)


def figure2_calibration(seeds: dict) -> None:
    plt.rcParams.update(JOURNAL_RC)
    fig, axes = plt.subplots(3, 2, figsize=(7, 8))
    for col, (prefix, cfg) in enumerate(CONFIGS.items()):
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw = _weights(cfg, df, test_idx, weighted=True)
        for row, outcome in enumerate(PRIMARY_OUTCOMES):
            ax = axes[row, col]
            y, p = load_test_predictions(cfg, outcome, seeds)
            icpt, slope = _calibration_stats_w(y, p, sw)
            px, py = _binned_cal(y, p, sw)
            ax.plot(px, py, color=OKABE_ITO[row], lw=2, marker="o", markersize=3)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
            ax.set_title(f"{prefix.upper()} {OUTCOME_LABELS[outcome]}", fontsize=8)
            ax.text(0.05, 0.92, f"slope={slope:.2f}\nintercept={icpt:.2f}",
                    transform=ax.transAxes, fontsize=7, va="top")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            _style_ax(ax)
    fig.supxlabel("Predicted probability")
    fig.supylabel("Observed risk")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure2_calibration_panels.png", bbox_inches="tight")
    plt.close(fig)


def figure3_dca(seeds: dict) -> None:
    plt.rcParams.update(JOURNAL_RC)
    thresholds = np.arange(0.05, 0.525, 0.025)
    fig, axes = plt.subplots(2, 2, figsize=(7, 6))
    for i, (prefix, cfg) in enumerate(CONFIGS.items()):
        for j, outcome in enumerate(["ckd_lab", "cvd"]):
            ax = axes[j, i]
            y, p = load_test_predictions(cfg, outcome, seeds)
            df = pd.read_parquet(cfg.data_path)
            _, test_idx = load_primary_split_indices(cfg, df)
            sw = _weights(cfg, df, test_idx, weighted=True)
            dca = decision_curve_net_benefits(y, p, thresholds, sample_weight=sw)
            ax.plot(dca.threshold_prob, dca.net_benefit_model, color=OKABE_ITO[j], lw=2, label="Model")
            ax.plot(dca.threshold_prob, dca.net_benefit_all, "k--", lw=0.8, label="Treat all")
            ax.axhline(0, color="gray", lw=0.8, linestyle=":", label="Treat none")
            ax.set_xlim(0.05, 0.50)
            ax.set_title(f"{prefix.upper()} {OUTCOME_LABELS[outcome]}", fontsize=8)
            _style_ax(ax)
            if i == 0 and j == 0:
                ax.legend(fontsize=6, frameon=False)
    fig.supxlabel("Threshold probability")
    fig.supylabel("Net benefit")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure3_dca.png", bbox_inches="tight")
    plt.close(fig)


def figure4_phase_f(seeds: dict) -> None:
    plt.rcParams.update(JOURNAL_RC)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    model_labels = {
        "direct_stage4": "Direct Stage 4",
        "or_combined": "OR-combined",
        "stacked_meta": "Stacked meta-LR",
    }
    for ax, (prefix, cfg) in zip(axes, CONFIGS.items()):
        _, y_te, _, test_probs = _phase_f_probs(cfg, seeds)
        for mi, (name, p) in enumerate(test_probs.items()):
            fpr, tpr, _ = roc_curve(y_te, p)
            ax.plot(fpr, tpr, color=OKABE_ITO[mi], lw=1.8, label=model_labels[name])
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax.set_title(prefix.upper())
        ax.set_xlabel("1 − Specificity")
        ax.set_ylabel("Sensitivity")
        ax.legend(fontsize=7, frameon=False)
        _style_ax(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure4_phase_f_roc.png", bbox_inches="tight")
    plt.close(fig)


def figure5_transport() -> None:
    plt.rcParams.update(JOURNAL_RC)
    t4 = pd.read_csv(TABLE_DIR / "table4_transport.csv")
    auroc = t4[t4.metric == "auroc"].copy()
    fig, ax = plt.subplots(figsize=(7, 4))
    scenarios = [
        ("nhanes_internal", "NHANES internal"),
        ("knhanes_internal", "KNHANES internal"),
        ("nhanes_to_knhanes", "NHANES→KNHANES"),
        ("knhanes_to_nhanes", "KNHANES→NHANES"),
    ]
    x_base = np.arange(len(PRIMARY_OUTCOMES))
    width = 0.18
    for si, (scen_key, scen_label) in enumerate(scenarios):
        sub = auroc[auroc.scenario == scen_key]
        xs = x_base + (si - 1.5) * width
        ys = []
        yerr_lo = []
        yerr_hi = []
        for outcome in PRIMARY_OUTCOMES:
            row = sub[sub.outcome == outcome]
            if row.empty:
                ys.append(np.nan)
                yerr_lo.append(0)
                yerr_hi.append(0)
            else:
                r = row.iloc[0]
                ys.append(r.point_estimate)
                yerr_lo.append(max(0.0, r.point_estimate - r.ci_lower))
                yerr_hi.append(max(0.0, r.ci_upper - r.point_estimate))
        ax.bar(
            xs, ys, width, label=scen_label, color=OKABE_ITO[si],
            yerr=[yerr_lo, yerr_hi], capsize=2, error_kw={"linewidth": 0.8},
        )
    ax.set_xticks(x_base)
    ax.set_xticklabels([OUTCOME_LABELS[o] for o in PRIMARY_OUTCOMES])
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure5_transport_auroc.png", bbox_inches="tight")
    plt.close(fig)


def figure6_cross_prediction_auroc() -> None:
    """Baseline vs CKD-augmented AUROC by scenario (cross-prediction)."""
    path = OUT / "cross_prediction" / "cross_prediction_metrics.csv"
    if not path.exists():
        return
    plt.rcParams.update(JOURNAL_RC)
    df = pd.read_csv(path)
    sub = df[(df.metric == "auroc") & (df.target_outcome == "stage4_ckm")].copy()
    scenarios = [
        ("nhanes_internal", "NHANES internal"),
        ("knhanes_internal", "KNHANES internal"),
        ("nhanes_to_knhanes", "NHANES→KNHANES"),
        ("knhanes_to_nhanes", "KNHANES→NHANES"),
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    x_base = np.arange(len(scenarios))
    width = 0.35
    for mi, spec in enumerate(["baseline", "ckd_augmented"]):
        ys, yerr_lo, yerr_hi = [], [], []
        for scen_key, _ in scenarios:
            row = sub[(sub.scenario == scen_key) & (sub.model_spec == spec)]
            if row.empty:
                ys.append(np.nan)
                yerr_lo.append(0)
                yerr_hi.append(0)
            else:
                r = row.iloc[0]
                ys.append(r.point_estimate)
                yerr_lo.append(max(0.0, r.point_estimate - r.ci_lower))
                yerr_hi.append(max(0.0, r.ci_upper - r.point_estimate))
        offset = (mi - 0.5) * width
        ax.bar(
            x_base + offset, ys, width, label=spec.replace("_", " "),
            color=OKABE_ITO[mi], yerr=[yerr_lo, yerr_hi], capsize=2, error_kw={"linewidth": 0.8},
        )
    ax.set_xticks(x_base)
    ax.set_xticklabels([s[1] for s in scenarios], rotation=15, ha="right")
    ax.set_ylabel("AUROC")
    ax.set_title("Cross-prediction: Stage 4 CKM (composite)")
    ax.set_ylim(0.65, 1.0)
    ax.legend(fontsize=7, frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure6_cross_prediction_auroc.png", bbox_inches="tight")
    plt.close(fig)


def figure7_cross_prediction_delta() -> None:
    """Paired AUROC delta (augmented − baseline) with bootstrap CIs."""
    path = OUT / "cross_prediction" / "cross_prediction_metrics.csv"
    if not path.exists():
        return
    plt.rcParams.update(JOURNAL_RC)
    df = pd.read_csv(path)
    sub = df[
        (df.metric == "auroc_delta")
        & (df.target_outcome == "stage4_ckm")
        & (df.model_spec == "delta_auroc_aug_minus_base")
    ].copy()
    scenarios = [
        ("nhanes_internal", "NHANES internal"),
        ("knhanes_internal", "KNHANES internal"),
        ("nhanes_to_knhanes", "NHANES→KNHANES"),
        ("knhanes_to_nhanes", "KNHANES→NHANES"),
    ]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    xs = np.arange(len(scenarios))
    ys, yerr_lo, yerr_hi = [], [], []
    for scen_key, _ in scenarios:
        row = sub[sub.scenario == scen_key]
        if row.empty:
            ys.append(0)
            yerr_lo.append(0)
            yerr_hi.append(0)
        else:
            r = row.iloc[0]
            ys.append(r.point_estimate)
            yerr_lo.append(max(0.0, r.point_estimate - r.ci_lower))
            yerr_hi.append(max(0.0, r.ci_upper - r.point_estimate))
    ax.axhline(0, color="gray", lw=0.8, linestyle=":")
    ax.bar(xs, ys, color=OKABE_ITO[2], yerr=[yerr_lo, yerr_hi], capsize=3, error_kw={"linewidth": 0.8})
    ax.set_xticks(xs)
    ax.set_xticklabels([s[1] for s in scenarios], rotation=15, ha="right")
    ax.set_ylabel("Δ AUROC (augmented − baseline)")
    ax.set_title("Cross-prediction AUROC gain")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure7_cross_prediction_delta_auroc.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    figure1_roc(seeds)
    figure2_calibration(seeds)
    figure3_dca(seeds)
    figure4_phase_f(seeds)
    if (TABLE_DIR / "table4_transport.csv").exists():
        figure5_transport()
    figure6_cross_prediction_auroc()
    figure7_cross_prediction_delta()
    print(f"Manuscript figures -> {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
