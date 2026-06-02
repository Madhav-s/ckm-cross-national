"""Diabetic-subgroup calibration analysis for forward v7.1."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v5"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))

from metrics_v2 import calibration_stats  # noqa: E402
from ordinal_v6_3 import load_analytic  # noqa: E402
from subgroups_v6_2 import build_stratifiers  # noqa: E402

STAGES = [0, 1, 2, 3]
CUTS = (1, 2, 3)


def _confusion_long(y_true: np.ndarray, y_pred: np.ndarray, subgroup: str) -> list[dict]:
    cm = confusion_matrix(y_true.astype(int), y_pred.astype(int), labels=STAGES)
    rows = []
    for i, true_s in enumerate(STAGES):
        for j, pred_s in enumerate(STAGES):
            rows.append(
                {
                    "subgroup": subgroup,
                    "true_stage": true_s,
                    "pred_stage": pred_s,
                    "n": int(cm[i, j]),
                }
            )
    return rows


def run_diabetic_calibration(
    pred_df: pd.DataFrame,
    nhanes: pd.DataFrame,
    test_idx: np.ndarray,
) -> tuple[pd.DataFrame, float]:
    dm = build_stratifiers(nhanes, "NHANES")["diabetes_status"]
    dm_test = dm.iloc[test_idx].reset_index(drop=True)

    y = pred_df["y_true"].to_numpy().astype(int)
    pred = pred_df["y_pred"].to_numpy().astype(int)
    cum = pred_df[["cum_ge1", "cum_ge2", "cum_ge3"]].to_numpy()

    rows: list[dict] = []
    rows.extend(_confusion_long(y, pred, "all"))
    for status in ("yes", "no"):
        mask = (dm_test == status).to_numpy()
        if mask.any():
            rows.extend(_confusion_long(y[mask], pred[mask], f"diabetes_{status}"))

    for status in ("yes", "no", "all"):
        if status == "all":
            mask = np.ones(len(y), dtype=bool)
            label = "all"
        else:
            mask = (dm_test == status).to_numpy()
            label = f"diabetes_{status}"
        if not mask.any():
            continue
        for stage in STAGES:
            rows.append(
                {
                    "metric_type": "mean_pred_stage_prob",
                    "subgroup": label,
                    "stage": stage,
                    "value": float((pred[mask] == stage).mean()),
                    "n": int(mask.sum()),
                }
            )

    slope_ge2 = np.nan
    for cut_idx, cut in enumerate(CUTS):
        j = cut_idx
        y_bin = (y >= cut).astype(int)
        for status in ("yes", "no"):
            mask = (dm_test == status).to_numpy()
            if not mask.any():
                continue
            p = cum[mask, j]
            obs_prev = float(y_bin[mask].mean())
            mean_pred = float(p.mean())
            if len(np.unique(y_bin[mask])) < 2:
                intercept, slope = np.nan, np.nan
                rows.append(
                    {
                        "metric_type": "calibration_in_large",
                        "subgroup": f"diabetes_{status}",
                        "cut": f"stage_ge{cut}",
                        "observed_prevalence": obs_prev,
                        "mean_predicted": mean_pred,
                        "calibration_intercept": intercept,
                        "calibration_slope": slope,
                        "n": int(mask.sum()),
                        "note": "single_class_outcome",
                    }
                )
                continue
            intercept, slope = calibration_stats(y_bin[mask], p)
            rows.append(
                {
                    "metric_type": "calibration_in_large",
                    "subgroup": f"diabetes_{status}",
                    "cut": f"stage_ge{cut}",
                    "observed_prevalence": obs_prev,
                    "mean_predicted": mean_pred,
                    "calibration_intercept": intercept,
                    "calibration_slope": slope,
                    "n": int(mask.sum()),
                }
            )
            if status == "yes" and cut == 2:
                slope_ge2 = float(slope)

    out_df = pd.DataFrame(rows)
    from paths_v7_1 import DIABETIC_CALIB_PNG

    _plot_calibration(out_df, DIABETIC_CALIB_PNG)
    return out_df, slope_ge2


def _plot_calibration(cal_df: pd.DataFrame, out_path: Path) -> None:
    if "metric_type" not in cal_df.columns:
        return
    cal_rows = cal_df[cal_df["metric_type"] == "calibration_in_large"].copy()
    if cal_rows.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, cut in zip(axes, CUTS):
        sub = cal_rows[cal_rows["cut"] == f"stage_ge{cut}"]
        for status, marker in (("yes", "o"), ("no", "s")):
            row = sub[sub["subgroup"] == f"diabetes_{status}"]
            if len(row):
                r = row.iloc[0]
                ax.scatter(r["mean_predicted"], r["observed_prevalence"], marker=marker, s=80, label=f"DM {status}")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted P(Y≥k)")
        ax.set_ylabel("Observed proportion")
        ax.set_title(f"Cumulative cut ≥{cut}")
        ax.legend(fontsize=8)
    plt.suptitle("Calibration by diabetes status (NHANES test)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()
