"""Fix v6.5 — decision curve analysis (4-class binary cuts)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6 import hash_file_before_write, print_checkpoint  # noqa: E402
from ordinal_v6 import (  # noqa: E402
    cohort_indices,
    fit_baseline_xgb,
    knhanes_cal_eval_split,
    load_analytic,
    load_thresholds,
    predict_from_artifact,
    recalibrate_cumulative_platt,
)
from paths_v6 import OUT_DCA  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v2"))
from metrics_v2 import net_benefit, prevalence  # noqa: E402

NETBENEFIT_CSV = OUT_DCA / "netbenefit.csv"
CUTS = (1, 2, 3)


def _treat_all_none(y: np.ndarray, pt: float) -> tuple[float, float]:
    p = prevalence(y)
    ta = p - (1 - p) * (pt / (1 - pt)) if pt < 1 else np.nan
    return 0.0, ta


def main() -> int:
    print("Fix v6.5 — DECISION CURVE ANALYSIS (4-class)")
    OUT_DCA.mkdir(parents=True, exist_ok=True)
    thresholds_pt = np.arange(0.05, 0.301, 0.01)

    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES", uacr_subset=True)
    train_idx, test_idx_nh = cohort_indices("NHANES", nhanes)
    _, test_idx_kn = cohort_indices("KNHANES", knhanes)

    art = fit_baseline_xgb(nhanes, train_idx, tune_thr=False, thresholds=load_thresholds())

    scenarios: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    _, cum_nh, _ = predict_from_artifact(art, nhanes, test_idx_nh)
    y_nh = nhanes.iloc[test_idx_nh]["ckm_stage_4class"].astype(int).to_numpy()
    scenarios["nhanes_internal"] = (y_nh, cum_nh)

    _, cum_kn, _ = predict_from_artifact(art, knhanes, test_idx_kn)
    y_kn = knhanes.iloc[test_idx_kn]["ckm_stage_4class"].astype(int).to_numpy()
    scenarios["knhanes_strict"] = (y_kn, cum_kn)

    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    _, cum_cal = recalibrate_cumulative_platt(
        y_kn[cal_idx], cum_kn[cal_idx], cum_kn[eval_idx], load_thresholds()
    )
    scenarios["knhanes_recalibrated"] = (y_kn[eval_idx], cum_cal)

    rows = []
    for scenario, (y, cum) in scenarios.items():
        for cut in CUTS:
            j = cut - 1
            if j >= cum.shape[1]:
                continue
            y_bin = (y >= cut).astype(int)
            p = cum[:, j]
            for pt in thresholds_pt:
                nb = net_benefit(y_bin, p, float(pt))
                tn, ta = _treat_all_none(y_bin, float(pt))
                rows.append(
                    {
                        "scenario": scenario,
                        "binary_cut": f"stage_ge{cut}",
                        "threshold_prob": float(pt),
                        "net_benefit_model": nb,
                        "net_benefit_treat_none": tn,
                        "net_benefit_treat_all": ta,
                        "model": "xgboost_baseline_4class",
                    }
                )

    dca_df = pd.DataFrame(rows)
    dca_df.to_csv(NETBENEFIT_CSV, index=False)

    fig_paths = []
    for scenario in scenarios:
        for cut in CUTS:
            sub = dca_df[(dca_df["scenario"] == scenario) & (dca_df["binary_cut"] == f"stage_ge{cut}")]
            if sub.empty:
                continue
            fig_path = OUT_DCA / f"dca_{scenario}_ge{cut}.png"
            plt.figure(figsize=(7, 4))
            plt.plot(sub["threshold_prob"], sub["net_benefit_model"], label="Model")
            plt.plot(sub["threshold_prob"], sub["net_benefit_treat_all"], "--", label="Treat all")
            plt.axhline(0, color="gray", linestyle=":", label="Treat none")
            plt.xlabel("Threshold probability")
            plt.ylabel("Net benefit")
            plt.title(f"DCA — {scenario} (stage >= {cut})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path, dpi=120)
            plt.close()
            fig_paths.append(fig_path)

    touched = [NETBENEFIT_CSV] + fig_paths
    hb = {str(p): hash_file_before_write(p) for p in touched}
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = dca_df.groupby(["scenario", "binary_cut"])["net_benefit_model"].max().reset_index()
    summary.columns = ["scenario", "binary_cut", "max_net_benefit"]

    print_checkpoint(
        "v6.5",
        touched,
        hb,
        ha,
        summary.head(9),
        True,
        "DCA at cuts >=1, >=2, >=3 for NHANES internal + KNHANES strict/recalibrated",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
