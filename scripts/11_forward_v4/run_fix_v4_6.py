"""Fix v4.6 — decision curve analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v2"))

from albuminuria_v4 import (  # noqa: E402
    cohort_with_valid_indices,
    fit_model,
    isotonic_apply,
    isotonic_fit,
    knhanes_cal_eval_split,
    load_thresholds,
    load_v4_processed,
    platt_apply,
    platt_fit,
    predict_proba,
    valid_albuminuria_mask,
)
from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from features_v4 import load_feature_set_v4  # noqa: E402
from metrics_v2 import net_benefit, prevalence  # noqa: E402
from paths_v4 import LABEL_COL, OUT_DCA  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402

NETBENEFIT_CSV = OUT_DCA / "netbenefit.csv"


def _treat_all_none(y: np.ndarray, pt: float) -> tuple[float, float]:
    p = prevalence(y)
    ta = p - (1 - p) * (pt / (1 - pt)) if pt < 1 else np.nan
    return 0.0, ta


def main() -> int:
    print("Fix v4.6 — DECISION CURVE ANALYSIS")
    OUT_DCA.mkdir(parents=True, exist_ok=True)
    thresholds_pt = np.arange(0.05, 0.301, 0.01)

    nhanes, train_idx, test_idx = cohort_with_valid_indices("NHANES")
    kn_full = load_v4_processed("KNHANES").reset_index(drop=True)
    knhanes = kn_full.loc[valid_albuminuria_mask(kn_full)].reset_index(drop=True)
    features = load_feature_set_v4()
    model_kind = "xgboost"
    thr_model = load_thresholds()[model_kind]

    prep = FeaturePreparer(features).fit(nhanes.iloc[train_idx])
    model = fit_model(
        prep.transform(nhanes.iloc[train_idx]),
        nhanes.iloc[train_idx][LABEL_COL].astype(int).to_numpy(),
        model_kind,
    )

    scenarios = {}

    y_nh_te = nhanes.iloc[test_idx][LABEL_COL].astype(int).to_numpy()
    p_nh_te = predict_proba(model, prep.transform(nhanes.iloc[test_idx]))
    scenarios["nhanes_internal"] = (y_nh_te, p_nh_te)

    y_kn = knhanes[LABEL_COL].astype(int).to_numpy()
    p_kn = predict_proba(model, prep.transform(knhanes))
    scenarios["knhanes_strict"] = (y_kn, p_kn)

    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    platt = platt_fit(y_kn[cal_idx], p_kn[cal_idx])
    p_eval_platt = platt_apply(platt, p_kn[eval_idx])
    scenarios["knhanes_recalibrated_platt"] = (y_kn[eval_idx], p_eval_platt)

    rows = []
    for scenario, (y, p) in scenarios.items():
        for pt in thresholds_pt:
            nb = net_benefit(y, p, float(pt))
            tn, ta = _treat_all_none(y, float(pt))
            rows.append(
                {
                    "scenario": scenario,
                    "threshold_prob": float(pt),
                    "net_benefit_model": nb,
                    "net_benefit_treat_none": tn,
                    "net_benefit_treat_all": ta,
                    "model": model_kind,
                    "locked_f1_threshold": thr_model,
                }
            )

    dca_df = pd.DataFrame(rows)
    dca_df.to_csv(NETBENEFIT_CSV, index=False)

    fig_paths = []
    for scenario in scenarios:
        sub = dca_df[dca_df["scenario"] == scenario]
        fig_path = OUT_DCA / f"dca_{scenario}.png"
        plt.figure(figsize=(7, 4))
        plt.plot(sub["threshold_prob"], sub["net_benefit_model"], label="Model")
        plt.plot(sub["threshold_prob"], sub["net_benefit_treat_all"], "--", label="Treat all")
        plt.axhline(0, color="gray", linestyle=":", label="Treat none")
        plt.xlabel("Threshold probability")
        plt.ylabel("Net benefit")
        plt.title(f"DCA — {scenario}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path, dpi=120)
        plt.close()
        fig_paths.append(fig_path)

    touched = [NETBENEFIT_CSV] + fig_paths
    hb = {str(p): hash_file_before_write(p) for p in touched}
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = dca_df.groupby("scenario")["net_benefit_model"].max().reset_index()
    summary.columns = ["scenario", "max_net_benefit"]

    print_checkpoint(
        "v4.6",
        touched,
        hb,
        ha,
        summary,
        True,
        "DCA net benefit 0.05–0.30 for 3 scenarios",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
