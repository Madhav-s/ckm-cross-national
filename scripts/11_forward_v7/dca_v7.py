"""Decision-curve analysis for forward v7.4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v7"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v5"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))

from cardio_metabolic_v5 import (  # noqa: E402
    cohort_with_valid_indices,
    fit_xgb,
    platt_apply,
    platt_fit,
    predict_proba,
)
from features_v5 import load_feature_set_v5  # noqa: E402
from metrics_v2 import net_benefit, prevalence  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4,
    LABEL_4_ECG,
    cohort_indices,
    fit_ensemble,
    knhanes_cal_eval_split,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
    recalibrate_with_temperature_fallback,
)
from paths_v5 import LABEL_COL  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402

PT_GRID = np.arange(0.05, 0.26, 0.01)
ORDINAL_CUTS = (1, 2, 3)


def _treat_all_none(y: np.ndarray, pt: float) -> tuple[float, float]:
    p = prevalence(y)
    ta = p - (1 - p) * (pt / (1 - pt)) if pt < 1 else np.nan
    return 0.0, ta


def run_binary_dca(cohort: str, *, uacr_subset: bool = False) -> pd.DataFrame:
    from paths_v7 import V5_THRESHOLD_JSON

    cfg_thr = json.loads(V5_THRESHOLD_JSON.read_text(encoding="utf-8"))
    thr = cfg_thr.get("locked_oof_f1_threshold", cfg_thr.get("xgboost", 0.5))
    df, tr_idx, te_idx = cohort_with_valid_indices(cohort, uacr_subset=uacr_subset)
    feats = load_feature_set_v5()
    prep = FeaturePreparer(feats).fit(df.iloc[tr_idx])
    X_tr = prep.transform(df.iloc[tr_idx])
    X_te = prep.transform(df.iloc[te_idx])
    y_tr = df.iloc[tr_idx][LABEL_COL].astype(int).to_numpy()
    y_te = df.iloc[te_idx][LABEL_COL].astype(int).to_numpy()
    model = fit_xgb(X_tr, y_tr)
    p_te = predict_proba(model, X_te)

    scenario = f"{cohort.lower()}_binary_strict"
    rows = []
    for pt in PT_GRID:
        nb = net_benefit(y_te, p_te, float(pt))
        tn, ta = _treat_all_none(y_te, float(pt))
        rows.append(
            {
                "model_type": "binary_cardio_metabolic",
                "scenario": scenario,
                "cohort": cohort,
                "binary_cut": "cmd_positive",
                "threshold_prob": float(pt),
                "net_benefit_model": nb,
                "net_benefit_treat_none": tn,
                "net_benefit_treat_all": ta,
            }
        )

    if cohort.upper() == "KNHANES" and uacr_subset:
        y_kn = y_te
        cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
        cal = platt_fit(y_kn[cal_idx], p_te[cal_idx])
        p_recal = platt_apply(cal, p_te[eval_idx])
        y_ev = y_kn[eval_idx]
        for pt in PT_GRID:
            nb = net_benefit(y_ev, p_recal, float(pt))
            tn, ta = _treat_all_none(y_ev, float(pt))
            rows.append(
                {
                    "model_type": "binary_cardio_metabolic",
                    "scenario": "knhanes_binary_recalibrated",
                    "cohort": cohort,
                    "binary_cut": "cmd_positive",
                    "threshold_prob": float(pt),
                    "net_benefit_model": nb,
                    "net_benefit_treat_none": tn,
                    "net_benefit_treat_all": ta,
                }
            )
    return pd.DataFrame(rows)


def run_ordinal_dca() -> tuple[pd.DataFrame, list[Path]]:
    from paths_v7 import OUT_DCA, RECAL_CONFIG_V6_3

    cfg = load_tuned_config()
    thresholds = np.asarray(cfg["thresholds"], dtype=float)
    fig_dir = OUT_DCA / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES")
    tr_idx, te_idx_nh = cohort_indices("NHANES", nhanes)
    _, te_idx_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(
        nhanes, tr_idx, tune=False, alpha=cfg["alpha"], thresholds=thresholds, label_col=LABEL_4_ECG
    )
    _, cum_nh = predict_ensemble(art, nhanes, te_idx_nh)
    _, cum_kn = predict_ensemble(art, knhanes, te_idx_kn)
    y_nh = nhanes.iloc[te_idx_nh][LABEL_4_ECG].astype(int).to_numpy()
    y_kn = knhanes.iloc[te_idx_kn][LABEL_4].astype(int).to_numpy()

    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    force_temp = False
    if RECAL_CONFIG_V6_3.exists():
        rc = json.loads(RECAL_CONFIG_V6_3.read_text(encoding="utf-8"))
        force_temp = rc.get("recalibration_method") == "platt_temperature_rethreshold"
    _, cum_recal, _, _, _ = recalibrate_with_temperature_fallback(
        y_kn[cal_idx], cum_kn[cal_idx], cum_kn[eval_idx], thresholds, force_temperature=force_temp
    )

    scenarios = {
        "nhanes_ordinal_internal": (y_nh, cum_nh, te_idx_nh),
        "knhanes_ordinal_strict": (y_kn, cum_kn, te_idx_kn),
        "knhanes_ordinal_recalibrated": (y_kn[eval_idx], cum_recal, eval_idx),
    }

    rows = []
    fig_paths: list[Path] = []
    for scen_name, (y, cum, _) in scenarios.items():
        cohort = "NHANES" if "nhanes" in scen_name else "KNHANES"
        for cut in ORDINAL_CUTS:
            j = cut - 1
            y_bin = (y >= cut).astype(int)
            p = cum[:, j]
            for pt in PT_GRID:
                nb = net_benefit(y_bin, p, float(pt))
                tn, ta = _treat_all_none(y_bin, float(pt))
                rows.append(
                    {
                        "model_type": "ordinal_dichotomized",
                        "scenario": scen_name,
                        "cohort": cohort,
                        "binary_cut": f"stage_ge{cut}",
                        "threshold_prob": float(pt),
                        "net_benefit_model": nb,
                        "net_benefit_treat_none": tn,
                        "net_benefit_treat_all": ta,
                    }
                )
            fig_path = fig_dir / f"dca_ordinal_{scen_name}_ge{cut}.png"
            plt.figure(figsize=(7, 5))
            sub = [r for r in rows if r["scenario"] == scen_name and r["binary_cut"] == f"stage_ge{cut}"]
            pts = [r["threshold_prob"] for r in sub]
            plt.plot(pts, [r["net_benefit_model"] for r in sub], label="Model")
            plt.plot(pts, [r["net_benefit_treat_all"] for r in sub], "--", label="Treat all")
            plt.plot(pts, [r["net_benefit_treat_none"] for r in sub], ":", label="Treat none")
            plt.xlabel("Threshold probability")
            plt.ylabel("Net benefit")
            plt.title(f"DCA {scen_name} stage>={cut}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path, dpi=120)
            plt.close()
            fig_paths.append(fig_path)

    return pd.DataFrame(rows), fig_paths


def dca_summary_table(netbenefit_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model_type, scenario, binary_cut), grp in netbenefit_df.groupby(
        ["model_type", "scenario", "binary_cut"]
    ):
        idx = grp["net_benefit_model"].idxmax()
        peak = grp.loc[idx]
        rows.append(
            {
                "model_type": model_type,
                "scenario": scenario,
                "binary_cut": binary_cut,
                "peak_net_benefit": peak["net_benefit_model"],
                "peak_threshold_prob": peak["threshold_prob"],
                "n_thresholds": len(grp),
            }
        )
    return pd.DataFrame(rows)
