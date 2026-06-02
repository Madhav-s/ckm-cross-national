"""Fix v6.1.5 — sensitivity ablations and decision curve analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v2"))

from checkpoint_v6_1 import hash_file_before_write, print_checkpoint  # noqa: E402
from feature_set_v6_1 import (  # noqa: E402
    sensitivity_no_mets_derived,
    sensitivity_no_socioeconomic,
)
from metrics_v2 import net_benefit, prevalence  # noqa: E402
from ordinal_v6_1 import (  # noqa: E402
    cohort_indices,
    eval_ordinal_row,
    fit_ensemble,
    fit_tuned_xgb,
    knhanes_cal_eval_split,
    load_analytic,
    load_best_model_kind,
    load_tuned_config,
    predict_cumulative,
    predict_ensemble,
    recalibrate_cumulative_platt,
)
from paths_v6_1 import LABEL_4, OUT_DCA, OUT_SENSITIVITY  # noqa: E402

NO_METS_CSV = OUT_SENSITIVITY / "no_mets_derived.csv"
NO_SOCIO_CSV = OUT_SENSITIVITY / "no_socioeconomic.csv"
FASTING_CSV = OUT_SENSITIVITY / "fasting_complete.csv"
NETBENEFIT_CSV = OUT_DCA / "netbenefit.csv"
CUTS = (1, 2, 3)


def _eval_subset(df, train_idx, test_idx, features, label: str) -> dict:
    art = fit_tuned_xgb(df, train_idx, features=features, tune=False)
    pred, cum, _ = predict_cumulative(art, df, test_idx)
    y_te = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()
    row = eval_ordinal_row(y_te, pred, cum, cohort="NHANES", evaluation="internal", model_kind=f"sensitivity_{label}")
    row["ablation"] = label
    return row


def _treat_all_none(y: np.ndarray, pt: float) -> tuple[float, float]:
    p = prevalence(y)
    ta = p - (1 - p) * (pt / (1 - pt)) if pt < 1 else np.nan
    return 0.0, ta


def main() -> int:
    print("Fix v6.1.5 — SENSITIVITY + DCA")
    OUT_SENSITIVITY.mkdir(parents=True, exist_ok=True)
    OUT_DCA.mkdir(parents=True, exist_ok=True)

    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)

    sens_rows = [
        _eval_subset(df, train_idx, test_idx, sensitivity_no_mets_derived(), "no_mets_derived"),
        _eval_subset(df, train_idx, test_idx, sensitivity_no_socioeconomic(), "no_socioeconomic"),
    ]

    fasting_mask = df["mets_fasting_missing"] != 1
    df_fc = df.loc[fasting_mask].reset_index(drop=True)
    old_to_new = {int(old): new for new, old in enumerate(df.index[fasting_mask])}
    tr_fc = np.array([old_to_new[i] for i in train_idx if fasting_mask.iloc[i]], dtype=int)
    te_fc = np.array([old_to_new[i] for i in test_idx if fasting_mask.iloc[i]], dtype=int)
    if len(te_fc) >= 50 and len(tr_fc) >= 100:
        sens_rows.append(_eval_subset(df_fc, tr_fc, te_fc, None, "fasting_complete"))

    sens_df = pd.DataFrame(sens_rows)
    touched = [NO_METS_CSV, NO_SOCIO_CSV, FASTING_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    sens_df[sens_df["ablation"] == "no_mets_derived"].to_csv(NO_METS_CSV, index=False)
    sens_df[sens_df["ablation"] == "no_socioeconomic"].to_csv(NO_SOCIO_CSV, index=False)
    fc = sens_df[sens_df["ablation"] == "fasting_complete"]
    if len(fc):
        fc.to_csv(FASTING_CSV, index=False)
    else:
        pd.DataFrame([{"ablation": "fasting_complete", "note": "insufficient N after filter"}]).to_csv(
            FASTING_CSV, index=False
        )

    # DCA with best model
    model_kind = load_best_model_kind()
    cfg = load_tuned_config()
    thresholds = cfg["thresholds"]
    nhanes = df
    knhanes = load_analytic("KNHANES", uacr_subset=True)
    train_idx_nh, test_idx_nh = cohort_indices("NHANES", nhanes)
    _, test_idx_kn = cohort_indices("KNHANES", knhanes)

    if model_kind == "ensemble_xgb_lgb":
        art = fit_ensemble(nhanes, train_idx_nh)
        _, cum_nh = predict_ensemble(art, nhanes, test_idx_nh)
        _, cum_kn = predict_ensemble(art, knhanes, test_idx_kn)
    else:
        art = fit_tuned_xgb(nhanes, train_idx_nh, tune=False)
        _, cum_nh, _ = predict_cumulative(art, nhanes, test_idx_nh)
        _, cum_kn, _ = predict_cumulative(art, knhanes, test_idx_kn)

    y_nh = nhanes.iloc[test_idx_nh][LABEL_4].astype(int).to_numpy()
    y_kn = knhanes.iloc[test_idx_kn][LABEL_4].astype(int).to_numpy()
    scenarios = {
        "nhanes_internal": (y_nh, cum_nh),
        "knhanes_strict": (y_kn, cum_kn),
    }
    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    _, cum_cal = recalibrate_cumulative_platt(y_kn[cal_idx], cum_kn[cal_idx], cum_kn[eval_idx], thresholds)
    scenarios["knhanes_recalibrated"] = (y_kn[eval_idx], cum_cal)

    thresholds_pt = np.arange(0.05, 0.301, 0.01)
    dca_rows = []
    fig_paths = []
    for scenario, (y, cum) in scenarios.items():
        for cut in CUTS:
            j = cut - 1
            y_bin = (y >= cut).astype(int)
            p = cum[:, j]
            for pt in thresholds_pt:
                nb = net_benefit(y_bin, p, float(pt))
                tn, ta = _treat_all_none(y_bin, float(pt))
                dca_rows.append(
                    {
                        "scenario": scenario,
                        "binary_cut": f"stage_ge{cut}",
                        "threshold_prob": float(pt),
                        "net_benefit_model": nb,
                        "net_benefit_treat_none": tn,
                        "net_benefit_treat_all": ta,
                        "model": model_kind,
                    }
                )
            sub_pt = [r for r in dca_rows if r["scenario"] == scenario and r["binary_cut"] == f"stage_ge{cut}"]
            if sub_pt:
                sub = pd.DataFrame(sub_pt)
                fig_path = OUT_DCA / f"dca_{scenario}_ge{cut}.png"
                plt.figure(figsize=(7, 4))
                plt.plot(sub["threshold_prob"], sub["net_benefit_model"], label="Model")
                plt.plot(sub["threshold_prob"], sub["net_benefit_treat_all"], "--", label="Treat all")
                plt.axhline(0, color="gray", linestyle=":", label="Treat none")
                plt.xlabel("Threshold probability")
                plt.ylabel("Net benefit")
                plt.title(f"DCA v6.1 — {scenario} (stage >= {cut})")
                plt.legend()
                plt.tight_layout()
                plt.savefig(fig_path, dpi=120)
                plt.close()
                fig_paths.append(fig_path)

    dca_df = pd.DataFrame(dca_rows)
    dca_df.to_csv(NETBENEFIT_CSV, index=False)
    touched.append(NETBENEFIT_CSV)
    touched.extend(fig_paths)
    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = sens_df[["ablation", "qwk", "within_one_accuracy"]]
    print_checkpoint(
        "v6.1.5",
        touched,
        hb,
        ha,
        summary,
        True,
        "Sensitivity ablations + DCA at cuts >=1/>=2/>=3",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
