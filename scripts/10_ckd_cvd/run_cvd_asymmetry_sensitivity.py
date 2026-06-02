"""CVD outcome-definition asymmetry sensitivity + calibration solver check."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import load_seeds
from design_bootstrap import CONFIG_BY_PREFIX
from metrics_utils import _calibration_stats_w
from outcome_definitions import construct_outcomes
from phase4_runner import _weights, load_primary_split_indices
from run_ckd_cvd_transport import SCENARIOS, fit_transport_probs
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

TABLE4 = ROOT / "manuscript" / "tables" / "table4_transport.csv"
PRIMARY = ROOT / "outputs" / "ckd_cvd" / "manuscript_primary_cis.csv"


def _cvd_3only(df: pd.DataFrame) -> pd.Series:
    cols = ["self_reported_mi", "self_reported_angina", "self_reported_stroke"]
    out = pd.Series(False, index=df.index)
    for c in cols:
        out = out | df[c].fillna(0).astype(bool)
    return out.astype(int)


def _cvd_5(df: pd.DataFrame) -> pd.Series:
    cols = [
        "self_reported_mi",
        "self_reported_angina",
        "self_reported_stroke",
        "self_reported_chd",
        "self_reported_hf",
    ]
    out = pd.Series(False, index=df.index)
    for c in cols:
        if c in df.columns:
            out = out | df[c].fillna(0).astype(bool)
    return out.astype(int)


def _calibration_solver(
    y: np.ndarray,
    p: np.ndarray,
    sw: np.ndarray | None,
    solver: str,
) -> tuple[float, float]:
    eps = 1e-6
    prob = np.clip(p, eps, 1 - eps)
    logit_p = np.log(prob / (1 - prob)).reshape(-1, 1)
    y_f = y.astype(float)
    if len(np.unique(y_f)) < 2:
        return np.nan, np.nan
    kw = {"C": 1e10, "solver": solver, "max_iter": 1000 if solver == "lbfgs" else 200}
    if solver == "lbfgs":
        kw["tol"] = 1e-6
    else:
        kw["tol"] = 1e-4
    lr = LogisticRegression(**kw)
    lr.fit(logit_p, y_f, sample_weight=sw)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def _prevalence(y: np.ndarray, sw: np.ndarray | None) -> dict:
    if sw is None:
        return {"unweighted_pct": 100 * float(np.mean(y)), "weighted_pct": np.nan}
    return {
        "unweighted_pct": 100 * float(np.mean(y)),
        "weighted_pct": 100 * float(np.average(y, weights=sw)),
    }


def cvd_asymmetry_rows() -> list[dict]:
    rows: list[dict] = []
    seeds = load_seeds()["phase4"]

    for label, cfg in [("nhanes", NHANES_CONFIG), ("knhanes", KNHANES_CONFIG)]:
        df = pd.read_parquet(cfg.data_path)
        _, test_idx = load_primary_split_indices(cfg, df)
        sw = _weights(cfg, df, test_idx, weighted=True)
        te = df.iloc[test_idx]
        y3 = _cvd_3only(te).to_numpy(dtype=int)
        pred = pd.read_csv(
            OUT / "predictions" / f"{cfg.output_prefix}_cvd_logistic_regression.csv"
        )
        te_pred = pred[pred.split == "test"]
        p = te_pred.predicted_probability.to_numpy(dtype=float)

        if label == "nhanes":
            y5 = _cvd_5(te).to_numpy(dtype=int)
            for defn, y in [("cvd_5conditions", y5), ("cvd_3conditions_MI_angina_stroke", y3)]:
                prev = _prevalence(y, sw)
                rows.append(
                    {
                        "analysis": "internal_test",
                        "cohort": label,
                        "outcome_definition": defn,
                        "n_test": len(y),
                        "n_events": int(y.sum()),
                        "prevalence_unweighted_pct": prev["unweighted_pct"],
                        "prevalence_weighted_pct": prev["weighted_pct"],
                        "lr_auroc_existing_preds": float(roc_auc_score(y, p)),
                        "notes": "Same NHANES CVD LR predictions; outcome label only changes",
                    }
                )
        else:
            prev = _prevalence(y3, sw)
            rows.append(
                {
                    "analysis": "internal_test",
                    "cohort": label,
                    "outcome_definition": "cvd_3conditions_MI_angina_stroke",
                    "n_test": len(y3),
                    "n_events": int(y3.sum()),
                    "prevalence_unweighted_pct": prev["unweighted_pct"],
                    "prevalence_weighted_pct": prev["weighted_pct"],
                    "lr_auroc_existing_preds": float(roc_auc_score(y3, p)),
                    "notes": "KNHANES primary CVD definition (3 conditions)",
                }
            )

    # Transport: NHANES-trained model on KNHANES test with 3 vs 5 outcome on NHANES test
    tgt = KNHANES_CONFIG
    src = NHANES_CONFIG
    tgt_df = pd.read_parquet(tgt.data_path)
    src_df = pd.read_parquet(src.data_path)
    _, tgt_te = load_primary_split_indices(tgt, tgt_df)
    sw_k = _weights(tgt, tgt_df, tgt_te, weighted=True)
    y_tr, p_tr, y_te_full, p_te = fit_transport_probs(
        src, tgt, "cvd", weighted=False, seed=seeds["torch_seed"]
    )
    y_te_3 = _cvd_3only(tgt_df.iloc[tgt_te]).to_numpy(dtype=int)
    rows.append(
        {
            "analysis": "transport_nhanes_to_knhanes",
            "cohort": "knhanes_test",
            "outcome_definition": "cvd_3conditions_MI_angina_stroke",
            "n_test": len(y_te_3),
            "n_events": int(y_te_3.sum()),
            "prevalence_unweighted_pct": _prevalence(y_te_3, sw_k)["unweighted_pct"],
            "prevalence_weighted_pct": _prevalence(y_te_3, sw_k)["weighted_pct"],
            "lr_auroc_existing_preds": float(roc_auc_score(y_te_3, p_te)),
            "notes": "NHANES-trained LR; KNHANES test; 3-condition outcome",
        }
    )
    rows.append(
        {
            "analysis": "transport_nhanes_to_knhanes",
            "cohort": "knhanes_test",
            "outcome_definition": "cvd_5conditions_if_applied",
            "n_test": len(y_te_full),
            "n_events": int(y_te_full.sum()),
            "prevalence_unweighted_pct": _prevalence(y_te_full, sw_k)["unweighted_pct"],
            "prevalence_weighted_pct": _prevalence(y_te_full, sw_k)["weighted_pct"],
            "lr_auroc_existing_preds": float(roc_auc_score(y_te_full, p_te)),
            "notes": "Same preds; KNHANES has no CHD/HF so equals 3-condition",
        }
    )

    src_te = src_df.iloc[load_primary_split_indices(src, src_df)[1]]
    sw_n = _weights(src, src_df, load_primary_split_indices(src, src_df)[1], weighted=True)
    _, _, y_n_te, p_n = fit_transport_probs(
        KNHANES_CONFIG, NHANES_CONFIG, "cvd", weighted=False, seed=seeds["torch_seed"]
    )
    y_n_3 = _cvd_3only(src_te).to_numpy(dtype=int)
    y_n_5 = _cvd_5(src_te).to_numpy(dtype=int)
    for defn, y in [("cvd_5conditions", y_n_5), ("cvd_3conditions_MI_angina_stroke", y_n_3)]:
        prev = _prevalence(y, sw_n)
        rows.append(
            {
                "analysis": "transport_knhanes_to_nhanes",
                "cohort": "nhanes_test",
                "outcome_definition": defn,
                "n_test": len(y),
                "n_events": int(y.sum()),
                "prevalence_unweighted_pct": prev["unweighted_pct"],
                "prevalence_weighted_pct": prev["weighted_pct"],
                "lr_auroc_existing_preds": float(roc_auc_score(y, p_n)),
                "notes": "KNHANES-trained LR; NHANES test",
            }
        )

    return rows


def calibration_solver_audit() -> pd.DataFrame:
    seeds = load_seeds()["phase4"]
    rows: list[dict] = []

    for scenario, src_cfg, tgt_cfg in SCENARIOS:
        tgt_df = pd.read_parquet(tgt_cfg.data_path)
        _, tgt_te = load_primary_split_indices(tgt_cfg, tgt_df)
        sw = _weights(tgt_cfg, tgt_df, tgt_te, weighted=True)
        for outcome in ["ckd_lab", "cvd", "stage4_ckm"]:
            _, _, y_te, p_te = fit_transport_probs(
                src_cfg, tgt_cfg, outcome, weighted=False, seed=seeds["torch_seed"]
            )
            icpt_lib, slope_lib = _calibration_solver(y_te, p_te, sw, "liblinear")
            icpt_lbf, slope_lbf = _calibration_solver(y_te, p_te, sw, "lbfgs")
            icpt_cur, slope_cur = _calibration_stats_w(y_te, p_te, sw)
            icpt_boot = slope_boot = np.nan
            if PRIMARY.exists() and scenario.endswith("_internal"):
                prim = pd.read_csv(PRIMARY)
                for metric, var in [
                    ("calibration_intercept", "icpt_boot"),
                    ("calibration_slope", "slope_boot"),
                ]:
                    subp = prim[
                        (prim.cohort == src_cfg.output_prefix)
                        & (prim.outcome == outcome)
                        & (prim.metric == metric)
                    ]
                    if len(subp):
                        if metric == "calibration_intercept":
                            icpt_boot = float(subp.iloc[0]["point_estimate"])
                        else:
                            slope_boot = float(subp.iloc[0]["point_estimate"])

            t4_icpt = t4_slope = np.nan
            if TABLE4.exists():
                t4df = pd.read_csv(TABLE4)
                sub = t4df[
                    (t4df.scenario == scenario)
                    & (t4df.outcome == outcome)
                    & (t4df.metric.isin(["calibration_intercept", "calibration_slope"]))
                ]
                for _, r in sub.iterrows():
                    if r["metric"] == "calibration_intercept":
                        t4_icpt = float(r["point_estimate"])
                    else:
                        t4_slope = float(r["point_estimate"])

            for metric, lib, lbf, cur, boot, t4 in [
                ("calibration_intercept", icpt_lib, icpt_lbf, icpt_cur, icpt_boot, t4_icpt),
                ("calibration_slope", slope_lib, slope_lbf, slope_cur, slope_boot, t4_slope),
            ]:
                rows.append(
                    {
                        "scenario": scenario,
                        "outcome": outcome,
                        "metric": metric,
                        "liblinear": lib,
                        "lbfgs": lbf,
                        "metrics_utils_current": cur,
                        "bootstrap_median_naive_weighted": boot,
                        "table4_stored": t4,
                        "delta_lbfgs_minus_liblinear": lbf - lib,
                        "table4_matches_liblinear": abs(t4 - lib) < 1e-4 if pd.notna(t4) else None,
                        "table4_matches_lbfgs": abs(t4 - lbf) < 1e-4 if pd.notna(t4) else None,
                        "table4_matches_bootstrap_median": abs(t4 - boot) < 0.01 if pd.notna(t4) and pd.notna(boot) else None,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    cvd_rows = cvd_asymmetry_rows()
    cvd_path = OUT / "cvd_asymmetry_sensitivity.csv"
    pd.DataFrame(cvd_rows).to_csv(cvd_path, index=False)
    print(f"Wrote {cvd_path}")
    print(pd.DataFrame(cvd_rows).to_string(index=False))

    cal = calibration_solver_audit()
    cal_path = OUT / "calibration_solver_fix_audit.csv"
    cal.to_csv(cal_path, index=False)
    print(f"\nWrote {cal_path}")

    # Summary
    n_match_lib = cal["table4_matches_liblinear"].sum()
    n_match_lbf = cal["table4_matches_lbfgs"].sum()
    max_icpt_delta = cal.loc[cal.metric == "calibration_intercept", "delta_lbfgs_minus_liblinear"].abs().max()
    max_slope_delta = cal.loc[cal.metric == "calibration_slope", "delta_lbfgs_minus_liblinear"].abs().max()
    print(f"\nCalibration audit: Table4 matches liblinear={n_match_lib}/18, lbfgs={n_match_lbf}/18")
    print(f"Max |intercept delta| liblinear vs lbfgs: {max_icpt_delta:.6f}")
    print(f"Max |slope delta| liblinear vs lbfgs: {max_slope_delta:.6f}")
    print(
        "\nNote: metrics_utils._calibration_stats_w still uses liblinear; "
        "common.calibration_stats uses lbfgs. Manuscript Table 4 uses metrics_utils."
    )


if __name__ == "__main__":
    main()
