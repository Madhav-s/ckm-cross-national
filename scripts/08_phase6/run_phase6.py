"""Phase 6: cross-national calibration + Stage 2 secondary outcome.

Uses Phase 4 splits and primary logistic regression (NHANES anchor).
Outputs under outputs/phase6/ only (does not modify Phase 4 reports).

Run:
    python scripts/08_phase6/run_phase6.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase6"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

from common import (
    SET_B_FEATURES,
    advanced_ckm_outcome,
    bootstrap_metric_cis,
    calibration_stats,
    load_seeds,
    make_calibration_deciles,
    platt_apply,
    platt_fit,
)
from phase4_runner import (
    N_BOOT,
    _prep_xy,
    load_primary_split_indices,
)
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

warnings.filterwarnings("ignore")


def stage2_outcome(df: pd.DataFrame) -> np.ndarray:
    if "ckm_stage" not in df.columns:
        raise KeyError("'ckm_stage' column not found; cannot derive Stage 2 outcome")
    result = (df["ckm_stage"] == 2).astype(int).to_numpy()
    if result.sum() == 0:
        raise ValueError("No Stage 2 cases found in the dataset; Stage 2 outcome analysis is not feasible")
    return result


def fit_logreg_predict(
    source_df: pd.DataFrame,
    source_train_idx: np.ndarray,
    target_df: pd.DataFrame,
    target_test_idx: np.ndarray,
    y_train: np.ndarray,
    *,
    C: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    X_train_df, _, imputer = _prep_xy(source_df, source_train_idx)
    X_test_df, y_test, _ = _prep_xy(target_df, target_test_idx, imputer)
    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)
    lr = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=5000,
        class_weight="balanced",
        random_state=seed,
    )
    lr.fit(X_train, y_train)
    return y_test, lr.predict_proba(X_test)[:, 1]


def save_calibration_figure(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    path: Path,
) -> None:
    dec = make_calibration_deciles(y_true, y_prob)
    icpt, slope = calibration_stats(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    ax.plot(dec["mean_pred"], dec["obs_rate"], "o-", label="Observed")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title(f"{title}\nintercept={icpt:.2f}, slope={slope:.2f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_cross_national_calibration(seeds: dict) -> pd.DataFrame:
    """NHANES-trained logreg: calibration on NHANES test vs KNHANES test."""
    hp = json.loads(
        pd.read_csv(NHANES_CONFIG.hp_path)
        .query("model == 'logistic_regression' and weight_spec == 'unweighted'")
        .iloc[0]["best_params_json"]
    )
    C = hp["C"]
    nhanes = pd.read_parquet(NHANES_CONFIG.data_path)
    knhanes = pd.read_parquet(KNHANES_CONFIG.data_path)
    nh_tr, nh_te = load_primary_split_indices(NHANES_CONFIG, nhanes)
    kn_tr, kn_te = load_primary_split_indices(KNHANES_CONFIG, knhanes)
    y_adv_nh = advanced_ckm_outcome(nhanes.iloc[nh_tr])

    rows = []
    plots_dir = OUT / "calibration_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for label, target_df, test_idx, y_fn in [
        ("nhanes_internal", nhanes, nh_te, advanced_ckm_outcome),
        ("knhanes_transport", knhanes, kn_te, advanced_ckm_outcome),
    ]:
        y_test, p = fit_logreg_predict(
            nhanes,
            nh_tr,
            target_df,
            test_idx,
            y_adv_nh.to_numpy(),
            C=C,
            seed=seeds["cv_fold_seed"],
        )
        icpt, slope = calibration_stats(y_test, p)
        cis = bootstrap_metric_cis(
            y_test, p, n_boot=N_BOOT, seed=seeds["bootstrap_seed"]
        )
        for metric, (point, lo, hi) in cis.items():
            rows.append(
                {
                    "analysis": "cross_national_calibration",
                    "scenario": label,
                    "outcome": "advanced_ckm",
                    "metric": metric,
                    "point_estimate": point,
                    "ci_lower": lo,
                    "ci_upper": hi,
                    "calibration_intercept": icpt,
                    "calibration_slope": slope,
                }
            )
        save_calibration_figure(
            y_test,
            p,
            f"NHANES logreg -> {label}",
            plots_dir / f"logreg_{label}.png",
        )

        # Platt recalibration on KNHANES train, applied to KNHANES test (target only)
        if label == "knhanes_transport":
            y_kn_tr = advanced_ckm_outcome(knhanes.iloc[kn_tr]).to_numpy()
            _, p_kn_tr = fit_logreg_predict(
                nhanes, nh_tr, knhanes, kn_tr, y_adv_nh.to_numpy(), C=C, seed=seeds["cv_fold_seed"]
            )
            platt = platt_fit(y_kn_tr, p_kn_tr)
            p_platt = platt_apply(platt, p)
            icpt2, slope2 = calibration_stats(y_test, p_platt)
            cis2 = bootstrap_metric_cis(
                y_test, p_platt, n_boot=N_BOOT, seed=seeds["bootstrap_seed"] + 1
            )
            for metric, (point, lo, hi) in cis2.items():
                rows.append(
                    {
                        "analysis": "cross_national_calibration",
                        "scenario": "knhanes_transport_platt_on_knhanes_train",
                        "outcome": "advanced_ckm",
                        "metric": metric,
                        "point_estimate": point,
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "calibration_intercept": icpt2,
                        "calibration_slope": slope2,
                    }
                )
            save_calibration_figure(
                y_test,
                p_platt,
                "NHANES logreg -> KNHANES (Platt on KNHANES train)",
                plots_dir / "logreg_knhanes_transport_platt.png",
            )

    return pd.DataFrame(rows)


def run_stage2_secondary(seeds: dict) -> pd.DataFrame:
    """Stage 2 vs all other stages; local internal validation per cohort."""
    rows = []
    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        df = pd.read_parquet(cfg.data_path)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        y_train = stage2_outcome(df.iloc[train_idx])
        y_test = stage2_outcome(df.iloc[test_idx])
        if y_train.sum() == 0 or y_test.sum() == 0:
            raise ValueError(f"{cfg.name}: empty Stage 2 class in split")

        hp = json.loads(
            pd.read_csv(cfg.hp_path)
            .query("model == 'logistic_regression' and weight_spec == 'unweighted'")
            .iloc[0]["best_params_json"]
        )
        X_train_df, _, imputer = _prep_xy(df, train_idx)
        X_test_df, _, _ = _prep_xy(df, test_idx, imputer)
        lr = LogisticRegression(
            penalty="l2",
            C=hp["C"],
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=seeds["cv_fold_seed"],
        )
        lr.fit(X_train_df.to_numpy(dtype=float), y_train)
        p = lr.predict_proba(X_test_df.to_numpy(dtype=float))[:, 1]
        cis = bootstrap_metric_cis(
            y_test, p, n_boot=N_BOOT, seed=seeds["bootstrap_seed"]
        )
        for metric, (point, lo, hi) in cis.items():
            rows.append(
                {
                    "analysis": "stage2_secondary_outcome",
                    "scenario": f"{cfg.output_prefix}_internal",
                    "outcome": "ckm_stage2_vs_other",
                    "metric": metric,
                    "point_estimate": point,
                    "ci_lower": lo,
                    "ci_upper": hi,
                    "n_train_stage2": int(y_train.sum()),
                    "n_test_stage2": int(y_test.sum()),
                }
            )
    return pd.DataFrame(rows)


def write_report(cal_df: pd.DataFrame, stage2_df: pd.DataFrame) -> None:
    def _auroc(df: pd.DataFrame, scen: str) -> float:
        r = df[(df["scenario"] == scen) & (df["metric"] == "auroc")]
        return float(r.iloc[0]["point_estimate"])

    lines = [
        "# Phase 6 report",
        "",
        "## Cross-national calibration (NHANES-trained logistic regression)",
        "",
        "Advanced CKM outcome (Stage 3/4 vs 0/1/2). Imputation fit on NHANES train only.",
        "",
        "| Scenario | AUROC | Calibration intercept | Calibration slope |",
        "| --- | ---: | ---: | ---: |",
    ]
    for scen in cal_df["scenario"].unique():
        sub = cal_df[(cal_df["scenario"] == scen) & (cal_df["metric"] == "auroc")].iloc[0]
        lines.append(
            f"| {scen} | {sub['point_estimate']:.3f} | "
            f"{sub['calibration_intercept']:.3f} | {sub['calibration_slope']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Calibration plots: `outputs/phase6/calibration_plots/`.",
            "",
            "## Stage 2 secondary outcome (Stage 2 vs all other stages)",
            "",
            "| Cohort | AUROC | 95% CI | Test N (Stage 2) |",
            "| --- | ---: | --- | ---: |",
        ]
    )
    for _, r in stage2_df[stage2_df["metric"] == "auroc"].iterrows():
        lines.append(
            f"| {r['scenario']} | {r['point_estimate']:.3f} | "
            f"({r['ci_lower']:.3f}, {r['ci_upper']:.3f}) | {int(r['n_test_stage2'])} |"
        )
    lines.append("")
    (OUT / "PHASE6_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seeds = load_seeds()["phase4"]
    print("Phase 6: cross-national calibration...", flush=True)
    cal_df = run_cross_national_calibration(seeds)
    cal_df.to_csv(OUT / "cross_national_calibration_metrics.csv", index=False)
    print("Phase 6: Stage 2 secondary outcome...", flush=True)
    stage2_df = run_stage2_secondary(seeds)
    stage2_df.to_csv(OUT / "stage2_secondary_outcome_metrics.csv", index=False)
    write_report(cal_df, stage2_df)
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} min")
    print(f"Report: {OUT / 'PHASE6_REPORT.md'}")


if __name__ == "__main__":
    main()
