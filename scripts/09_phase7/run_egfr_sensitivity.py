"""Phase 7: multi-equation eGFR sensitivity (CKD-EPI 2021 primary; 2009 + MDRD).

Re-derives KDIGO category and CKM stage under alternate eGFR equations, then
refits primary unweighted logistic regression on the same Phase 4 splits.

Outputs under outputs/phase7/ only.

Run:
    python scripts/09_phase7/run_egfr_sensitivity.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase7"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import load_seeds, point_metrics
from derived_variables import ckd_epi_2009_egfr, kdigo_category, mdrd_egfr
from phase4_runner import _prep_xy, load_primary_split_indices
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG
from stage_diagnostics import restage

warnings.filterwarnings("ignore")


def _black_flag(df: pd.DataFrame) -> pd.Series:
    if "ridreth3" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["ridreth3"].fillna(-1).astype(float) == 4.0


def _vectorized_egfr(df: pd.DataFrame, equation: str) -> pd.Series:
    black = _black_flag(df)
    out = []
    for idx, r in df.iterrows():
        scr, age, sex = r["serum_creatinine"], r["age"], r["sex"]
        b = bool(black.loc[idx])
        if equation == "ckd_epi_2009":
            out.append(ckd_epi_2009_egfr(scr, age, sex, black=b))
        else:
            out.append(mdrd_egfr(scr, age, sex, black=b))
    return pd.Series(out, index=df.index, dtype=float)


def _apply_egfr_and_restage(df: pd.DataFrame, egfr_series: pd.Series) -> pd.DataFrame:
    work = df.copy()
    work["egfr_ckd_epi_2021"] = egfr_series
    work["kdigo_category"] = [
        kdigo_category(e, u) for e, u in zip(work["egfr_ckd_epi_2021"], work["uacr"])
    ]
    work["ckm_stage"] = restage(work)
    return work


def _stage_prevalence(df: pd.DataFrame) -> dict[int, float]:
    vc = df["ckm_stage"].value_counts(normalize=True).sort_index()
    return {int(k): float(v * 100) for k, v in vc.items()}


def _fit_logreg_auroc(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    C: float,
    seed: int,
) -> tuple[float, dict[str, float]]:
    X_train_df, y_train, imputer = _prep_xy(df, train_idx)
    X_test_df, y_test, _ = _prep_xy(df, test_idx, imputer)
    lr = LogisticRegression(
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=5000,
        class_weight="balanced",
        random_state=seed,
    )
    lr.fit(X_train_df.to_numpy(float), y_train)
    p = lr.predict_proba(X_test_df.to_numpy(float))[:, 1]
    pm = point_metrics(y_test, p)
    return float(roc_auc_score(y_test, p)), pm


def run_cohort(cfg, seeds: dict) -> list[dict]:
    df_base = pd.read_parquet(cfg.data_path)
    train_idx, test_idx = load_primary_split_indices(cfg, df_base)
    hp = json.loads(
        pd.read_csv(cfg.hp_path)
        .query("model == 'logistic_regression' and weight_spec == 'unweighted'")
        .iloc[0]["best_params_json"]
    )
    C = hp["C"]

    scenarios = [
        ("ckd_epi_2021", df_base.copy()),
        (
            "ckd_epi_2009",
            _apply_egfr_and_restage(df_base, _vectorized_egfr(df_base, "ckd_epi_2009")),
        ),
        ("mdrd", _apply_egfr_and_restage(df_base, _vectorized_egfr(df_base, "mdrd"))),
    ]

    rows: list[dict] = []
    for eq_id, df in scenarios:
        prev = _stage_prevalence(df)
        auroc, pm = _fit_logreg_auroc(df, train_idx, test_idx, C, seeds["cv_fold_seed"])
        adv_prev = float((df["ckm_stage"].isin([3, 4])).mean() * 100)
        rows.append(
            {
                "dataset": cfg.name,
                "egfr_equation": eq_id,
                "advanced_ckm_prevalence_pct": adv_prev,
                "auroc": auroc,
                "auprc": pm["auprc"],
                "brier": pm["brier"],
                "stage0_pct": prev.get(0, np.nan),
                "stage1_pct": prev.get(1, np.nan),
                "stage2_pct": prev.get(2, np.nan),
                "stage3_pct": prev.get(3, np.nan),
                "stage4_pct": prev.get(4, np.nan),
            }
        )

    primary = rows[0]
    for r in rows:
        r["delta_auroc_vs_2021"] = r["auroc"] - primary["auroc"]
        r["delta_advanced_ckm_prev_pct"] = (
            r["advanced_ckm_prevalence_pct"] - primary["advanced_ckm_prevalence_pct"]
        )
    return rows


def write_report(all_rows: pd.DataFrame) -> None:
    lines = [
        "# Phase 7 eGFR Equation Sensitivity Report",
        "",
        "Primary CKM staging uses **CKD-EPI 2021** (race-free). Sensitivity:",
        "**CKD-EPI 2009** (NHB multiplier when NHANES `ridreth3 == 4`; none on KNHANES)",
        "and **4-variable MDRD** (IDMS coefficients).",
        "",
        "KDIGO category and CKM stage were re-derived per equation; primary unweighted",
        "logistic regression was refit on unchanged Phase 4 splits.",
        "",
    ]
    for ds in all_rows["dataset"].unique():
        sub = all_rows[all_rows["dataset"] == ds]
        lines.append(f"## {ds}")
        for _, r in sub.iterrows():
            lines.append(
                f"- **{r['egfr_equation']}:** AUROC {r['auroc']:.3f} "
                f"(Δ vs 2021 {r['delta_auroc_vs_2021']:+.3f}); "
                f"advanced CKM {r['advanced_ckm_prevalence_pct']:.1f}% "
                f"(Δ {r['delta_advanced_ckm_prev_pct']:+.2f} pp)."
            )
        lines.append(
            f"- Max |ΔAUROC|: **{sub['delta_auroc_vs_2021'].abs().max():.3f}**."
        )
        lines.append("")
    (OUT / "PHASE7_EGFR_SENSITIVITY_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    all_rows: list[dict] = []
    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        print(f"Phase 7: {cfg.name}...")
        all_rows.extend(run_cohort(cfg, seeds))
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "egfr_equation_sensitivity.csv", index=False)
    write_report(df)
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
