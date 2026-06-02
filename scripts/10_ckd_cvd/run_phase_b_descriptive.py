"""Phase B: outcome construction, descriptives, feasibility gate.

Run:
    python scripts/10_ckd_cvd/run_phase_b_descriptive.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd" / "descriptive"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd

from feature_sets import feature_list_for_outcome
from outcome_definitions import (
    construct_outcomes,
    outcome_crosswalk,
    outcome_missingness,
    uacr_availability,
    verify_egfr,
    verify_stage4_prevalence,
)
from phase4_runner import _weights, load_primary_split_indices
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

FEASIBILITY_MIN_TEST = 150
EXPLORATORY_MAX_TEST = 200


def weighted_prev(y: pd.Series, w: pd.Series) -> float:
    m = y.notna() & w.notna()
    if not m.any():
        return np.nan
    return float((y[m] * w[m]).sum() / w[m].sum() * 100)


def prevalence_table(df: pd.DataFrame, outcomes: pd.DataFrame, cfg, cohort: str) -> pd.DataFrame:
    w = df[cfg.weight_col]
    rows = []
    for col in outcomes.columns:
        if outcomes[col].isna().all():
            continue
        rows.append(
            {
                "cohort": cohort,
                "outcome": col,
                "n": len(df),
                "unweighted_prev_pct": outcomes[col].mean(skipna=True) * 100,
                "weighted_prev_pct": weighted_prev(outcomes[col], w),
            }
        )
    return pd.DataFrame(rows)


def crosstab_ckd_cvd(outcomes: pd.DataFrame, cohort: str) -> pd.DataFrame:
    ckd = outcomes["ckd_lab"].fillna(0).astype(int)
    cvd = outcomes["cvd"].fillna(0).astype(int)
    rows = []
    for ck, cv, label in [
        (0, 0, "neither"),
        (1, 0, "ckd_only"),
        (0, 1, "cvd_only"),
        (1, 1, "both"),
    ]:
        n = int(((ckd == ck) & (cvd == cv)).sum())
        rows.append({"cohort": cohort, "category": label, "n": n, "pct": 100 * n / len(outcomes)})
    return pd.DataFrame(rows)


def stage4_alignment(outcomes: pd.DataFrame, cohort: str) -> pd.DataFrame:
    s4 = outcomes["stage4_ckm"] == 1
    sev = outcomes["ckd_severe"] == 1
    cvd = outcomes["cvd"] == 1
    union = sev | cvd
    rows = [
        {
            "cohort": cohort,
            "n_stage4": int(s4.sum()),
            "n_union_ckd_severe_cvd": int((s4 & union).sum()),
            "pct_stage4_in_union": 100 * (s4 & union).sum() / max(s4.sum(), 1),
            "n_stage4_outside_union": int((s4 & ~union).sum()),
        }
    ]
    return pd.DataFrame(rows)


def feasibility_check(outcomes: pd.DataFrame, train_idx, test_idx, cohort: str) -> dict:
    y = outcomes["stage4_ckm"]
    return {
        "cohort": cohort,
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "stage4_train": int(y.iloc[train_idx].sum()),
        "stage4_test": int(y.iloc[test_idx].sum()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_feas = []
    egfr_checks = []
    uacr_rows = []
    prev_rows = []
    crosstabs = []
    align_rows = []
    stage4_checks = []

    outcome_crosswalk("both").to_csv(OUT / "outcome_variable_crosswalk.csv", index=False)

    for cfg in (NHANES_CONFIG, KNHANES_CONFIG):
        df = pd.read_parquet(cfg.data_path)
        cohort = cfg.name
        outcomes = construct_outcomes(df, cohort=cohort)
        outcomes.to_parquet(OUT / f"outcomes_{cfg.output_prefix}.parquet")
        outcome_missingness(outcomes, cohort).to_csv(
            OUT / f"outcome_missingness_{cfg.output_prefix}.csv", index=False
        )

        egfr_checks.append(verify_egfr(df).assign(cohort=cohort))
        uacr_rows.append(uacr_availability(df, cohort=cohort))
        prev_rows.append(prevalence_table(df, outcomes, cfg, cohort))
        crosstabs.append(crosstab_ckd_cvd(outcomes, cohort))
        align_rows.append(stage4_alignment(outcomes, cohort))
        sw = _weights(cfg, df, np.arange(len(df)), weighted=True)
        stage4_checks.append(verify_stage4_prevalence(outcomes, cohort, sw))

        train_idx, test_idx = load_primary_split_indices(cfg, df)
        all_feas.append(feasibility_check(outcomes, train_idx, test_idx, cohort))

        # feature list sizes
        for ok in ["ckd_lab", "cvd", "stage4_ckm"]:
            feats = feature_list_for_outcome(ok)
            pd.DataFrame({"feature": feats}).to_csv(
                OUT / f"features_{ok}_{cfg.output_prefix}.csv", index=False
            )

    pd.concat(egfr_checks).to_csv(OUT / "egfr_spot_check.csv", index=False)
    pd.concat(uacr_rows, ignore_index=True).to_csv(OUT / "uacr_availability.csv", index=False)
    pd.concat(prev_rows).to_csv(OUT / "outcome_prevalence.csv", index=False)
    pd.concat(crosstabs).to_csv(OUT / "crosstab_ckd_cvd.csv", index=False)
    pd.concat(align_rows).to_csv(OUT / "stage4_alignment.csv", index=False)
    stage4_df = pd.DataFrame(stage4_checks)
    stage4_df.to_csv(OUT / "stage4_prevalence_check.csv", index=False)
    if not stage4_df["check_stage4_gt_cvd"].all():
        raise RuntimeError(
            "Stage 4 composite prevalence must exceed CVD prevalence; see stage4_prevalence_check.csv"
        )

    feas_df = pd.DataFrame(all_feas)
    feas_df.to_csv(OUT / "stage4_feasibility_counts.csv", index=False)

    # B.5 CKD-lab benchmark flags
    prev = pd.concat(prev_rows)
    flags = []
    for cohort in ("NHANES", "KNHANES"):
        sub = prev[(prev.cohort == cohort) & (prev.outcome == "ckd_lab")]
        if len(sub):
            flags.append(
                {
                    "cohort": cohort,
                    "ckd_lab_weighted_prev_pct": sub.iloc[0]["weighted_prev_pct"],
                    "note": "Compare to published ~5.5% dipstick / ~3.8% UACR benchmarks; single-timepoint KDIGO-lab definition expected higher",
                }
            )
    pd.DataFrame(flags).to_csv(OUT / "ckd_lab_prevalence_flags.csv", index=False)

    # B.4 gate
    gate_path = ROOT / "outputs" / "ckd_cvd" / "FEASIBILITY_GATE.json"
    proceed_f = True
    notes = []
    for _, r in feas_df.iterrows():
        if r["stage4_test"] < FEASIBILITY_MIN_TEST:
            proceed_f = False
            notes.append(f"{r['cohort']}: Stage4 test N={r['stage4_test']} < {FEASIBILITY_MIN_TEST}")
        elif r["stage4_test"] < EXPLORATORY_MAX_TEST:
            notes.append(f"{r['cohort']}: Stage4 test N={r['stage4_test']} — exploratory flag (150-200)")

    import json

    gate = {"proceed_phase_f": proceed_f, "notes": notes, "counts": all_feas}
    gate_path.write_text(json.dumps(gate, indent=2), encoding="utf-8")

    if not proceed_f:
        (ROOT / "outputs" / "ckd_cvd" / "FEASIBILITY_PAUSE.md").write_text(
            "# Feasibility pause\n\n"
            + "\n".join(f"- {n}" for n in notes)
            + "\n\nPhase F comparative analysis should not run until reviewed.\n",
            encoding="utf-8",
        )

    print(f"Phase B done -> {OUT}")
    print(f"Feasibility gate: proceed_phase_f={proceed_f}")


if __name__ == "__main__":
    main()
