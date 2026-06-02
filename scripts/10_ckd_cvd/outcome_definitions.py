"""Outcome construction for CKD/CVD extension."""

from __future__ import annotations

import numpy as np
import pandas as pd

from derived_variables import ckd_epi_2021_egfr


OUTCOME_KEYS = [
    "ckd_lab",
    "lab_suggestive_ckd",
    "ckd_self_report",
    "ckd_severe",
    "cvd",
    "cvd_harmonized_3item",
    "cvd_med_augmented",
    "stage4_ckm",
    "stage4_ndumele",
    "advanced_ckm",
]

# Harmonized 3-item CVD for cross-national transport (MI | angina | stroke).
CVD_HARMONIZED_COLS = [
    "self_reported_mi",
    "self_reported_angina",
    "self_reported_stroke",
]


def _bool_or(series_list: list[pd.Series]) -> pd.Series:
    out = pd.Series(False, index=series_list[0].index)
    for s in series_list:
        out = out | s.fillna(0).astype(bool)
    return out.astype(int)


def construct_outcomes(df: pd.DataFrame, *, cohort: str) -> pd.DataFrame:
    """Return DataFrame of binary outcome columns aligned to df.index."""
    out = pd.DataFrame(index=df.index)

    egfr = pd.to_numeric(df["egfr_ckd_epi_2021"], errors="coerce")
    uacr = pd.to_numeric(df["uacr"], errors="coerce")
    out["ckd_lab"] = ((egfr < 60) | (uacr >= 30)).fillna(False).astype(int)
    # Alias — single-visit lab suggestive CKD (not KDIGO-persistent diagnosis).
    out["lab_suggestive_ckd"] = out["ckd_lab"]

    out["ckd_severe"] = (egfr < 30).fillna(False).astype(int)

    # CKD-self-report: not harmonized in processed parquets
    out["ckd_self_report"] = pd.Series(np.nan, index=df.index)

    # WARNING — outcome asymmetry between cohorts:
    # NHANES CVD = MI | angina | stroke | CHD | HF  (5 flags)
    # KNHANES CVD = MI | angina | stroke             (3 flags; CHD/HF not collected)
    # Cross-national CVD prevalence comparisons are NOT equivalent.
    # This asymmetry is documented in manuscript/limitations.md and outcome_crosswalk().
    cvd_cols = ["self_reported_mi", "self_reported_angina", "self_reported_stroke"]
    if cohort.upper() == "NHANES":
        cvd_cols += ["self_reported_chd", "self_reported_hf"]
    available = [c for c in cvd_cols if c in df.columns]
    out["cvd"] = _bool_or([df[c] for c in available])

    harm_avail = [c for c in CVD_HARMONIZED_COLS if c in df.columns]
    out["cvd_harmonized_3item"] = _bool_or([df[c] for c in harm_avail])

    med_cols = [c for c in ["on_antihypertensive", "on_lipid_lowering"] if c in df.columns]
    med_flag = _bool_or([df[c] for c in med_cols]) if med_cols else pd.Series(0, index=df.index)
    out["cvd_med_augmented"] = ((out["cvd"] == 1) | (med_flag == 1)).astype(int)

    # Stage 4 CKM (analysis outcome): clinical CVD OR severe CKD (eGFR < 30).
    # Ndumele ckm_stage==4 is CVD-only; kidney failure without CVD is staged as 3 there.
    out["stage4_ckm"] = ((out["cvd"] == 1) | (out["ckd_severe"] == 1)).astype(int)
    out["stage4_ndumele"] = (df["ckm_stage"] == 4).astype(int)
    out["stage4_ckm_ndumele"] = out["stage4_ndumele"]  # backward-compatible alias
    out["advanced_ckm"] = df["ckm_stage"].isin([3, 4]).astype(int)
    return out


def outcome_crosswalk(cohort: str) -> pd.DataFrame:
    rows = [
        {
            "outcome": "ckd_lab",
            "definition": "eGFR<60 OR UACR>=30 (single timepoint; not KDIGO-persistent)",
            "nhanes_vars": "egfr_ckd_epi_2021, uacr",
            "knhanes_vars": "egfr_ckd_epi_2021, uacr",
        },
        {
            "outcome": "lab_suggestive_ckd",
            "definition": "Alias of ckd_lab; UACR within-person CV ~30-49% at single visit",
            "nhanes_vars": "same as ckd_lab",
            "knhanes_vars": "same as ckd_lab",
        },
        {
            "outcome": "cvd_harmonized_3item",
            "definition": "MI | angina | stroke (3 items both cohorts)",
            "nhanes_vars": "MCQ160E/D/F",
            "knhanes_vars": "DI5/DI6/DI3",
        },
        {
            "outcome": "ckd_self_report",
            "definition": "Physician-diagnosed kidney disease",
            "nhanes_vars": "KIQ022 (not in processed parquet)",
            "knhanes_vars": "DN1_* (not harmonized)",
        },
        {
            "outcome": "ckd_severe",
            "definition": "eGFR<30; dialysis N/A KNHANES",
            "nhanes_vars": "egfr_ckd_epi_2021",
            "knhanes_vars": "egfr_ckd_epi_2021",
        },
        {
            "outcome": "cvd",
            "definition": "OR self-reported MI/angina/stroke/CHD/HF",
            "nhanes_vars": "5 self_report flags",
            "knhanes_vars": "MI, angina, stroke only",
        },
        {
            "outcome": "cvd_med_augmented",
            "definition": "CVD OR on_antihypertensive OR on_lipid_lowering",
            "nhanes_vars": "self-report + BPQ lipid/htn meds",
            "knhanes_vars": "self-report + DI1_2/DI2_2",
        },
        {
            "outcome": "stage4_ckm",
            "definition": "cvd OR egfr_ckd_epi_2021<30 (ckd_severe); supersedes Ndumele stage-4-only",
            "nhanes_vars": "self_report CVD flags + egfr_ckd_epi_2021",
            "knhanes_vars": "self_report CVD flags + egfr_ckd_epi_2021",
        },
        {
            "outcome": "stage4_ndumele",
            "definition": "ckm_stage==4 (Ndumele CVD-only stage 4)",
            "nhanes_vars": "ckm_stage",
            "knhanes_vars": "ckm_stage",
        },
    ]
    return pd.DataFrame(rows)


def leakage_audit_rows(feature_names: list[str]) -> list[dict]:
    """Flag definitional overlap between outcomes and candidate predictors."""
    kidney = {
        "serum_creatinine", "egfr_ckd_epi_2021", "urine_albumin",
        "urine_creatinine", "uacr", "bun", "bun_creatinine_ratio",
    }
    cvd_flags = {
        "self_reported_mi", "self_reported_angina", "self_reported_stroke",
        "self_reported_chd", "self_reported_hf",
    }
    outcomes = {
        "ckd_lab": kidney,
        "lab_suggestive_ckd": kidney,
        "ckd_severe": {"egfr_ckd_epi_2021"},
        "cvd": cvd_flags,
        "cvd_harmonized_3item": {
            "self_reported_mi", "self_reported_angina", "self_reported_stroke",
        },
        "stage4_ckm": kidney | cvd_flags,
        "stage4_ndumele": cvd_flags | {"ckm_stage"},
    }
    rows = []
    for outcome, overlap_set in outcomes.items():
        for feat in feature_names:
            rows.append(
                {
                    "outcome": outcome,
                    "feature": feat,
                    "definitional_overlap": feat in overlap_set,
                }
            )
    return rows


def verify_stage4_prevalence(outcomes: pd.DataFrame, cohort: str, weights: np.ndarray | None = None) -> dict:
    """Diagnostic: composite Stage 4 prevalence must exceed CVD alone."""
    cvd = outcomes["cvd"].astype(float)
    s4 = outcomes["stage4_ckm"].astype(float)
    sev = outcomes["ckd_severe"].astype(float)
    if weights is None:
        cvd_p, s4_p = float(cvd.mean()), float(s4.mean())
    else:
        w = np.asarray(weights, dtype=float)
        cvd_p = float(np.average(cvd, weights=w))
        s4_p = float(np.average(s4, weights=w))
    kidney_only = int(((sev == 1) & (cvd == 0)).sum())
    ok = s4_p > cvd_p
    return {
        "cohort": cohort,
        "cvd_prevalence_pct": 100 * cvd_p,
        "stage4_prevalence_pct": 100 * s4_p,
        "delta_stage4_minus_cvd_pp": 100 * (s4_p - cvd_p),
        "n_kidney_only_severe_no_cvd": kidney_only,
        "check_stage4_gt_cvd": ok,
    }


def verify_egfr(df: pd.DataFrame, *, n_spot: int = 200) -> pd.DataFrame:
    """Spot-check stored eGFR vs recomputed CKD-EPI 2021."""
    sub = df.dropna(subset=["serum_creatinine", "age", "sex"]).head(n_spot)
    recomputed = [
        ckd_epi_2021_egfr(r["serum_creatinine"], r["age"], r["sex"])
        for _, r in sub.iterrows()
    ]
    stored = sub["egfr_ckd_epi_2021"].to_numpy(dtype=float)
    diff = np.abs(np.array(recomputed) - stored)
    return pd.DataFrame(
        {
            "n_checked": len(sub),
            "max_abs_diff": float(np.nanmax(diff)),
            "mean_abs_diff": float(np.nanmean(diff)),
            "pct_within_0.01": float((diff <= 0.01).mean() * 100),
        },
        index=[0],
    )


def uacr_availability(df: pd.DataFrame, *, cohort: str) -> pd.DataFrame:
    cols = ["uacr", "urine_albumin", "urine_creatinine"]
    if "survey_year" in df.columns:
        groups = df.groupby("survey_year")
    else:
        groups = [(cohort, df)]
    rows = []
    for label, g in groups:
        for col in cols:
            if col not in g.columns:
                continue
            miss = g[col].isna().mean() * 100
            rows.append(
                {
                    "cohort": cohort,
                    "survey_year": label,
                    "variable": col,
                    "n": len(g),
                    "missing_pct": miss,
                }
            )
    return pd.DataFrame(rows)


def outcome_missingness(outcomes: pd.DataFrame, cohort: str) -> pd.DataFrame:
    rows = []
    for col in outcomes.columns:
        rows.append(
            {
                "cohort": cohort,
                "outcome": col,
                "missing_pct": outcomes[col].isna().mean() * 100,
                "prevalence_pct": outcomes[col].mean(skipna=True) * 100
                if outcomes[col].notna().any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows)
