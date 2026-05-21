"""NHANES 2017-March 2020 harmonization runner.

Loads the raw P_ .XPT files, merges on SEQN, applies the pre-registered
eligibility filters (with a CONSORT count log), extracts Set A / Set B
features, computes derived variables, recodes demographics, runs range
and missingness checks, assigns CKM stages, and writes outputs.

Inputs:
    data/raw/nhanes/*.XPT             (produced by download_nhanes.py)

Outputs:
    data/processed/nhanes_processed.parquet
    data/processed/nhanes_processed.csv
    outputs/flow_diagrams/nhanes_flow.csv
    outputs/missingness_reports/nhanes_missingness.csv
    outputs/missingness_reports/nhanes_range_violations.csv
    outputs/codebook_comparison/missing_variables.csv  (appended)

Run:
    python scripts/03_harmonization/nhanes_harmonize.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "01_nhanes_acquisition"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from nhanes_files import NHANES_FILES  # noqa: E402
from derived_variables import (  # noqa: E402
    martin_hopkins_ldl,
    ckd_epi_2021_egfr,
    prevent_10yr_total_cvd,
    kdigo_category,
    assign_ckm_stage,
)
from recoding import (  # noqa: E402
    recode_smoking_nhanes,
    recode_alcohol_nhanes,
    met_minutes_per_week_nhanes,
    categorize_aha_activity,
    recode_education_nhanes,
    income_quintile_harmonized,
    is_asian_nhanes,
)


RAW_DIR = ROOT / "data" / "raw" / "nhanes"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_FLOW = ROOT / "outputs" / "flow_diagrams"
OUT_MISS = ROOT / "outputs" / "missingness_reports"
OUT_CODEBOOK = ROOT / "outputs" / "codebook_comparison"
PROTOCOL_QUESTIONS = ROOT / "outputs" / "PROTOCOL_QUESTIONS.md"


# ===========================================================================
# Set A / Set B variable tagging (used to emit data dictionary)
# ===========================================================================

SET_A_VARS = [
    "age", "sex", "is_asian", "ridreth3",
    "bmi", "waist",
    "sbp_mean", "dbp_mean", "bp_rule_used",
    "total_cholesterol", "hdl", "triglycerides", "ldl_martin_hopkins",
    "fasting_glucose", "hba1c",
    "serum_creatinine", "egfr_ckd_epi_2021",
    "urine_albumin", "urine_creatinine", "uacr",
    "kdigo_category",
    "smoking_current", "smoking_status",
    "has_diabetes", "has_hypertension",
    "on_antihypertensive", "on_lipid_lowering", "on_glucose_lowering",
    "self_reported_mi", "self_reported_angina", "self_reported_stroke",
    "self_reported_chd", "self_reported_hf",
    "prevent_10yr_total_cvd",
    "ckm_stage", "ckm_stage_sensitivity_prevent10",
]

SET_B_VARS = [
    "bun", "bun_creatinine_ratio",
    "tg_hdl_ratio", "tc_hdl_ratio", "ldl_hdl_ratio", "non_hdl",
    "alt", "ast", "alp", "ggt", "total_bilirubin",
    "serum_albumin", "total_protein",
    "sodium", "potassium", "calcium", "phosphate",
    "hemoglobin", "hematocrit", "rbc", "wbc", "platelets",
    "neutrophils_pct", "lymphocytes_pct",
    "alcohol_category",
    "pa_met_min_week", "pa_category",
    "education", "indfmpir", "income_quintile_harmonized",
    "urban_rural",
]

# Range-check bounds (per protocol)
RANGE_CHECKS = {
    "bmi": (12, 80),
    "sbp_mean": (60, 260),
    "dbp_mean": (30, 180),
    "age": (0, 120),
    "serum_creatinine": (0.1, 20),
    "fasting_glucose": (30, 700),
}


# ===========================================================================
# Loading + merging
# ===========================================================================

def load_nhanes() -> tuple[pd.DataFrame, list[dict]]:
    """Load all NHANES files, return merged frame + per-file load report."""
    frames: dict[str, pd.DataFrame] = {}
    load_report: list[dict] = []
    for name, expected in NHANES_FILES.items():
        path = RAW_DIR / f"{name}.XPT"
        df, _ = pyreadstat.read_xport(path)
        actual = set(df.columns)
        # Keep only expected vars that are actually present
        keep = [c for c in expected if c in actual]
        missing_here = [c for c in expected if c not in actual]
        for col in missing_here:
            load_report.append(
                {
                    "dataset": "NHANES_2017_2020",
                    "file": name,
                    "expected_code": col,
                    "actually_present": False,
                    "notes": "Not found in actual P_ codebook",
                }
            )
        frames[name] = df[keep].copy()
    # Use DEMO as the base universe and left-merge in everything else.
    base = frames["P_DEMO"].copy()
    base["SEQN"] = base["SEQN"].astype("Int64")
    for name, frame in frames.items():
        if name == "P_DEMO":
            continue
        frame = frame.copy()
        frame["SEQN"] = frame["SEQN"].astype("Int64")
        # Drop duplicate weight columns that come from multiple files
        dupe_cols = [c for c in frame.columns if c in base.columns and c != "SEQN"]
        if dupe_cols:
            frame = frame.drop(columns=dupe_cols)
        base = base.merge(frame, on="SEQN", how="left", validate="one_to_one")
    return base, load_report


# ===========================================================================
# Recodes and derived columns
# ===========================================================================

def _yes_no_to_binary(series: pd.Series) -> pd.Series:
    """Convert NHANES yes(1)/no(2)/refused(7)/DK(9) to 1/0/NaN."""
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[series == 1] = 1.0
    out[series == 2] = 0.0
    return out


def _bp_mean_with_rule(s1: pd.Series, s2: pd.Series, s3: pd.Series
                      ) -> tuple[pd.Series, pd.Series]:
    """Mean BP with the protocol rule:
    - >=3 valid readings -> mean of readings 2 and 3 (drop first)
    - 2 valid -> mean of the two
    - 1 valid -> that value
    - 0 valid -> NaN

    Returns (mean, rule_used) Series.
    """
    arr = np.column_stack([s1, s2, s3])
    valid = ~np.isnan(arr)
    n_valid = valid.sum(axis=1)
    mean = np.full(len(arr), np.nan, dtype="float64")
    rule = np.full(len(arr), "missing", dtype=object)

    three = n_valid == 3
    if three.any():
        mean[three] = np.nanmean(arr[three][:, 1:], axis=1)
        rule[three] = "drop_first_of_3"

    two = n_valid == 2
    if two.any():
        mean[two] = np.nanmean(arr[two], axis=1)
        rule[two] = "mean_of_2"

    one = n_valid == 1
    if one.any():
        mean[one] = np.nanmean(arr[one], axis=1)
        rule[one] = "single"

    return pd.Series(mean, index=s1.index), pd.Series(rule, index=s1.index)


def compute_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add all harmonized columns to a copy of `df` and return it."""
    out = df.copy()

    # ---- Demographics --------------------------------------------------
    out["age"] = pd.to_numeric(out["RIDAGEYR"], errors="coerce")
    out["sex"] = out["RIAGENDR"].map({1: 1, 2: 0}).astype("Int64")
    out["ridreth3"] = out["RIDRETH3"]
    out["is_asian"] = is_asian_nhanes(out["RIDRETH3"]).astype("Int64")
    out["education"] = recode_education_nhanes(out["DMDEDUC2"])
    out["indfmpir"] = pd.to_numeric(out.get("INDFMPIR"), errors="coerce")
    # Population-weighted quintile of INDFMPIR (NHANES-internal)
    weights = pd.to_numeric(out.get("WTMECPRP"), errors="coerce")
    out["income_quintile_harmonized"] = income_quintile_harmonized(
        out["indfmpir"], weights
    )
    out["urban_rural"] = np.nan  # NHANES public-use does not reliably contain this

    # ---- Anthropometrics -----------------------------------------------
    out["bmi"] = pd.to_numeric(out["BMXBMI"], errors="coerce")
    out["waist"] = pd.to_numeric(out["BMXWAIST"], errors="coerce")

    # ---- Blood pressure (oscillometric BPXO replaces auscultatory BPX) ---
    sbp_mean, bp_rule = _bp_mean_with_rule(
        pd.to_numeric(out["BPXOSY1"], errors="coerce"),
        pd.to_numeric(out["BPXOSY2"], errors="coerce"),
        pd.to_numeric(out["BPXOSY3"], errors="coerce"),
    )
    dbp_mean, _ = _bp_mean_with_rule(
        pd.to_numeric(out["BPXODI1"], errors="coerce"),
        pd.to_numeric(out["BPXODI2"], errors="coerce"),
        pd.to_numeric(out["BPXODI3"], errors="coerce"),
    )
    # Diastolic 0 is NHANES code for an unreadable reading -> NaN
    dbp_mean[dbp_mean == 0] = np.nan
    out["sbp_mean"] = sbp_mean
    out["dbp_mean"] = dbp_mean
    out["bp_rule_used"] = bp_rule

    # ---- Lipids --------------------------------------------------------
    out["total_cholesterol"] = pd.to_numeric(out["LBXTC"], errors="coerce")
    out["hdl"] = pd.to_numeric(out["LBDHDD"], errors="coerce")
    out["triglycerides"] = pd.to_numeric(out["LBXTR"], errors="coerce")
    out["non_hdl"] = out["total_cholesterol"] - out["hdl"]
    out["ldl_martin_hopkins"] = [
        martin_hopkins_ldl(tc, h, tg)
        for tc, h, tg in zip(out["total_cholesterol"], out["hdl"], out["triglycerides"])
    ]

    # ---- Glucose / HbA1c -----------------------------------------------
    out["fasting_glucose"] = pd.to_numeric(out["LBXGLU"], errors="coerce")
    out["hba1c"] = pd.to_numeric(out["LBXGH"], errors="coerce")

    # ---- Renal ---------------------------------------------------------
    out["serum_creatinine"] = pd.to_numeric(out["LBXSCR"], errors="coerce")
    out["egfr_ckd_epi_2021"] = [
        ckd_epi_2021_egfr(scr, age, sex)
        for scr, age, sex in zip(out["serum_creatinine"], out["age"], out["sex"])
    ]
    out["urine_albumin"] = pd.to_numeric(out["URXUMA"], errors="coerce")
    out["urine_creatinine"] = pd.to_numeric(out["URXUCR"], errors="coerce")
    # UACR (mg/g) = (urine albumin mg/L) / (urine creatinine mg/dL) * (1 g / 1000 mg) * 100  -> *100
    # NHANES URXUMA in mg/L, URXUCR in mg/dL. UACR mg/g = URXUMA / URXUCR * 100.
    with np.errstate(divide="ignore", invalid="ignore"):
        out["uacr"] = np.where(
            out["urine_creatinine"] > 0,
            out["urine_albumin"] / out["urine_creatinine"] * 100.0,
            np.nan,
        )
    out["kdigo_category"] = [
        kdigo_category(e, u)
        for e, u in zip(out["egfr_ckd_epi_2021"], out["uacr"])
    ]

    # ---- Smoking / Alcohol / PA ----------------------------------------
    smoke = recode_smoking_nhanes(out["SMQ020"], out["SMQ040"])
    out = pd.concat([out, smoke], axis=1)
    out["alcohol_category"] = recode_alcohol_nhanes(
        out["ALQ121"], out["ALQ130"], out["sex"]
    )
    out["pa_met_min_week"] = met_minutes_per_week_nhanes(out)
    out["pa_category"] = categorize_aha_activity(out["pa_met_min_week"])

    # ---- Composite DM / HTN ---------------------------------------------
    dm_self = (out["DIQ010"] == 1)
    dm_hba1c = out["hba1c"] >= 6.5
    dm_fg = out["fasting_glucose"] >= 126
    dm_meds = (out["DIQ050"] == 1) | (out["DIQ070"] == 1)
    out["has_diabetes"] = (
        dm_self | dm_hba1c.fillna(False) | dm_fg.fillna(False) | dm_meds
    ).astype("Int64")

    htn_self = (out["BPQ020"] == 1)
    htn_bp = (out["sbp_mean"] >= 130) | (out["dbp_mean"] >= 80)
    htn_meds = (out["BPQ050A"] == 1)
    out["has_hypertension"] = (
        htn_self | htn_bp.fillna(False) | htn_meds
    ).astype("Int64")

    out["on_antihypertensive"] = _yes_no_to_binary(out["BPQ050A"])
    out["on_lipid_lowering"] = _yes_no_to_binary(out["BPQ100D"])
    out["on_glucose_lowering"] = (
        ((out["DIQ050"] == 1) | (out["DIQ070"] == 1)).astype("Int64")
    )

    # ---- Self-reported CVD ---------------------------------------------
    out["self_reported_mi"] = _yes_no_to_binary(out["MCQ160E"])
    out["self_reported_angina"] = _yes_no_to_binary(out["MCQ160D"])
    out["self_reported_stroke"] = _yes_no_to_binary(out["MCQ160F"])
    out["self_reported_chd"] = _yes_no_to_binary(out["MCQ160C"])
    out["self_reported_hf"] = _yes_no_to_binary(out["MCQ160B"])

    # ---- Ratios + non-HDL (Set B) --------------------------------------
    out["bun"] = pd.to_numeric(out["LBXSBU"], errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        out["bun_creatinine_ratio"] = np.where(
            out["serum_creatinine"] > 0, out["bun"] / out["serum_creatinine"], np.nan
        )
        out["tg_hdl_ratio"] = np.where(
            out["hdl"] > 0, out["triglycerides"] / out["hdl"], np.nan
        )
        out["tc_hdl_ratio"] = np.where(
            out["hdl"] > 0, out["total_cholesterol"] / out["hdl"], np.nan
        )
        out["ldl_hdl_ratio"] = np.where(
            out["hdl"] > 0, out["ldl_martin_hopkins"] / out["hdl"], np.nan
        )

    # ---- Other Set B labs ----------------------------------------------
    out["alt"] = pd.to_numeric(out["LBXSATSI"], errors="coerce")
    out["ast"] = pd.to_numeric(out["LBXSASSI"], errors="coerce")
    out["alp"] = pd.to_numeric(out["LBXSAPSI"], errors="coerce")
    out["ggt"] = pd.to_numeric(out["LBXSGTSI"], errors="coerce")
    out["total_bilirubin"] = pd.to_numeric(out["LBXSTB"], errors="coerce")
    out["serum_albumin"] = pd.to_numeric(out["LBXSAL"], errors="coerce")
    out["total_protein"] = pd.to_numeric(out["LBXSTP"], errors="coerce")
    out["sodium"] = pd.to_numeric(out["LBXSNASI"], errors="coerce")
    out["potassium"] = pd.to_numeric(out["LBXSKSI"], errors="coerce")
    out["calcium"] = pd.to_numeric(out["LBXSCA"], errors="coerce")
    out["phosphate"] = pd.to_numeric(out["LBXSPH"], errors="coerce")
    out["hemoglobin"] = pd.to_numeric(out["LBXHGB"], errors="coerce")
    out["hematocrit"] = pd.to_numeric(out["LBXHCT"], errors="coerce")
    out["rbc"] = pd.to_numeric(out["LBXRBCSI"], errors="coerce")
    out["wbc"] = pd.to_numeric(out["LBXWBCSI"], errors="coerce")
    out["platelets"] = pd.to_numeric(out["LBXPLTSI"], errors="coerce")
    out["neutrophils_pct"] = pd.to_numeric(out["LBXNEPCT"], errors="coerce")
    out["lymphocytes_pct"] = pd.to_numeric(out["LBXLYPCT"], errors="coerce")

    # ---- PREVENT 10-yr total CVD ---------------------------------------
    out["prevent_10yr_total_cvd"] = [
        prevent_10yr_total_cvd(
            sex=int(s) if pd.notna(s) else float("nan"),
            age=a, total_cholesterol=tc, hdl_cholesterol=h,
            systolic_bp=sbp,
            has_diabetes=bool(d) if pd.notna(d) else False,
            current_smoker=bool(sm) if pd.notna(sm) else False,
            bmi=bm, egfr=e,
            on_htn_meds=bool(htn) if pd.notna(htn) else False,
            on_cholesterol_meds=bool(chol) if pd.notna(chol) else False,
        )
        for s, a, tc, h, sbp, d, sm, bm, e, htn, chol in zip(
            out["sex"], out["age"],
            out["total_cholesterol"], out["hdl"], out["sbp_mean"],
            out["has_diabetes"], out["smoking_current"],
            out["bmi"], out["egfr_ckd_epi_2021"],
            out["on_antihypertensive"], out["on_lipid_lowering"],
        )
    ]

    return out


def assign_stages(df: pd.DataFrame) -> pd.DataFrame:
    """Assign primary CKM stage (PREVENT >= 20%) and sensitivity version (>= 10%)."""
    primary, sens = [], []
    for _, r in df.iterrows():
        kwargs = dict(
            sex=r["sex"], is_asian=bool(r["is_asian"]) if pd.notna(r["is_asian"]) else False,
            bmi=r["bmi"], waist=r["waist"],
            hba1c=r["hba1c"], fasting_glucose=r["fasting_glucose"],
            triglycerides=r["triglycerides"],
            has_diabetes=bool(r["has_diabetes"]) if pd.notna(r["has_diabetes"]) else None,
            has_hypertension=bool(r["has_hypertension"]) if pd.notna(r["has_hypertension"]) else None,
            egfr=r["egfr_ckd_epi_2021"], uacr=r["uacr"],
            has_mi=bool(r["self_reported_mi"]) if pd.notna(r["self_reported_mi"]) else None,
            has_angina=bool(r["self_reported_angina"]) if pd.notna(r["self_reported_angina"]) else None,
            has_stroke=bool(r["self_reported_stroke"]) if pd.notna(r["self_reported_stroke"]) else None,
            has_chd=bool(r["self_reported_chd"]) if pd.notna(r["self_reported_chd"]) else None,
            has_hf=bool(r["self_reported_hf"]) if pd.notna(r["self_reported_hf"]) else None,
            prevent_10yr_risk=r["prevent_10yr_total_cvd"],
        )
        primary.append(assign_ckm_stage(**kwargs))
        # sensitivity: lower the PREVENT threshold to 10%
        prev = r["prevent_10yr_total_cvd"]
        sens_risk = 25 if (pd.notna(prev) and prev >= 10) else (prev if pd.notna(prev) else None)
        sens.append(assign_ckm_stage(**{**kwargs, "prevent_10yr_risk": sens_risk}))
    df["ckm_stage"] = pd.array(primary, dtype="Int64")
    df["ckm_stage_sensitivity_prevent10"] = pd.array(sens, dtype="Int64")
    return df


# ===========================================================================
# CONSORT eligibility filtering
# ===========================================================================

STAGING_DOMAINS = {
    "BMI/waist": ["bmi", "waist"],
    "BP":         ["sbp_mean", "dbp_mean"],
    "Glucose/HbA1c": ["fasting_glucose", "hba1c"],
    "Lipids":     ["total_cholesterol", "hdl", "triglycerides"],
    "Creatinine": ["serum_creatinine"],
}


def apply_eligibility(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Apply pre-registered eligibility filters in order. Returns the filtered
    frame and a CONSORT-style count log.
    """
    flow: list[dict] = []

    def _log(step: str, n: int, n_dropped: int = 0):
        flow.append({"step": step, "n_after": n, "n_dropped_at_step": n_dropped})

    n0 = len(df)
    _log("0. all NHANES participants", n0)

    # Age >= 20
    keep = df["age"] >= 20
    out = df[keep].copy()
    _log("1. age >= 20", len(out), n0 - len(out))

    # Not pregnant (RIDEXPRG: 1 = pregnant, 2 = not pregnant, 3 = unknown)
    prev_n = len(out)
    keep = ~(out["RIDEXPRG"] == 1)
    out = out[keep].copy()
    _log("2. not pregnant (RIDEXPRG != 1)", len(out), prev_n - len(out))

    # Not on dialysis (KIQ025: 1 = received dialysis past 12 mo)
    prev_n = len(out)
    keep = ~(out["KIQ025"] == 1)
    out = out[keep].copy()
    _log("3. not on dialysis (KIQ025 != 1)", len(out), prev_n - len(out))

    # No staging domain entirely missing (strict)
    prev_n = len(out)
    has_all_domains = pd.Series(True, index=out.index)
    for label, cols in STAGING_DOMAINS.items():
        present_any = pd.Series(False, index=out.index)
        for c in cols:
            present_any = present_any | out[c].notna()
        has_all_domains = has_all_domains & present_any
    out = out[has_all_domains].copy()
    _log("4. all 5 staging domains non-missing", len(out), prev_n - len(out))

    return out, flow


# ===========================================================================
# QA: range and missingness
# ===========================================================================

def range_violations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, (lo, hi) in RANGE_CHECKS.items():
        bad = df[(df[col] < lo) | (df[col] > hi)]
        for seqn, val in zip(bad["SEQN"], bad[col]):
            rows.append(
                {"dataset": "NHANES_2017_2020", "SEQN": int(seqn),
                 "variable": col, "value": val, "min": lo, "max": hi}
            )
    return pd.DataFrame(rows, columns=["dataset", "SEQN", "variable", "value", "min", "max"])


def missingness_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for c in columns:
        if c not in df.columns:
            continue
        n = len(df)
        n_missing = df[c].isna().sum()
        rows.append(
            {"dataset": "NHANES_2017_2020", "variable": c,
             "n": n, "n_missing": int(n_missing),
             "pct_missing": round(100.0 * n_missing / n, 2) if n else float("nan")}
        )
    return pd.DataFrame(rows)


# ===========================================================================
# Outputs
# ===========================================================================

def write_outputs(df: pd.DataFrame, flow: list[dict],
                  range_log: pd.DataFrame, miss_report: pd.DataFrame,
                  load_report: list[dict]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FLOW.mkdir(parents=True, exist_ok=True)
    OUT_MISS.mkdir(parents=True, exist_ok=True)
    OUT_CODEBOOK.mkdir(parents=True, exist_ok=True)

    # Final analytic columns: Set A + Set B + SEQN + weights
    keep = (
        ["SEQN", "WTMECPRP", "WTINTPRP", "SDMVSTRA", "SDMVPSU"]
        + [c for c in SET_A_VARS if c in df.columns]
        + [c for c in SET_B_VARS if c in df.columns]
    )
    final = df[keep].copy()
    final.to_parquet(PROCESSED_DIR / "nhanes_processed.parquet", index=False)
    final.to_csv(PROCESSED_DIR / "nhanes_processed.csv", index=False)

    pd.DataFrame(flow).to_csv(OUT_FLOW / "nhanes_flow.csv", index=False)

    if not range_log.empty:
        range_log.to_csv(OUT_MISS / "nhanes_range_violations.csv", index=False)
    else:
        OUT_MISS.joinpath("nhanes_range_violations.csv").write_text(
            "dataset,SEQN,variable,value,min,max\n", encoding="utf-8"
        )

    miss_report.to_csv(OUT_MISS / "nhanes_missingness.csv", index=False)

    # Append to missing_variables.csv (created if absent)
    mv_path = OUT_CODEBOOK / "missing_variables.csv"
    header = ["dataset", "variable", "expected_code", "actually_present", "notes"]
    rows_to_write: list[dict] = []
    # 1. Items flagged from file-loading (per-file expected vs present)
    for r in load_report:
        rows_to_write.append(
            {
                "dataset": r["dataset"],
                "variable": r["expected_code"],
                "expected_code": r["expected_code"],
                "actually_present": "FALSE",
                "notes": f"{r['notes']} (file {r['file']})",
            }
        )
    # 2. Pre-pandemic auscultatory BP vars (BPXSY1-4, BPXDI1-4) absent in 2017-Mar 2020;
    #    BPXOSY1-3 / BPXODI1-3 oscillometric substitution applied.
    for v in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4",
              "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"):
        rows_to_write.append(
            {
                "dataset": "NHANES_2017_2020",
                "variable": v,
                "expected_code": v,
                "actually_present": "FALSE",
                "notes": (
                    "Auscultatory BP variables absent in P_ pre-pandemic cycle; "
                    "oscillometric BPXOSY1-3 / BPXODI1-3 used per documented "
                    "cycle change. See PROTOCOL_QUESTIONS.md."
                ),
            }
        )
    write_header = not mv_path.exists() or mv_path.stat().st_size == 0
    with mv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if write_header:
            writer.writeheader()
        for row in rows_to_write:
            writer.writerow(row)

    # PROTOCOL_QUESTIONS.md note about BP cycle change
    note = (
        "| NHANES BP variables | NHANES 2017-March 2020 used oscillometric "
        "blood pressure (P_BPXO: BPXOSY1-3, BPXODI1-3) instead of the "
        "auscultatory BPXSY1-4 / BPXDI1-4 that earlier cycles provided. "
        "The pipeline applied the same 'drop reading 1 of 3' rule to the "
        "oscillometric series. Confirm that this substitution is acceptable "
        "for the cross-national comparison. | nhanes_harmonize.py | open |\n"
    )
    current = PROTOCOL_QUESTIONS.read_text(encoding="utf-8")
    if "NHANES BP variables" not in current:
        PROTOCOL_QUESTIONS.write_text(
            current.replace("| _(none yet)_ |  |  |  |", "").rstrip("\n")
            + "\n" + note,
            encoding="utf-8",
        )


# ===========================================================================
# Main
# ===========================================================================

def main() -> int:
    print("Loading raw NHANES files...")
    df, load_report = load_nhanes()
    print(f"  raw merged rows: {len(df):,}, cols: {len(df.columns)}")

    print("Computing derived columns...")
    df = compute_derived(df)

    print("Applying CONSORT eligibility filters...")
    df, flow = apply_eligibility(df)
    print(f"  after eligibility: {len(df):,} rows")

    print("Assigning CKM stages...")
    df = assign_stages(df)

    print("Running QA: range checks + missingness...")
    range_log = range_violations(df)
    miss_report = missingness_report(df, SET_A_VARS + SET_B_VARS)

    print("Writing outputs...")
    write_outputs(df, flow, range_log, miss_report, load_report)

    n_high_missing = (miss_report["pct_missing"] > 30).sum()
    print(f"  high-missingness variables (>30%): {n_high_missing}")
    print(f"  range violations: {len(range_log)}")
    print(f"  CKM stage distribution: {df['ckm_stage'].value_counts(dropna=False).sort_index().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
