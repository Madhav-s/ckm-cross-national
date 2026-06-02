"""KNHANES VIII (2019-2021) harmonization runner.

Reads the user-provided KNHANES SPSS files, concatenates VIII-1/2/3, applies
the pre-registered eligibility filters, derives the CKM variables, assigns CKM
stages, and writes analysis-ready KNHANES outputs plus audit files.

Inputs:
    data/raw/knhanes/HN19_all.sav
    data/raw/knhanes/HN20_all.sav
    data/raw/knhanes/HN21_all.sav

Outputs:
    data/processed/knhanes_processed.parquet
    data/processed/knhanes_processed.csv
    outputs/flow_diagrams/knhanes_flow.csv
    outputs/missingness_reports/knhanes_missingness.csv
    outputs/missingness_reports/knhanes_range_violations.csv
    outputs/codebook_comparison/missing_variables.csv  (NHANES + KNHANES)

Run:
    python scripts/03_harmonization/knhanes_harmonize.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from derived_variables import (  # noqa: E402
    assign_ckm_stage,
    ckd_epi_2021_egfr,
    kdigo_category,
    martin_hopkins_ldl,
    prevent_10yr_total_cvd,
)
from recoding import (  # noqa: E402
    categorize_aha_activity,
    income_quintile_harmonized,
    met_minutes_per_week_knhanes,
    recode_alcohol_knhanes,
    recode_education_knhanes,
    recode_smoking_knhanes,
)
from harmonize_v2_extras import apply_knhanes_v2  # noqa: E402


RAW_DIR = ROOT / "data" / "raw" / "knhanes"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_FLOW = ROOT / "outputs" / "flow_diagrams"
OUT_MISS = ROOT / "outputs" / "missingness_reports"
OUT_CODEBOOK = ROOT / "outputs" / "codebook_comparison"
PROTOCOL_QUESTIONS = ROOT / "outputs" / "PROTOCOL_QUESTIONS.md"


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
    "education_2level", "indfmpir", "income_quintile_harmonized",
]

RANGE_CHECKS = {
    "bmi": (12, 80),
    "sbp_mean": (60, 260),
    "dbp_mean": (30, 180),
    "age": (0, 120),
    "serum_creatinine": (0.1, 20),
    "fasting_glucose": (30, 700),
}

KNHANES_FILES = [
    RAW_DIR / "HN19_all.sav",
    RAW_DIR / "HN20_all.sav",
    RAW_DIR / "HN21_all.sav",
]

SOURCE_COLS = [
    "ID", "year", "psu", "sex", "age", "edu", "incm5", "ho_incm5",
    "wt_itvex", "wt_tot", "kstrata", "HE_prg",
    "DI1_dg", "DI1_2", "DI2_dg", "DI2_2",
    "DE1_dg", "DE1_31", "DE1_32",
    "DI3_dg", "DI4_dg", "DI5_dg", "DI6_dg",
    "DN1_dg", "DN1_pr", "DN1_pt",
    "BS1_1", "BS3_1", "BD1_11", "BD2_1",
    "BE3_71", "BE3_72", "BE3_73", "BE3_74",
    "BE3_81", "BE3_82", "BE3_83", "BE3_84",
    "BE3_75", "BE3_76", "BE3_77", "BE3_78",
    "BE3_85", "BE3_86", "BE3_87", "BE3_88",
    "BE3_91", "BE3_92", "BE3_93", "BE3_94",
    "HE_HPdr", "HE_DMdr",
    "HE_sbp", "HE_dbp", "HE_sbp1", "HE_dbp1",
    "HE_sbp2", "HE_dbp2", "HE_sbp3", "HE_dbp3",
    "HE_BMI", "HE_wc", "HE_glu", "HE_HbA1c",
    "HE_chol", "HE_HDL_st2", "HE_TG", "HE_crea",
    "HE_Upro", "HE_Ucrea", "HE_Ualb",
    "HE_HP", "HE_DM_HbA1c",
    "HE_BUN", "HE_ast", "HE_alt",
    "HE_HB", "HE_HCT", "HE_RBC", "HE_WBC", "HE_Bplt",
    "HE_insulin", "HE_ht",
    "HE_sbp1", "HE_sbp2", "HE_sbp3", "HE_dbp1", "HE_dbp2", "HE_dbp3",
]

V2_VARS = [
    "homa_ir", "hscrp_mg_l", "bp_sbp_sd", "bp_dbp_sd", "waist_height_ratio",
    "on_ras_blocker", "on_statin", "on_sglt2i", "on_glp1ra",
    "fasting_insulin", "height_cm", "pipeline_version",
]

UNAVAILABLE_VARS = {
    "ridreth3": "KNHANES has no NHANES RIDRETH3 analogue; all rows set is_asian=1.",
    "self_reported_chd": "No separate coronary heart disease flag found; DI4 is MI/angina composite.",
    "self_reported_hf": "No heart-failure diagnosis variable found in KNHANES VIII public SPSS labels.",
    "alp": "No comparable alkaline phosphatase variable found in KNHANES VIII public SPSS labels.",
    "ggt": "No comparable GGT variable found in KNHANES VIII public SPSS labels.",
    "total_bilirubin": "No comparable total bilirubin variable found in KNHANES VIII public SPSS labels.",
    "serum_albumin": "No comparable serum albumin variable found in KNHANES VIII public SPSS labels.",
    "total_protein": "No comparable total-protein variable found in KNHANES VIII public SPSS labels.",
    "sodium": "Only urine sodium found; no serum sodium analogue used.",
    "potassium": "Only urine potassium found; no serum potassium analogue used.",
    "calcium": "No comparable serum calcium variable found in KNHANES VIII public SPSS labels.",
    "phosphate": "No comparable serum phosphate variable found in KNHANES VIII public SPSS labels.",
    "neutrophils_pct": "No differential-count neutrophil percentage variable found.",
    "lymphocytes_pct": "No differential-count lymphocyte percentage variable found.",
    "dialysis": "No clean dialysis-specific variable found; DN1_* kidney-disease variables are not used as a proxy.",
}


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def _yes_no_10(series: pd.Series) -> pd.Series:
    """KNHANES common 1/0/8/9 coding to 1/0/NaN."""
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[series == 1] = 1.0
    out[series == 0] = 0.0
    return out


def _med_from_treatment(series: pd.Series) -> pd.Series:
    """KNHANES chronic-disease treatment code: 1-4 medication, 5 no treatment."""
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[series.isin([1, 2, 3, 4])] = 1.0
    out[series == 5] = 0.0
    out[series == 8] = 0.0
    return out


def _glucose_meds(insulin: pd.Series, oral: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=insulin.index, dtype="float64")
    out[(insulin == 1) | (oral == 1)] = 1.0
    out[(insulin == 0) & (oral == 0)] = 0.0
    out[(insulin == 8) & (oral == 8)] = 0.0
    return out


def load_knhanes() -> tuple[pd.DataFrame, list[dict]]:
    frames: list[pd.DataFrame] = []
    load_report: list[dict] = []

    for path in KNHANES_FILES:
        if not path.exists():
            raise FileNotFoundError(path)
        _, meta = pyreadstat.read_sav(str(path), metadataonly=True)
        actual = set(meta.column_names)
        keep = [c for c in SOURCE_COLS if c in actual]
        missing = [c for c in SOURCE_COLS if c not in actual]
        for col in missing:
            load_report.append(
                {
                    "dataset": "KNHANES_2019_2021",
                    "variable": col,
                    "expected_code": col,
                    "actually_present": "FALSE",
                    "notes": f"Not found in {path.name}; retained as NaN if harmonized.",
                }
            )
        df, _ = pyreadstat.read_sav(str(path), usecols=keep)
        df["_source_file"] = path.name
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    for col in SOURCE_COLS:
        if col not in out.columns:
            out[col] = np.nan
    return out, load_report


def compute_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ID"] = out["ID"].astype("string")
    out["survey_year"] = _num(out, "year").astype("Int64")
    out["age"] = _num(out, "age")
    out["sex"] = _num(out, "sex").map({1: 1, 2: 0}).astype("Int64")
    out["ridreth3"] = pd.NA
    out["is_asian"] = pd.Series(1, index=out.index, dtype="Int64")
    out["education_2level"] = recode_education_knhanes(_num(out, "edu"))
    out["indfmpir"] = _num(out, "incm5")

    out["wt_itvex_annual"] = _num(out, "wt_itvex")
    out["wt_itvex_3yr"] = out["wt_itvex_annual"] / 3.0
    out["wt_tot_annual"] = _num(out, "wt_tot")
    out["wt_tot_3yr"] = out["wt_tot_annual"] / 3.0
    out["kstrata"] = _num(out, "kstrata")
    out["psu"] = out["psu"].astype("string")

    out["income_quintile_harmonized"] = income_quintile_harmonized(
        out["indfmpir"], out["wt_itvex_3yr"]
    )

    out["bmi"] = _num(out, "HE_BMI")
    out["waist"] = _num(out, "HE_wc")
    out["sbp_mean"] = _num(out, "HE_sbp")
    out["dbp_mean"] = _num(out, "HE_dbp")
    out["bp_rule_used"] = np.where(
        out["sbp_mean"].notna() | out["dbp_mean"].notna(),
        "knhanes_final_mean_2_3",
        "missing",
    )

    out["total_cholesterol"] = _num(out, "HE_chol")
    out["hdl"] = _num(out, "HE_HDL_st2")
    out["triglycerides"] = _num(out, "HE_TG")
    out["non_hdl"] = out["total_cholesterol"] - out["hdl"]
    out["ldl_martin_hopkins"] = [
        martin_hopkins_ldl(tc, h, tg)
        for tc, h, tg in zip(out["total_cholesterol"], out["hdl"], out["triglycerides"])
    ]

    out["fasting_glucose"] = _num(out, "HE_glu")
    out["hba1c"] = _num(out, "HE_HbA1c")
    out["serum_creatinine"] = _num(out, "HE_crea")
    out["egfr_ckd_epi_2021"] = [
        ckd_epi_2021_egfr(scr, age, sex)
        for scr, age, sex in zip(out["serum_creatinine"], out["age"], out["sex"])
    ]
    out["urine_albumin"] = _num(out, "HE_Ualb")
    out["urine_creatinine"] = _num(out, "HE_Ucrea")
    with np.errstate(divide="ignore", invalid="ignore"):
        out["uacr"] = np.where(
            out["urine_creatinine"] > 0,
            out["urine_albumin"] / out["urine_creatinine"] * 100.0,
            np.nan,
        )
    out["kdigo_category"] = [
        kdigo_category(e, u) for e, u in zip(out["egfr_ckd_epi_2021"], out["uacr"])
    ]

    smoke = recode_smoking_knhanes(_num(out, "BS1_1"), _num(out, "BS3_1"))
    out = pd.concat([out, smoke], axis=1)
    out["alcohol_category"] = recode_alcohol_knhanes(
        _num(out, "BD1_11"), _num(out, "BD2_1"), out["sex"]
    )
    out["pa_met_min_week"] = met_minutes_per_week_knhanes(out)
    out["pa_category"] = categorize_aha_activity(out["pa_met_min_week"])

    dm_self = _yes_no_10(_num(out, "DE1_dg")) == 1
    dm_hba1c = out["hba1c"] >= 6.5
    dm_fg = out["fasting_glucose"] >= 126
    dm_meds = (_num(out, "DE1_31") == 1) | (_num(out, "DE1_32") == 1)
    out["has_diabetes"] = (
        dm_self | dm_hba1c.fillna(False) | dm_fg.fillna(False) | dm_meds
    ).astype("Int64")

    htn_self = _yes_no_10(_num(out, "DI1_dg")) == 1
    htn_bp = (out["sbp_mean"] >= 130) | (out["dbp_mean"] >= 80)
    htn_meds = _num(out, "DI1_2").isin([1, 2, 3, 4])
    out["has_hypertension"] = (
        htn_self | htn_bp.fillna(False) | htn_meds
    ).astype("Int64")

    out["on_antihypertensive"] = _med_from_treatment(_num(out, "DI1_2"))
    out["on_lipid_lowering"] = _med_from_treatment(_num(out, "DI2_2"))
    out["on_glucose_lowering"] = _glucose_meds(_num(out, "DE1_31"), _num(out, "DE1_32"))

    out["self_reported_mi"] = _yes_no_10(_num(out, "DI5_dg"))
    out["self_reported_angina"] = _yes_no_10(_num(out, "DI6_dg"))
    out["self_reported_stroke"] = _yes_no_10(_num(out, "DI3_dg"))
    out["self_reported_chd"] = pd.Series(np.nan, index=out.index, dtype="float64")
    out["self_reported_hf"] = pd.Series(np.nan, index=out.index, dtype="float64")

    out["bun"] = _num(out, "HE_BUN")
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

    out["alt"] = _num(out, "HE_alt")
    out["ast"] = _num(out, "HE_ast")
    out["hemoglobin"] = _num(out, "HE_HB")
    out["hematocrit"] = _num(out, "HE_HCT")
    out["rbc"] = _num(out, "HE_RBC")
    out["wbc"] = _num(out, "HE_WBC")
    out["platelets"] = _num(out, "HE_Bplt")
    for col in (
        "alp", "ggt", "total_bilirubin", "serum_albumin", "total_protein",
        "sodium", "potassium", "calcium", "phosphate",
        "neutrophils_pct", "lymphocytes_pct",
    ):
        out[col] = pd.Series(np.nan, index=out.index, dtype="float64")

    out["prevent_10yr_total_cvd"] = [
        prevent_10yr_total_cvd(
            sex=int(s) if pd.notna(s) else float("nan"),
            age=a,
            total_cholesterol=tc,
            hdl_cholesterol=h,
            systolic_bp=sbp,
            has_diabetes=bool(d) if pd.notna(d) else False,
            current_smoker=bool(sm) if pd.notna(sm) else False,
            bmi=bm,
            egfr=e,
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


STAGING_DOMAINS = {
    "BMI/waist": ["bmi", "waist"],
    "BP": ["sbp_mean", "dbp_mean"],
    "Glucose/HbA1c": ["fasting_glucose", "hba1c"],
    "Lipids": ["total_cholesterol", "hdl", "triglycerides"],
    "Creatinine": ["serum_creatinine"],
}


def apply_eligibility(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    flow: list[dict] = []

    def _log(step: str, n: int, n_dropped: int = 0) -> None:
        flow.append({"step": step, "n_after": n, "n_dropped_at_step": n_dropped})

    n0 = len(df)
    _log("0. all KNHANES VIII participants", n0)

    out = df[df["age"] >= 20].copy()
    _log("1. age >= 20", len(out), n0 - len(out))

    prev_n = len(out)
    out = out[~(_num(out, "HE_prg") == 1)].copy()
    _log("2. not pregnant (HE_prg != 1)", len(out), prev_n - len(out))

    _log("3. dialysis exclusion not applied: no clean dialysis variable", len(out), 0)

    prev_n = len(out)
    has_all_domains = pd.Series(True, index=out.index)
    for cols in STAGING_DOMAINS.values():
        present_any = pd.Series(False, index=out.index)
        for col in cols:
            present_any = present_any | out[col].notna()
        has_all_domains = has_all_domains & present_any
    out = out[has_all_domains].copy()
    _log("4. all 5 staging domains non-missing", len(out), prev_n - len(out))

    return out, flow


def assign_stages(df: pd.DataFrame) -> pd.DataFrame:
    primary, sens = [], []
    for _, r in df.iterrows():
        kwargs = dict(
            sex=r["sex"],
            is_asian=True,
            bmi=r["bmi"],
            waist=r["waist"],
            hba1c=r["hba1c"],
            fasting_glucose=r["fasting_glucose"],
            triglycerides=r["triglycerides"],
            has_diabetes=bool(r["has_diabetes"]) if pd.notna(r["has_diabetes"]) else None,
            has_hypertension=bool(r["has_hypertension"]) if pd.notna(r["has_hypertension"]) else None,
            egfr=r["egfr_ckd_epi_2021"],
            uacr=r["uacr"],
            has_mi=bool(r["self_reported_mi"]) if pd.notna(r["self_reported_mi"]) else None,
            has_angina=bool(r["self_reported_angina"]) if pd.notna(r["self_reported_angina"]) else None,
            has_stroke=bool(r["self_reported_stroke"]) if pd.notna(r["self_reported_stroke"]) else None,
            has_chd=bool(r["self_reported_chd"]) if pd.notna(r["self_reported_chd"]) else None,
            has_hf=bool(r["self_reported_hf"]) if pd.notna(r["self_reported_hf"]) else None,
            prevent_10yr_risk=r["prevent_10yr_total_cvd"],
        )
        primary.append(assign_ckm_stage(**kwargs))
        prev = r["prevent_10yr_total_cvd"]
        sens_risk = 25 if (pd.notna(prev) and prev >= 10) else (prev if pd.notna(prev) else None)
        sens.append(assign_ckm_stage(**{**kwargs, "prevent_10yr_risk": sens_risk}))
    df["ckm_stage"] = pd.array(primary, dtype="Int64")
    df["ckm_stage_sensitivity_prevent10"] = pd.array(sens, dtype="Int64")
    return df


def range_violations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, (lo, hi) in RANGE_CHECKS.items():
        bad = df[(df[col] < lo) | (df[col] > hi)]
        for pid, val in zip(bad["ID"], bad[col]):
            rows.append(
                {
                    "dataset": "KNHANES_2019_2021",
                    "ID": pid,
                    "variable": col,
                    "value": val,
                    "min": lo,
                    "max": hi,
                }
            )
    return pd.DataFrame(rows, columns=["dataset", "ID", "variable", "value", "min", "max"])


def missingness_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        n = len(df)
        n_missing = int(df[col].isna().sum())
        rows.append(
            {
                "dataset": "KNHANES_2019_2021",
                "variable": col,
                "n": n,
                "n_missing": n_missing,
                "pct_missing": round(100.0 * n_missing / n, 2) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def update_protocol_questions() -> None:
    base = PROTOCOL_QUESTIONS.read_text(encoding="utf-8") if PROTOCOL_QUESTIONS.exists() else (
        "# Open protocol questions\n\n"
        "| Branch / step | Question | Surfaced by | Status |\n"
        "| --- | --- | --- | --- |\n"
    )
    item = (
        "| KNHANES dialysis variable | No clean dialysis-specific variable was found "
        "in KNHANES VIII public SPSS variable names/labels. DN1_* kidney-disease "
        "diagnosis/treatment variables exist but were not used as a proxy per "
        "protocol. Dialysis exclusion is therefore not applied until investigator "
        "guidance is provided. | knhanes_harmonize.py | open |\n"
    )
    if "KNHANES dialysis variable" not in base:
        base = base.rstrip() + "\n" + item
    PROTOCOL_QUESTIONS.write_text(base, encoding="utf-8")


def write_codebook_log(load_report: list[dict]) -> None:
    OUT_CODEBOOK.mkdir(parents=True, exist_ok=True)
    path = OUT_CODEBOOK / "missing_variables.csv"
    rows = []
    if path.exists():
        rows = pd.read_csv(path, dtype=str).to_dict("records")
        rows = [r for r in rows if r.get("dataset") != "KNHANES_2019_2021"]
    rows.extend(load_report)
    for variable, notes in UNAVAILABLE_VARS.items():
        rows.append(
            {
                "dataset": "KNHANES_2019_2021",
                "variable": variable,
                "expected_code": variable,
                "actually_present": "FALSE",
                "notes": notes,
            }
        )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "variable", "expected_code", "actually_present", "notes"]
        )
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(df: pd.DataFrame, flow: list[dict],
                  range_log: pd.DataFrame, miss_report: pd.DataFrame,
                  load_report: list[dict]) -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FLOW.mkdir(parents=True, exist_ok=True)
    OUT_MISS.mkdir(parents=True, exist_ok=True)

    keep = (
        ["ID", "survey_year", "wt_itvex_3yr", "wt_itvex_annual",
         "wt_tot_3yr", "wt_tot_annual", "kstrata", "psu"]
        + [c for c in SET_A_VARS if c in df.columns]
        + [c for c in SET_B_VARS if c in df.columns]
        + [c for c in V2_VARS if c in df.columns]
    )
    final = df[keep].copy()
    final.to_parquet(PROCESSED_DIR / "knhanes_processed.parquet", index=False)
    final.to_csv(PROCESSED_DIR / "knhanes_processed.csv", index=False)
    pd.DataFrame(flow).to_csv(OUT_FLOW / "knhanes_flow.csv", index=False)

    if not range_log.empty:
        range_log.to_csv(OUT_MISS / "knhanes_range_violations.csv", index=False)
    else:
        (OUT_MISS / "knhanes_range_violations.csv").write_text(
            "dataset,ID,variable,value,min,max\n", encoding="utf-8"
        )
    miss_report.to_csv(OUT_MISS / "knhanes_missingness.csv", index=False)
    write_codebook_log(load_report)
    update_protocol_questions()
    return final


def main() -> int:
    print("Loading KNHANES SPSS files...")
    df, load_report = load_knhanes()
    print(f"  raw concatenated rows: {len(df):,}, cols: {len(df.columns)}")

    print("Computing derived columns...")
    df = compute_derived(df)
    df = apply_knhanes_v2(df)

    print("Applying CONSORT eligibility filters...")
    df, flow = apply_eligibility(df)
    print(f"  after eligibility: {len(df):,} rows")

    print("Assigning CKM stages...")
    df = assign_stages(df)

    print("Running QA: range checks + missingness...")
    range_log = range_violations(df)
    miss_report = missingness_report(df, SET_A_VARS + SET_B_VARS)

    print("Writing outputs...")
    final = write_outputs(df, flow, range_log, miss_report, load_report)

    print(f"  final shape: {final.shape[0]:,} rows x {final.shape[1]} columns")
    print(f"  high-missingness variables (>30%): {(miss_report['pct_missing'] > 30).sum()}")
    print(f"  range violations: {len(range_log)}")
    print(f"  CKM stage distribution: {df['ckm_stage'].value_counts(dropna=False).sort_index().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
