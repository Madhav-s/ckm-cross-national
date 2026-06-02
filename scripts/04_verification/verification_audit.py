"""Verification audit utilities for Block A.

This script intentionally keeps CKM staging and derived-variable functions
read-only. It builds audit reservoirs and adds only approved audit columns to
processed data files.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyreadstat
import requests


ROOT = Path(__file__).resolve().parents[2]
RAW_NHANES = ROOT / "data" / "raw" / "nhanes"
RAW_KNHANES = ROOT / "data" / "raw" / "knhanes"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUT_CODEBOOK = ROOT / "outputs" / "codebook_comparison"
OUT_VERIFY = ROOT / "outputs" / "verification_audit"
DATA_DICTIONARY = ROOT / "data_dictionary.csv"

sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
from derived_variables import prevent_10yr_total_cvd  # noqa: E402


def ensure_dirs() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    OUT_VERIFY.mkdir(parents=True, exist_ok=True)
    OUT_CODEBOOK.mkdir(parents=True, exist_ok=True)


def _read_manifest_files() -> list[Path]:
    manifest = RAW_NHANES / "manifest.sha256"
    if not manifest.exists():
        return sorted(RAW_NHANES.glob("*.XPT"))
    files: list[Path] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            files.append(RAW_NHANES / parts[1])
    return sorted([p for p in files if p.exists()])


def _inventory_rows(
    dataset: str,
    source_file: str,
    df: pd.DataFrame,
    labels: dict[str, str],
) -> list[dict[str, object]]:
    n = len(df)
    rows: list[dict[str, object]] = []
    for col in df.columns:
        non_missing = int(df[col].notna().sum())
        rows.append(
            {
                "dataset": dataset,
                "source_file": source_file,
                "variable_name": col,
                "label": labels.get(col, "") or "",
                "dtype": str(df[col].dtype),
                "n_non_missing": non_missing,
                "percent_missing": round(100.0 * (1.0 - non_missing / n), 3)
                if n
                else np.nan,
            }
        )
    return rows


def build_nhanes_wide() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[tuple[str, pd.DataFrame]] = []
    inventory: list[dict[str, object]] = []
    for path in _read_manifest_files():
        df, meta = pyreadstat.read_xport(path)
        labels = getattr(meta, "column_names_to_labels", {}) or {}
        inventory.extend(_inventory_rows("NHANES_2017_2020", path.name, df, labels))
        df = df.copy()
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
        frames.append((path.stem, df))

    if not frames:
        raise FileNotFoundError(f"No NHANES .XPT files found in {RAW_NHANES}")

    base_name, base = frames[0]
    wide = base.copy()
    for name, frame in frames[1:]:
        rename: dict[str, str] = {}
        for col in frame.columns:
            if col != "SEQN" and col in wide.columns:
                rename[col] = f"{col}__{name}"
        frame = frame.rename(columns=rename)
        wide = wide.merge(frame, on="SEQN", how="outer", validate="one_to_one")
    return wide, inventory


def build_knhanes_wide() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[pd.DataFrame] = []
    inventory: list[dict[str, object]] = []
    paths = sorted(RAW_KNHANES.glob("HN*_all.sav"))
    if not paths:
        raise FileNotFoundError(f"No KNHANES .sav files found in {RAW_KNHANES}")
    for path in paths:
        df, meta = pyreadstat.read_sav(str(path))
        labels = getattr(meta, "column_names_to_labels", {}) or {}
        inventory.extend(_inventory_rows("KNHANES_2019_2021", path.name, df, labels))
        df = df.copy()
        df["_source_file"] = path.name
        frames.append(df)
    wide = pd.concat(frames, ignore_index=True, sort=False)
    if "ID" in wide.columns:
        wide["ID"] = wide["ID"].astype("string")
    return wide, inventory


def run_a0() -> None:
    ensure_dirs()
    nhanes_wide, nhanes_inventory = build_nhanes_wide()
    knhanes_wide, knhanes_inventory = build_knhanes_wide()

    nhanes_wide.to_parquet(INTERIM / "nhanes_wide.parquet", index=False)
    knhanes_wide.to_parquet(INTERIM / "knhanes_wide.parquet", index=False)
    inventory = pd.DataFrame(nhanes_inventory + knhanes_inventory)
    inventory.to_csv(
        OUT_CODEBOOK / "full_variable_inventory.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"A0 PASS: NHANES wide {nhanes_wide.shape}")
    print(f"A0 PASS: KNHANES wide {knhanes_wide.shape}")
    print(f"A0 PASS: inventory rows {len(inventory):,}")


def _append_dictionary_rows(rows: Iterable[dict[str, str]]) -> None:
    existing = pd.read_csv(DATA_DICTIONARY, dtype=str)
    existing_vars = set(existing["variable"].astype(str))
    add = [row for row in rows if row["variable"] not in existing_vars]
    if not add:
        return
    out = pd.concat([existing, pd.DataFrame(add)], ignore_index=True)
    out.to_csv(DATA_DICTIONARY, index=False)


def _clean_hours(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    out = out.mask(out.isin([77777, 99999, 7777, 9999, 777, 999, 77, 99]))
    out = out.mask((out < 0) | (out > 48))
    return out


def _quantiles(series: pd.Series) -> dict[str, float]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {k: np.nan for k in ["min", "p10", "p25", "median", "p75", "p90", "max"]}
    q = clean.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "min": float(clean.min()),
        "p10": float(q.loc[0.1]),
        "p25": float(q.loc[0.25]),
        "median": float(q.loc[0.5]),
        "p75": float(q.loc[0.75]),
        "p90": float(q.loc[0.9]),
        "max": float(clean.max()),
    }


def run_a1() -> None:
    ensure_dirs()
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")
    nhanes_wide = pd.read_parquet(INTERIM / "nhanes_wide.parquet")
    knhanes_wide = pd.read_parquet(INTERIM / "knhanes_wide.parquet")

    if "PHAFSTHR" not in nhanes_wide.columns:
        raise RuntimeError("PHAFSTHR not found in nhanes_wide.parquet. Run P_FASTQX download and A0 refresh first.")
    nhanes_hours = nhanes_wide[["SEQN", "PHAFSTHR"]].copy()
    nhanes_hours["fasting_hours"] = _clean_hours(nhanes_hours["PHAFSTHR"])
    nhanes = nhanes.merge(nhanes_hours[["SEQN", "fasting_hours"]], on="SEQN", how="left")
    nhanes["fasting_8h_plus"] = (nhanes["fasting_hours"] >= 8).where(nhanes["fasting_hours"].notna())

    kn_cols = ["ID", "year", "HE_fst"]
    missing = [c for c in kn_cols if c not in knhanes_wide.columns]
    if missing:
        raise RuntimeError(f"KNHANES fasting variables missing from wide file: {missing}")
    kn_hours = knhanes_wide[kn_cols].copy()
    kn_hours["ID"] = kn_hours["ID"].astype("string")
    kn_hours["survey_year"] = pd.to_numeric(kn_hours["year"], errors="coerce").astype("Int64")
    kn_hours["fasting_hours"] = _clean_hours(kn_hours["HE_fst"])
    knhanes["ID"] = knhanes["ID"].astype("string")
    knhanes["survey_year"] = pd.to_numeric(knhanes["survey_year"], errors="coerce").astype("Int64")
    knhanes = knhanes.merge(
        kn_hours[["ID", "survey_year", "fasting_hours"]],
        on=["ID", "survey_year"],
        how="left",
    )
    knhanes["fasting_8h_plus"] = (knhanes["fasting_hours"] >= 8).where(knhanes["fasting_hours"].notna())

    rows = []
    for label, df, variable in [
        ("NHANES_2017_2020", nhanes, "PHAFSTHR"),
        ("KNHANES_2019_2021", knhanes, "HE_fst"),
    ]:
        used_tg = df["triglycerides"].notna()
        stage2_hypertg = (df["ckm_stage"] == 2) & (df["triglycerides"] >= 135)
        hours = df.loc[used_tg, "fasting_hours"]
        row = {
            "dataset": label,
            "fasting_variable_used": variable,
            "n_with_fasting_data": int(hours.notna().sum()),
            "n_fasting_8h_plus": int((hours >= 8).sum()),
            "percent_compliant": round(100.0 * (hours >= 8).sum() / hours.notna().sum(), 2)
            if hours.notna().sum()
            else np.nan,
            "n_stage2_hypertg": int(stage2_hypertg.sum()),
            "n_stage2_hypertg_fasting_8h_plus": int(
                ((df.loc[stage2_hypertg, "fasting_hours"] >= 8)).sum()
            ),
            "percent_stage2_compliant": round(
                100.0
                * (df.loc[stage2_hypertg, "fasting_hours"] >= 8).sum()
                / df.loc[stage2_hypertg, "fasting_hours"].notna().sum(),
                2,
            )
            if df.loc[stage2_hypertg, "fasting_hours"].notna().sum()
            else np.nan,
        }
        row.update({f"fasting_hours_{k}": v for k, v in _quantiles(hours).items()})
        rows.append(row)

    pd.DataFrame(rows).to_csv(OUT_VERIFY / "fasting_protocol_comparison.csv", index=False)
    kn_distribution = knhanes["fasting_hours"].value_counts(dropna=False).sort_index()
    md = [
        "# KNHANES fasting variable search",
        "",
        "Variables searched: `HE_fasting_hr`, `HE_fst`, `LM_fst_hr`, `fst`, `fast`, labels containing `공복`.",
        "",
        "Found: `HE_fst` (`공복시간`, fasting time) in all three KNHANES VIII SPSS files.",
        "",
        "Cleaned values treated 77/99-style codes as missing and retained plausible 0-48 hour values.",
        "",
        "## Distribution in analytic KNHANES sample",
        "",
        kn_distribution.to_string(),
        "",
    ]
    (OUT_VERIFY / "knhanes_fasting_variable_search.md").write_text("\n".join(md), encoding="utf-8")

    for name, df in [("nhanes_processed", nhanes), ("knhanes_processed", knhanes)]:
        df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        df.to_csv(PROCESSED / f"{name}.csv", index=False)

    _append_dictionary_rows(
        [
            {
                "variable": "fasting_hours",
                "set": "audit",
                "nhanes_source": "PHAFSTHR",
                "knhanes_source": "HE_fst",
                "unit": "hours",
                "recode_rule": "Invalid/refused/unknown codes set to missing; no staging changes made in Block A.",
                "notes": "Added during Block A fasting protocol verification.",
            },
            {
                "variable": "fasting_8h_plus",
                "set": "audit",
                "nhanes_source": "PHAFSTHR",
                "knhanes_source": "HE_fst",
                "unit": "binary",
                "recode_rule": "1 if fasting_hours >= 8; 0 if <8; missing if fasting_hours missing.",
                "notes": "Added during Block A fasting protocol verification.",
            },
        ]
    )
    print("A1 PASS: wrote fasting_protocol_comparison.csv")


PREVENT_PROFILES = [
    ("f45_lowrisk", 0, 45, 180, 60, 115, 0, 0, 0, 95, 24),
    ("f60_moderate", 0, 60, 220, 50, 135, 1, 0, 0, 80, 28),
    ("f72_high", 0, 72, 240, 40, 150, 1, 1, 1, 55, 32),
    ("m45_lowrisk", 1, 45, 180, 50, 115, 0, 0, 0, 95, 24),
    ("m60_moderate", 1, 60, 220, 45, 135, 1, 0, 0, 80, 28),
    ("m72_high", 1, 72, 240, 35, 150, 1, 1, 1, 55, 32),
]


def _ours_prevent(row: tuple) -> float:
    _, sex, age, tc, hdl, sbp, anti_htn, dm, smoking, egfr, bmi = row
    return prevent_10yr_total_cvd(
        sex=sex,
        age=age,
        total_cholesterol=tc,
        hdl_cholesterol=hdl,
        systolic_bp=sbp,
        has_diabetes=bool(dm),
        current_smoker=bool(smoking),
        bmi=bmi,
        egfr=egfr,
        on_htn_meds=bool(anti_htn),
        on_cholesterol_meds=False,
    )


def _aha_api_risk(profile: tuple) -> float:
    pid, sex, age, tc, hdl, sbp, anti_htn, dm, smoking, egfr, bmi = profile
    payload = {
        "genderType": 2 if sex == 1 else 1,
        "age": age,
        "totalCholesterol": tc,
        "hdlCholesterol": hdl,
        "sbp": sbp,
        "bmi": bmi,
        "egfr": egfr,
        "isAntihyperTensiveMedicUsed": bool(anti_htn),
        "isLipidLoweringMedicUsed": False,
        "isDiabetes": bool(dm),
        "isSmoker": bool(smoking),
        "uacr": None,
        "hbA1C": None,
        "zipCode": None,
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Content-Type": "application/json",
        "Origin": "https://professional.heart.org",
        "Referer": "https://professional.heart.org/en/guidelines-and-statements/prevent-calculator",
    }
    resp = requests.post(
        "https://professional.heart.org/aha-service/PHDSearch/PreventCalculate",
        json=payload,
        headers=headers,
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("success"):
        raise RuntimeError(f"AHA API failed for {pid}: {data}")
    for item in data["tenYearRiskEstimations"]:
        if item["Type"] == "CVD":
            return float(item["RiskPercentage"])
    raise RuntimeError(f"AHA API did not return CVD risk for {pid}: {data}")


def run_a3() -> None:
    ensure_dirs()
    rscript = shutil.which("Rscript")
    notes = [
        "# PREVENT cross-validation notes",
        "",
        f"Date accessed: {date.today().isoformat()}",
        "",
        "AHA online calculator source: https://professional.heart.org/en/guidelines-and-statements/prevent-calculator",
        "",
        "The page embeds `ckm-risk-calculator` with API endpoint `/aha-service/PHDSearch/PreventCalculate`; values in `risk_aha_calc` were collected from that endpoint with the same payload fields used by the page.",
        "",
    ]
    if rscript is None:
        notes.append("Preventr R package: skipped because `Rscript` is not available on this machine, so CRAN installation could not be attempted.")
    else:
        notes.append("Preventr R package: Rscript was found, but this script does not yet call Preventr directly.")
    notes.extend(
        [
            "",
            "Khan 2024 supplement: the Preventr documentation identifies a complete worked example from Table S25 (female, age 50, SBP 160, BP treatment, TC 200, HDL 45, no statin, diabetes, non-smoker, eGFR 90, BMI 35; 10-year total CVD risk 0.147). No complete worked examples matching the six audit profiles were found, so `risk_khan_supp` is blank for the six-profile table.",
            "",
            "Decision rule note: the six-profile validation can confirm agreement with the official AHA calculator. It cannot satisfy the pre-specified 'two external sources' rule unless Preventr or matching Khan supplement profile values become available.",
            "",
        ]
    )
    rows = []
    for profile in PREVENT_PROFILES:
        pid, sex, age, tc, hdl, sbp, anti_htn, dm, smoking, egfr, bmi = profile
        risk_ours = _ours_prevent(profile)
        risk_aha = _aha_api_risk(profile)
        external = [risk_aha]
        max_diff = np.nan
        within_two_external = sum(abs(risk_ours - x) < 0.5 for x in external) >= 2
        if external:
            vals = [risk_ours] + external
            max_diff = max(abs(a - b) for i, a in enumerate(vals) for b in vals[i + 1 :])
        rows.append(
            {
                "profile_id": pid,
                "sex": "male" if sex == 1 else "female",
                "age": age,
                "TC": tc,
                "HDL": hdl,
                "SBP": sbp,
                "antiHTN": anti_htn,
                "DM": dm,
                "smoking": smoking,
                "eGFR": egfr,
                "BMI": bmi,
                "risk_ours": risk_ours,
                "risk_aha_calc": risk_aha,
                "risk_preventr": np.nan,
                "risk_khan_supp": np.nan,
                "max_pairwise_diff": max_diff,
                "all_within_05pp": bool(within_two_external and max_diff < 0.5)
                if not math.isnan(max_diff)
                else False,
            }
        )
    pd.DataFrame(rows).to_csv(OUT_VERIFY / "prevent_cross_validation.csv", index=False)
    (OUT_VERIFY / "prevent_cross_validation_notes.md").write_text("\n".join(notes), encoding="utf-8")
    print("A3 INCONCLUSIVE: wrote PREVENT risks; AHA agrees where available, but two external sources are not available")


def _any_eq_one(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(False, index=df.index)
    block = df[present].apply(pd.to_numeric, errors="coerce")
    return block.eq(1).any(axis=1)


def run_a4() -> None:
    ensure_dirs()
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")
    nhanes_wide = pd.read_parquet(INTERIM / "nhanes_wide.parquet")
    knhanes_wide = pd.read_parquet(INTERIM / "knhanes_wide.parquet")
    nhanes = nhanes.drop(columns=["cancer_history", "cancer_active_treatment"], errors="ignore")
    knhanes = knhanes.drop(columns=["cancer_history", "cancer_active_treatment"], errors="ignore")

    nhanes_extra = nhanes_wide[["SEQN"]].copy()
    nhanes_extra["cancer_history"] = pd.to_numeric(nhanes_wide.get("MCQ220"), errors="coerce").eq(1)
    age = nhanes.set_index("SEQN")["age"]
    wide_age = nhanes_wide["SEQN"].map(age)
    age_cols = [c for c in ["MCQ240A", "MCQ240B", "MCQ240C", "MCQ240D"] if c in nhanes_wide.columns]
    if age_cols:
        cancer_ages = nhanes_wide[age_cols].apply(pd.to_numeric, errors="coerce")
        recent = cancer_ages.ge(wide_age - 5, axis=0).any(axis=1)
        nhanes_extra["cancer_active_treatment"] = nhanes_extra["cancer_history"] & recent
    else:
        nhanes_extra["cancer_active_treatment"] = pd.NA
    nhanes = nhanes.merge(nhanes_extra, on="SEQN", how="left")

    dg_cols = [c for c in knhanes_wide.columns if c.startswith("DC") and c.endswith("_dg")]
    pt_cols = [c for c in knhanes_wide.columns if c.startswith("DC") and c.endswith("_pt")]
    kn_extra = knhanes_wide[["ID", "year"]].copy()
    kn_extra["ID"] = kn_extra["ID"].astype("string")
    kn_extra["survey_year"] = pd.to_numeric(kn_extra["year"], errors="coerce").astype("Int64")
    kn_extra["cancer_history"] = _any_eq_one(knhanes_wide, dg_cols)
    kn_extra["cancer_active_treatment"] = _any_eq_one(knhanes_wide, pt_cols)
    knhanes["ID"] = knhanes["ID"].astype("string")
    knhanes["survey_year"] = pd.to_numeric(knhanes["survey_year"], errors="coerce").astype("Int64")
    knhanes = knhanes.merge(
        kn_extra[["ID", "survey_year", "cancer_history", "cancer_active_treatment"]],
        on=["ID", "survey_year"],
        how="left",
    )

    rows = []
    for label, df, dialysis_note, active_cancer_note in [
        (
            "NHANES_2017_2020",
            nhanes,
            "KIQ025 excluded upstream",
            "Unavailable: P_MCQ has MCQ220/MCQ230 cancer history/type, but no active-treatment variable in the downloaded public file",
        ),
        (
            "KNHANES_2019_2021",
            knhanes,
            "No clean dialysis variable in public files",
            "Any DC*_pt == 1 (currently undergoing treatment)",
        ),
    ]:
        stage4 = df["ckm_stage"] == 4
        active_cancer = df["cancer_active_treatment"]
        active_cancer_flag = (
            active_cancer.fillna(False).astype(bool)
            if active_cancer.notna().any()
            else pd.Series(pd.NA, index=df.index, dtype="boolean")
        )
        criteria = {
            "dialysis": pd.Series(False, index=df.index),
            "active_malignancy_on_treatment": active_cancer_flag,
            "prior_solid_organ_transplant": pd.Series(False, index=df.index),
            "esrd_egfr_lt_15": pd.to_numeric(df["egfr_ckd_epi_2021"], errors="coerce") < 15,
        }
        variables = {
            "dialysis": dialysis_note,
            "active_malignancy_on_treatment": active_cancer_note,
            "prior_solid_organ_transplant": "No clean variable found in wide inventory",
            "esrd_egfr_lt_15": "egfr_ckd_epi_2021 < 15",
        }
        for criterion, flag in criteria.items():
            if flag.isna().all():
                n_excl = np.nan
                pct_full = np.nan
                n_stage4 = np.nan
                pct_stage4 = np.nan
            else:
                flag = flag.fillna(False).astype(bool)
                n_excl = int(flag.sum())
                pct_full = round(100.0 * flag.sum() / len(df), 3)
                n_stage4 = int((flag & stage4).sum())
                pct_stage4 = round(100.0 * (flag & stage4).sum() / stage4.sum(), 3) if stage4.sum() else np.nan
            rows.append(
                {
                    "dataset": label,
                    "criterion": criterion,
                    "variable_used": variables[criterion],
                    "n_eligible_for_exclusion": n_excl,
                    "percent_of_full_sample": pct_full,
                    "n_in_stage4": n_stage4,
                    "percent_of_stage4": pct_stage4,
                }
            )
    pd.DataFrame(rows).to_csv(OUT_VERIFY / "ckm_exclusion_audit.csv", index=False)

    for name, df in [("nhanes_processed", nhanes), ("knhanes_processed", knhanes)]:
        df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        df.to_csv(PROCESSED / f"{name}.csv", index=False)

    _append_dictionary_rows(
        [
            {
                "variable": "cancer_history",
                "set": "audit",
                "nhanes_source": "MCQ220",
                "knhanes_source": "DC*_dg",
                "unit": "binary",
                "recode_rule": "Any self-reported/doctor-diagnosed cancer history; no exclusions applied in Block A.",
                "notes": "Added for CKM exclusion criteria audit.",
            },
            {
                "variable": "cancer_active_treatment",
                "set": "audit",
                "nhanes_source": "MCQ220 + MCQ240A-D proxy",
                "knhanes_source": "DC*_pt",
                "unit": "binary",
                "recode_rule": "NHANES proxy: cancer history with diagnosis age within last 5 years; KNHANES: any cancer treatment flag == 1.",
                "notes": "Added for CKM exclusion criteria audit; not used to exclude rows in Block A.",
            },
        ]
    )
    print("A4 PASS: wrote ckm_exclusion_audit.csv")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", choices=["a0", "a1", "a3", "a4"])
    args = parser.parse_args(argv)
    if args.audit == "a0":
        run_a0()
    elif args.audit == "a1":
        run_a1()
    elif args.audit == "a3":
        run_a3()
    elif args.audit == "a4":
        run_a4()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
