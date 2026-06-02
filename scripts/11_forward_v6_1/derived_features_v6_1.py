"""MetS component count (NCEP ATP III) and Gurka MetS-Z derived features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v5"))

from cardio_metabolic_v5 import merge_self_report_diabetes  # noqa: E402

# Gurka MJ et al. Metabolism 2014 — NHANES adult sex-stratified CFA equations (ages 20–64, pooled race).
# Structure: intercept + b_fpg*FPG + b_sbp*SBP + b_wc*WC - b_hdl*HDL + b_lntg*ln(TG)
NHANES_METS_Z = {
    "male": {"intercept": -7.981, "fpg": 0.011, "sbp": 0.009, "wc": 0.033, "hdl": 0.016, "lntg": 0.829},
    "female": {"intercept": -8.312, "fpg": 0.015, "sbp": 0.011, "wc": 0.038, "hdl": 0.014, "lntg": 0.726},
}

# JKMS 2019;34:e48 — Korean MetS severity (sex × age 20–39 vs 40–59).
KNHANES_METS_Z = {
    ("male", "20_39"): {"intercept": -8.7125, "fpg": 0.0176, "sbp": 0.0117, "wc": 0.0386, "hdl": 0.0172, "lntg": 0.7168},
    ("male", "40_59"): {"intercept": -8.2939, "fpg": 0.0126, "sbp": 0.0063, "wc": 0.0382, "hdl": 0.0210, "lntg": 0.8432},
    ("female", "20_39"): {"intercept": -8.7795, "fpg": 0.0248, "sbp": 0.0130, "wc": 0.0472, "hdl": 0.0159, "lntg": 0.6131},
    ("female", "40_59"): {"intercept": -7.5210, "fpg": 0.0156, "sbp": 0.0073, "wc": 0.0292, "hdl": 0.0207, "lntg": 0.9065},
}


def _is_male(sex: pd.Series) -> pd.Series:
    s = pd.to_numeric(sex, errors="coerce")
    return s == 1


def _waist_abnormal(waist: pd.Series, male: pd.Series, *, cohort: str, is_asian: pd.Series | None) -> pd.Series:
    w = pd.to_numeric(waist, errors="coerce")
    out = pd.Series(False, index=waist.index)
    if cohort.upper() == "KNHANES" and is_asian is not None:
        asian = pd.to_numeric(is_asian, errors="coerce").fillna(0) == 1
        out[male & asian] = w[male & asian] > 90
        out[~male & asian] = w[~male & asian] > 80
        out[male & ~asian] = w[male & ~asian] > 102
        out[~male & ~asian] = w[~male & ~asian] > 88
    else:
        out[male] = w[male] > 102
        out[~male] = w[~male] > 88
    return out & w.notna()


def _mets_z_row(
    wc: float,
    sbp: float,
    hdl: float,
    tg: float,
    fpg: float,
    coef: dict[str, float],
) -> float:
    if any(pd.isna(v) for v in (wc, sbp, hdl, tg, fpg)) or tg <= 0:
        return np.nan
    return (
        coef["intercept"]
        + coef["fpg"] * fpg
        + coef["sbp"] * sbp
        + coef["wc"] * wc
        - coef["hdl"] * hdl
        + coef["lntg"] * np.log(tg)
    )


def compute_mets_component_count(df: pd.DataFrame, cohort: str) -> tuple[pd.Series, pd.Series]:
    """NCEP ATP III component count (0–5) and fasting-missing indicator."""
    male = _is_male(df["sex"])
    is_asian = df["is_asian"] if "is_asian" in df.columns else None
    waist = pd.to_numeric(df["waist"], errors="coerce")
    tg = pd.to_numeric(df["triglycerides"], errors="coerce")
    hdl = pd.to_numeric(df["hdl"], errors="coerce")
    sbp = pd.to_numeric(df["sbp_mean"], errors="coerce")
    dbp = pd.to_numeric(df["dbp_mean"], errors="coerce")
    fg = pd.to_numeric(df["fasting_glucose"], errors="coerce")
    on_htn = pd.to_numeric(df.get("on_antihypertensive"), errors="coerce").fillna(0) == 1
    sr_dm = merge_self_report_diabetes(df, cohort)

    fasting_missing = fg.isna().astype(int)

    tg_high = tg >= 150
    hdl_low = (male & (hdl < 40)) | (~male & (hdl < 50))
    bp_high = (sbp >= 130) | (dbp >= 85) | on_htn
    waist_high = _waist_abnormal(waist, male, cohort=cohort, is_asian=is_asian)

    glucose_met = (fg >= 100) | (sr_dm == 1)
    glucose_met = glucose_met & fg.notna()
    # FG missing: glucose component = 0 (per spec)

    components = (
        waist_high.astype(int)
        + tg_high.fillna(0).astype(int)
        + hdl_low.fillna(0).astype(int)
        + bp_high.fillna(0).astype(int)
        + glucose_met.fillna(0).astype(int)
    )
    return components.astype(float), fasting_missing.astype(float)


def _apply_mets_z_coef(
    wc: pd.Series,
    sbp: pd.Series,
    hdl: pd.Series,
    tg: pd.Series,
    fg: pd.Series,
    mask: pd.Series,
    coef: dict[str, float],
) -> pd.Series:
    z = pd.Series(np.nan, index=wc.index, dtype="float64")
    ok = mask & wc.notna() & sbp.notna() & hdl.notna() & tg.notna() & fg.notna() & (tg > 0)
    if not ok.any():
        return z
    z.loc[ok] = (
        coef["intercept"]
        + coef["fpg"] * fg[ok]
        + coef["sbp"] * sbp[ok]
        + coef["wc"] * wc[ok]
        - coef["hdl"] * hdl[ok]
        + coef["lntg"] * np.log(tg[ok])
    )
    return z


def compute_mets_z_score(df: pd.DataFrame, cohort: str) -> tuple[pd.Series, pd.Series]:
    """Gurka MetS-Z; NaN when fasting glucose missing."""
    male = _is_male(df["sex"])
    wc = pd.to_numeric(df["waist"], errors="coerce")
    sbp = pd.to_numeric(df["sbp_mean"], errors="coerce")
    hdl = pd.to_numeric(df["hdl"], errors="coerce")
    tg = pd.to_numeric(df["triglycerides"], errors="coerce")
    fg = pd.to_numeric(df["fasting_glucose"], errors="coerce")
    age = pd.to_numeric(df["age"], errors="coerce")

    z = pd.Series(np.nan, index=df.index, dtype="float64")
    z_missing = fg.isna().astype(int)

    if cohort.upper() == "NHANES":
        z = _apply_mets_z_coef(wc, sbp, hdl, tg, fg, male, NHANES_METS_Z["male"])
        z_f = _apply_mets_z_coef(wc, sbp, hdl, tg, fg, ~male, NHANES_METS_Z["female"])
        z = z.combine_first(z_f)
    else:
        age_grp = np.where(age < 40, "20_39", "40_59")
        for is_m, sex_key in ((True, "male"), (False, "female")):
            for ag in ("20_39", "40_59"):
                coef = KNHANES_METS_Z[(sex_key, ag)]
                mask = (male == is_m) & (age_grp == ag)
                part = _apply_mets_z_coef(wc, sbp, hdl, tg, fg, mask, coef)
                z = z.combine_first(part)

    return z, z_missing.astype(float)


def verify_ratio_columns(df: pd.DataFrame, *, tol: float = 1e-4) -> list[str]:
    """Log mismatches if existing tg_hdl_ratio / non_hdl differ from recomputation."""
    logs: list[str] = []
    if "tg_hdl_ratio" in df.columns and "triglycerides" in df.columns and "hdl" in df.columns:
        tg = pd.to_numeric(df["triglycerides"], errors="coerce")
        hdl = pd.to_numeric(df["hdl"], errors="coerce")
        recomputed = tg / hdl.replace(0, np.nan)
        existing = pd.to_numeric(df["tg_hdl_ratio"], errors="coerce")
        diff = (existing - recomputed).abs()
        n_bad = int((diff > tol).sum())
        if n_bad:
            logs.append(f"tg_hdl_ratio mismatch > {tol}: n={n_bad}")
    if "non_hdl" in df.columns and "total_cholesterol" in df.columns and "hdl" in df.columns:
        tc = pd.to_numeric(df["total_cholesterol"], errors="coerce")
        hdl = pd.to_numeric(df["hdl"], errors="coerce")
        recomputed = tc - hdl
        existing = pd.to_numeric(df["non_hdl"], errors="coerce")
        diff = (existing - recomputed).abs()
        n_bad = int((diff > tol).sum())
        if n_bad:
            logs.append(f"non_hdl mismatch > {tol}: n={n_bad}")
    return logs


def enrich_v6_frame(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    out = df.copy()
    out["mets_component_count"], out["mets_fasting_missing"] = compute_mets_component_count(out, cohort)
    out["mets_z_score"], out["mets_z_missing"] = compute_mets_z_score(out, cohort)
    return out
