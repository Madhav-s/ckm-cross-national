"""
Derived-variable functions for the CKM cross-national pipeline.

Five public functions (all pure / side-effect-free):

    martin_hopkins_ldl(tc, hdl, tg)        - Martin et al. JAMA 2013
    ckd_epi_2021_egfr(scr, age, sex)       - Inker et al. NEJM 2021
    prevent_10yr_total_cvd(...)            - Khan et al. Circulation 2024 (base)
    kdigo_category(egfr, uacr)             - KDIGO 2024 heat map
    assign_ckm_stage(...)                  - Ndumele et al. Circulation 2023

Conventions
-----------
- sex coding: 0 = female, 1 = male (matches the harmonized analytic schema).
- All cholesterol, glucose, creatinine values in mg/dL.
- Blood pressure in mmHg; BMI in kg/m^2; eGFR in mL/min/1.73 m^2; UACR in mg/g.
- Functions return NaN (float) when inputs are missing or fall outside the
  supported range. Nothing is silently substituted; nothing is rounded.
- Boolean clinical flags accept None / NaN (treated as "unknown" -> False
  for staging, unless documented otherwise).

References
----------
- Martin SS et al. JAMA 2013;310(19):2061-2068. 180-cell table reproduced
  verbatim from the CRAN LDLcalc R package (R/sysdata.rda::dfCell180),
  cross-checked against the original publication.
- Inker LA et al. NEJM 2021;385:1737-1749. CKD-EPI 2021 race-free creatinine
  equation, eq. 5.
- Khan SS et al. Circulation 2024;149(5):430-449. AHA PREVENT base equations.
  Coefficients ported verbatim from the published equations and
  cross-validated against pyprevent v0.1.5 (Hegstrom 2024).
- KDIGO 2024 CKD Evaluation and Management Guideline (heat map).
- Ndumele CE et al. Circulation 2023;148:1606-1635. CKM staging framework.
"""

from __future__ import annotations

import math
from typing import Optional


# ===========================================================================
# 1. Martin-Hopkins LDL (180-cell adjustable factor; Martin et al. JAMA 2013)
# ===========================================================================
#
# 30 triglyceride strata (rows) x 6 non-HDL-C strata (cols) = 180 cells.
# Values reproduce dfCell180 from the CRAN LDLcalc package; that table in
# turn reproduces Figure 2 of Martin et al. JAMA 2013. Row 29 ("400-13975")
# is the extended Martin-Hopkins factor used when TG >= 400 mg/dL (Sajja
# et al. extension; flagged separately at call site).

TG_STRATA_180 = [
    (7, 49),     (50, 56),    (57, 61),    (62, 66),    (67, 71),
    (72, 75),    (76, 79),    (80, 83),    (84, 87),    (88, 92),
    (93, 96),    (97, 100),   (101, 105),  (106, 110),  (111, 115),
    (116, 120),  (121, 126),  (127, 132),  (133, 138),  (139, 146),
    (147, 154),  (155, 163),  (164, 173),  (174, 185),  (186, 201),
    (202, 220),  (221, 247),  (248, 292),  (293, 399),  (400, 13975),
]

NONHDL_STRATA_180 = [
    (0, 99),     (100, 129),  (130, 159),  (160, 189),  (190, 219),
    (220, 99999),
]

ADJ_FACTOR_180 = [
    [ 3.5,  3.4,  3.3,  3.3,  3.2,  3.1],   # 7-49
    [ 4.0,  3.9,  3.7,  3.6,  3.6,  3.4],   # 50-56
    [ 4.3,  4.1,  4.0,  3.9,  3.8,  3.6],   # 57-61
    [ 4.5,  4.3,  4.1,  4.0,  3.9,  3.9],   # 62-66
    [ 4.7,  4.4,  4.3,  4.2,  4.1,  3.9],   # 67-71
    [ 4.8,  4.6,  4.4,  4.2,  4.2,  4.1],   # 72-75
    [ 4.9,  4.6,  4.5,  4.3,  4.3,  4.2],   # 76-79
    [ 5.0,  4.8,  4.6,  4.4,  4.3,  4.2],   # 80-83
    [ 5.1,  4.8,  4.6,  4.5,  4.4,  4.3],   # 84-87
    [ 5.2,  4.9,  4.7,  4.6,  4.4,  4.3],   # 88-92
    [ 5.3,  5.0,  4.8,  4.7,  4.5,  4.4],   # 93-96
    [ 5.4,  5.1,  4.8,  4.7,  4.5,  4.3],   # 97-100
    [ 5.5,  5.2,  5.0,  4.7,  4.6,  4.5],   # 101-105
    [ 5.6,  5.3,  5.0,  4.8,  4.6,  4.5],   # 106-110
    [ 5.7,  5.4,  5.1,  4.9,  4.7,  4.5],   # 111-115
    [ 5.8,  5.5,  5.2,  5.0,  4.8,  4.6],   # 116-120
    [ 6.0,  5.5,  5.3,  5.0,  4.8,  4.6],   # 121-126
    [ 6.1,  5.7,  5.3,  5.1,  4.9,  4.7],   # 127-132
    [ 6.2,  5.8,  5.4,  5.2,  5.0,  4.7],   # 133-138
    [ 6.3,  5.9,  5.6,  5.3,  5.0,  4.8],   # 139-146
    [ 6.5,  6.0,  5.7,  5.4,  5.1,  4.8],   # 147-154
    [ 6.7,  6.2,  5.8,  5.4,  5.2,  4.9],   # 155-163
    [ 6.8,  6.3,  5.9,  5.5,  5.3,  5.0],   # 164-173
    [ 7.0,  6.5,  6.0,  5.7,  5.4,  5.1],   # 174-185
    [ 7.3,  6.7,  6.2,  5.8,  5.5,  5.2],   # 186-201
    [ 7.6,  6.9,  6.4,  6.0,  5.6,  5.3],   # 202-220
    [ 8.0,  7.2,  6.6,  6.2,  5.9,  5.4],   # 221-247
    [ 8.5,  7.6,  7.0,  6.5,  6.1,  5.6],   # 248-292
    [ 9.5,  8.3,  7.5,  7.0,  6.5,  5.9],   # 293-399
    [11.9, 10.0,  8.8,  8.1,  7.5,  6.7],   # 400-13975 (extended)
]


def _is_missing(x) -> bool:
    if x is None:
        return True
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def _find_stratum(value: float, strata: list[tuple[float, float]]) -> Optional[int]:
    for i, (lo, hi) in enumerate(strata):
        if lo <= value <= hi:
            return i
    return None


def martin_hopkins_adjustable_factor(non_hdl: float, tg: float) -> Optional[float]:
    """Return the published Martin-Hopkins adjustable factor for the input strata.

    Returns None if non_hdl or tg are out of the supported domain.
    """
    if _is_missing(non_hdl) or _is_missing(tg):
        return None
    row = _find_stratum(tg, TG_STRATA_180)
    col = _find_stratum(non_hdl, NONHDL_STRATA_180)
    if row is None or col is None:
        return None
    return ADJ_FACTOR_180[row][col]


def martin_hopkins_ldl(tc: float, hdl: float, tg: float) -> float:
    """LDL-C in mg/dL via the Martin-Hopkins 180-cell adjustable-factor table.

    LDL = TC - HDL - TG / adjustable_factor

    Parameters
    ----------
    tc  : total cholesterol, mg/dL
    hdl : HDL cholesterol, mg/dL
    tg  : triglycerides, mg/dL

    Returns NaN if any input is missing/non-positive, if non-HDL-C is negative,
    or if TG falls outside [7, 13975] mg/dL.
    """
    for v in (tc, hdl, tg):
        if _is_missing(v) or float(v) <= 0:
            return float("nan")
    non_hdl = float(tc) - float(hdl)
    if non_hdl < 0:
        return float("nan")
    factor = martin_hopkins_adjustable_factor(non_hdl, tg)
    if factor is None:
        return float("nan")
    return non_hdl - float(tg) / factor


# ===========================================================================
# 2. CKD-EPI 2021 race-free eGFR (Inker et al. NEJM 2021)
# ===========================================================================

def ckd_epi_2021_egfr(scr: float, age: float, sex: int) -> float:
    """eGFR (mL/min/1.73 m^2) from the 2021 CKD-EPI race-free creatinine equation.

    eGFR = 142 * min(Scr/k, 1)^alpha * max(Scr/k, 1)^-1.200 *
           0.9938^age * (1.012 if female)

    k     = 0.7 (female) or 0.9 (male)
    alpha = -0.241 (female) or -0.302 (male)

    Parameters
    ----------
    scr : serum creatinine, mg/dL
    age : age in years
    sex : 0 = female, 1 = male

    Returns NaN if inputs are missing or out of plausible range
    (scr <= 0, age < 0 or > 120, or sex not in {0, 1}).
    """
    if _is_missing(scr) or _is_missing(age) or _is_missing(sex):
        return float("nan")
    scr = float(scr)
    age = float(age)
    try:
        sex_i = int(sex)
    except (TypeError, ValueError):
        return float("nan")
    if scr <= 0 or age < 0 or age > 120 or sex_i not in (0, 1):
        return float("nan")
    if sex_i == 0:
        kappa, alpha, sex_mult = 0.7, -0.241, 1.012
    else:
        kappa, alpha, sex_mult = 0.9, -0.302, 1.000
    ratio = scr / kappa
    return (
        142.0
        * (min(ratio, 1.0) ** alpha)
        * (max(ratio, 1.0) ** -1.200)
        * (0.9938 ** age)
        * sex_mult
    )


def ckd_epi_2009_egfr(
    scr: float, age: float, sex: int, *, black: bool = False
) -> float:
    """eGFR (mL/min/1.73 m²) via CKD-EPI 2009 creatinine equation (Levey et al.).

    Uses the 2009 coefficients with optional African-American multiplier (1.159).
    KNHANES rows pass black=False (no RIDRETH3 analogue).
    """
    if _is_missing(scr) or _is_missing(age) or _is_missing(sex):
        return float("nan")
    scr = float(scr)
    age = float(age)
    try:
        sex_i = int(sex)
    except (TypeError, ValueError):
        return float("nan")
    if scr <= 0 or age < 0 or age > 120 or sex_i not in (0, 1):
        return float("nan")
    if sex_i == 0:
        kappa, alpha, base = 0.7, -0.329, 144.0
    else:
        kappa, alpha, base = 0.9, -0.411, 141.0
    ratio = scr / kappa
    egfr = (
        base
        * (min(ratio, 1.0) ** alpha)
        * (max(ratio, 1.0) ** -1.209)
        * (0.993 ** age)
    )
    if sex_i == 0:
        egfr *= 1.018
    if black:
        egfr *= 1.159
    return float(egfr)


def mdrd_egfr(
    scr: float, age: float, sex: int, *, black: bool = False
) -> float:
    """4-variable MDRD eGFR (IDMS-traceable coefficients), mL/min/1.73 m²."""
    if _is_missing(scr) or _is_missing(age) or _is_missing(sex):
        return float("nan")
    scr = float(scr)
    age = float(age)
    try:
        sex_i = int(sex)
    except (TypeError, ValueError):
        return float("nan")
    if scr <= 0 or age < 0 or age > 120 or sex_i not in (0, 1):
        return float("nan")
    egfr = 175.0 * (scr ** -1.154) * (age ** -0.203)
    if sex_i == 0:
        egfr *= 0.742
    if black:
        egfr *= 1.212
    return float(egfr)


# ===========================================================================
# 3. AHA PREVENT 10-year total CVD (Khan et al. Circulation 2024, base model)
# ===========================================================================
#
# Base-model coefficients verbatim from the AHA published equations and the
# pyprevent v0.1.5 reference implementation (Hegstrom 2024). No optional
# extensions (HbA1c, UACR, SDI). Domains follow the published model:
# age 30-79, TC 130-320, HDL 20-100, SBP 90-200, BMI 18.5-39.9, eGFR 15-140.

_PREVENT_COVARIATES_10YR_CVD = {
    "female": dict(
        constant=-3.307728,
        diabetes_factor=0.8667604,
        smoker_factor=0.5360739,
        htn_meds_factor=0.3151672,
        cholesterol_meds_factor=-0.1477655,
        age_adjustment_factor=0.7939329,
        age_squared_factor=0.0,
        cholesterol_base_multiplier=0.02586,
        total_cholesterol_diff_factor=0.0305239,
        hdl_cholesterol_diff_factor=-0.1606857,
        systolic_bp_min_factor=-0.2394003,
        systolic_bp_max_factor=0.3600781,
        egfr_min_factor=0.6045917,
        egfr_max_factor=0.0433769,
        htn_meds_systolic_bp_max_factor=-0.0663612,
        cholesterol_meds_cholesterol_diff_factor=0.1197879,
        age_adjustment_cholesterol_diff_factor=-0.0819715,
        age_adjustment_hdl_cholesterol_diff_factor=0.0306769,
        age_adjustment_systolic_bp_max_factor=-0.0946348,
        diabetes_age_factor=-0.27057,
        smoker_age_factor=-0.078715,
        bmi_min_factor=0.0,
        age_min_egfr_factor=-0.1637806,
        bmi_max_factor=0.0,
        age_bmi_max_factor=0.0,
    ),
    "male": dict(
        constant=-3.031168,
        diabetes_factor=0.7692857,
        smoker_factor=0.4386871,
        htn_meds_factor=0.288879,
        cholesterol_meds_factor=-0.1337349,
        age_adjustment_factor=0.7688528,
        age_squared_factor=0.0,
        cholesterol_base_multiplier=0.02586,
        total_cholesterol_diff_factor=0.0736174,
        hdl_cholesterol_diff_factor=-0.0954431,
        systolic_bp_min_factor=-0.4347345,
        systolic_bp_max_factor=0.3362658,
        egfr_min_factor=0.5378979,
        egfr_max_factor=0.0164827,
        htn_meds_systolic_bp_max_factor=-0.0475924,
        cholesterol_meds_cholesterol_diff_factor=0.150273,
        age_adjustment_cholesterol_diff_factor=-0.0517874,
        age_adjustment_hdl_cholesterol_diff_factor=0.0191169,
        age_adjustment_systolic_bp_max_factor=-0.1049477,
        diabetes_age_factor=-0.2251948,
        smoker_age_factor=-0.0895067,
        bmi_min_factor=0.0,
        age_min_egfr_factor=-0.1543702,
        bmi_max_factor=0.0,
        age_bmi_max_factor=0.0,
    ),
}


def prevent_10yr_total_cvd(
    *,
    sex: int,
    age: float,
    total_cholesterol: float,
    hdl_cholesterol: float,
    systolic_bp: float,
    has_diabetes: bool,
    current_smoker: bool,
    bmi: float,
    egfr: float,
    on_htn_meds: bool,
    on_cholesterol_meds: bool,
) -> float:
    """AHA PREVENT 10-year total CVD risk (Khan 2024), base model.

    Returns risk as a percentage (0-100). NaN if any required input is missing
    or out of the model's supported range
    (age 30-79, TC 130-320, HDL 20-100, SBP 90-200, BMI 18.5-39.9, eGFR 15-140).

    sex: 0 = female, 1 = male
    """
    if _is_missing(sex):
        return float("nan")
    try:
        sex_i = int(sex)
    except (TypeError, ValueError):
        return float("nan")
    if sex_i not in (0, 1):
        return float("nan")

    numeric_inputs = (
        age,
        total_cholesterol,
        hdl_cholesterol,
        systolic_bp,
        bmi,
        egfr,
    )
    if any(_is_missing(v) for v in numeric_inputs):
        return float("nan")
    age = float(age)
    total_cholesterol = float(total_cholesterol)
    hdl_cholesterol = float(hdl_cholesterol)
    systolic_bp = float(systolic_bp)
    bmi = float(bmi)
    egfr = float(egfr)

    if not (30.0 <= age <= 79.0):
        return float("nan")
    if not (130.0 <= total_cholesterol <= 320.0):
        return float("nan")
    if not (20.0 <= hdl_cholesterol <= 100.0):
        return float("nan")
    if not (90.0 <= systolic_bp <= 200.0):
        return float("nan")
    if not (18.5 <= bmi <= 39.9):
        return float("nan")
    if not (15.0 <= egfr <= 140.0):
        return float("nan")

    co = _PREVENT_COVARIATES_10YR_CVD["female" if sex_i == 0 else "male"]
    chol_diff = total_cholesterol - hdl_cholesterol
    adj_age = (age - 55.0) / 10.0
    adj_age_sq = adj_age * adj_age
    sbp_max_adj = (max(systolic_bp, 110.0) - 130.0) / 20.0
    sbp_min_adj = (min(systolic_bp, 110.0) - 110.0) / 20.0
    chol_diff_factor = co["cholesterol_base_multiplier"] * chol_diff - 3.5
    hdl_diff_factor = (
        co["cholesterol_base_multiplier"] * hdl_cholesterol - 1.3
    ) / 0.3
    egfr_min_adj = (min(egfr, 60.0) - 60.0) / -15.0
    egfr_max_adj = (max(egfr, 60.0) - 90.0) / -15.0
    bmi_min_adj = (min(bmi, 30.0) - 25.0) / 5.0
    bmi_max_adj = (max(bmi, 30.0) - 30.0) / 5.0

    has_diabetes = bool(has_diabetes) if not _is_missing(has_diabetes) else False
    current_smoker = bool(current_smoker) if not _is_missing(current_smoker) else False
    on_htn_meds = bool(on_htn_meds) if not _is_missing(on_htn_meds) else False
    on_cholesterol_meds = (
        bool(on_cholesterol_meds) if not _is_missing(on_cholesterol_meds) else False
    )

    terms = [
        co["constant"],
        co["age_adjustment_factor"] * adj_age,
        co["age_squared_factor"] * adj_age_sq,
        co["total_cholesterol_diff_factor"] * chol_diff_factor,
        co["hdl_cholesterol_diff_factor"] * hdl_diff_factor,
        co["systolic_bp_min_factor"] * sbp_min_adj,
        co["systolic_bp_max_factor"] * sbp_max_adj,
        co["diabetes_factor"] if has_diabetes else 0.0,
        co["smoker_factor"] if current_smoker else 0.0,
        co["egfr_min_factor"] * egfr_min_adj,
        co["egfr_max_factor"] * egfr_max_adj,
        co["htn_meds_factor"] if on_htn_meds else 0.0,
        co["cholesterol_meds_factor"] if on_cholesterol_meds else 0.0,
        (
            co["htn_meds_systolic_bp_max_factor"] * sbp_max_adj
            if on_htn_meds
            else 0.0
        ),
        (
            co["cholesterol_meds_cholesterol_diff_factor"] * chol_diff_factor
            if on_cholesterol_meds
            else 0.0
        ),
        co["age_adjustment_cholesterol_diff_factor"] * adj_age * chol_diff_factor,
        co["age_adjustment_hdl_cholesterol_diff_factor"]
        * adj_age
        * (co["cholesterol_base_multiplier"] * hdl_cholesterol - 1.3)
        / 0.3,
        co["age_adjustment_systolic_bp_max_factor"] * adj_age * sbp_max_adj,
        co["diabetes_age_factor"] * adj_age if has_diabetes else 0.0,
        co["smoker_age_factor"] * adj_age if current_smoker else 0.0,
        co["age_min_egfr_factor"] * adj_age * egfr_min_adj,
        co["bmi_min_factor"] * bmi_min_adj,
        co["bmi_max_factor"] * bmi_max_adj,
        co["age_bmi_max_factor"] * adj_age * bmi_max_adj,
    ]
    lp = sum(terms)
    return 100.0 * math.exp(lp) / (1.0 + math.exp(lp))


# ===========================================================================
# 4. KDIGO 2024 heat map: eGFR category x albuminuria category -> risk band
# ===========================================================================

def kdigo_egfr_category(egfr: float) -> Optional[str]:
    """G1..G5 per KDIGO eGFR thresholds. Returns None if missing."""
    if _is_missing(egfr):
        return None
    egfr = float(egfr)
    if egfr >= 90.0:
        return "G1"
    if egfr >= 60.0:
        return "G2"
    if egfr >= 45.0:
        return "G3a"
    if egfr >= 30.0:
        return "G3b"
    if egfr >= 15.0:
        return "G4"
    return "G5"


def kdigo_albuminuria_category(uacr: float) -> Optional[str]:
    """A1..A3 per KDIGO albuminuria thresholds (mg/g). Returns None if missing."""
    if _is_missing(uacr):
        return None
    uacr = float(uacr)
    if uacr < 30.0:
        return "A1"
    if uacr <= 300.0:
        return "A2"
    return "A3"


_KDIGO_HEATMAP = {
    ("G1", "A1"): "low",       ("G1", "A2"): "moderate",   ("G1", "A3"): "high",
    ("G2", "A1"): "low",       ("G2", "A2"): "moderate",   ("G2", "A3"): "high",
    ("G3a", "A1"): "moderate", ("G3a", "A2"): "high",      ("G3a", "A3"): "very high",
    ("G3b", "A1"): "high",     ("G3b", "A2"): "very high", ("G3b", "A3"): "very high",
    ("G4", "A1"): "very high", ("G4", "A2"): "very high",  ("G4", "A3"): "very high",
    ("G5", "A1"): "very high", ("G5", "A2"): "very high",  ("G5", "A3"): "very high",
}


def kdigo_category(egfr: float, uacr: float) -> Optional[str]:
    """KDIGO 2024 risk category: 'low' / 'moderate' / 'high' / 'very high'.

    Returns None if either input is missing.
    """
    g = kdigo_egfr_category(egfr)
    a = kdigo_albuminuria_category(uacr)
    if g is None or a is None:
        return None
    return _KDIGO_HEATMAP[(g, a)]


# ===========================================================================
# 5. CKM stage assignment (Ndumele et al. Circulation 2023)
# ===========================================================================
#
# Stage 0 - no CKM risk factors
# Stage 1 - excess / dysfunctional adiposity (high BMI/waist OR prediabetes)
# Stage 2 - metabolic risk factors and/or moderate-to-high-risk CKD
#           (diabetes, hypertension, hyperTG >=135 mg/dL, mod CKD)
# Stage 3 - high predicted CVD risk (PREVENT >= 20%) OR very-high-risk CKD
# Stage 4 - clinical CVD (MI / angina / stroke / CHD / HF)

# Pre-registered Asian-specific thresholds (AHA CKM):
#   BMI    >= 23  kg/m^2  for Asian
#   Waist  >= 80   cm female,  >= 90 cm male  for Asian
# Standard thresholds:
#   BMI    >= 25  kg/m^2
#   Waist  >= 88  cm female,  >= 102 cm male

PREDIABETES_HBA1C_LOW = 5.7
PREDIABETES_HBA1C_HIGH = 6.4
PREDIABETES_FG_LOW = 100.0
PREDIABETES_FG_HIGH = 125.0
HYPERTG_THRESHOLD = 135.0
PREVENT_STAGE3_THRESHOLD = 20.0


def _flag_true(x) -> bool:
    if _is_missing(x):
        return False
    return bool(x)


def _has_excess_adiposity(bmi, waist, sex, is_asian: bool) -> bool:
    if is_asian:
        bmi_threshold = 23.0
        waist_threshold = 80.0 if sex == 0 else 90.0
    else:
        bmi_threshold = 25.0
        waist_threshold = 88.0 if sex == 0 else 102.0
    bmi_flag = (not _is_missing(bmi)) and float(bmi) >= bmi_threshold
    waist_flag = (not _is_missing(waist)) and float(waist) >= waist_threshold
    return bmi_flag or waist_flag


def _has_prediabetes(hba1c, fasting_glucose) -> bool:
    if not _is_missing(hba1c) and PREDIABETES_HBA1C_LOW <= float(hba1c) <= PREDIABETES_HBA1C_HIGH:
        return True
    if (
        not _is_missing(fasting_glucose)
        and PREDIABETES_FG_LOW <= float(fasting_glucose) <= PREDIABETES_FG_HIGH
    ):
        return True
    return False


def _has_hypertriglyceridemia(tg) -> bool:
    if _is_missing(tg):
        return False
    return float(tg) >= HYPERTG_THRESHOLD


def assign_ckm_stage(
    *,
    sex: int,
    is_asian: bool,
    bmi: Optional[float] = None,
    waist: Optional[float] = None,
    hba1c: Optional[float] = None,
    fasting_glucose: Optional[float] = None,
    triglycerides: Optional[float] = None,
    has_diabetes: Optional[bool] = None,
    has_hypertension: Optional[bool] = None,
    egfr: Optional[float] = None,
    uacr: Optional[float] = None,
    has_mi: Optional[bool] = None,
    has_angina: Optional[bool] = None,
    has_stroke: Optional[bool] = None,
    has_chd: Optional[bool] = None,
    has_hf: Optional[bool] = None,
    prevent_10yr_risk: Optional[float] = None,
) -> Optional[int]:
    """Assign CKM stage 0-4 per Ndumele et al. Circulation 2023.

    Returns None if `sex` or `is_asian` cannot be resolved.

    Pre-registered protocol decisions:
    - Asian-specific BMI (>=23) and waist (>=80 F / >=90 M) thresholds apply
      to is_asian=True (NHANES RIDRETH3==6 + all KNHANES).
    - Stage 3 cut for high predicted risk: PREVENT >= 20% (primary).
    - Stage 4 captures any self-reported MI, angina, stroke, CHD, or HF.
    """
    if _is_missing(sex):
        return None
    try:
        sex_i = int(sex)
    except (TypeError, ValueError):
        return None
    if sex_i not in (0, 1):
        return None
    if _is_missing(is_asian):
        return None
    is_asian = bool(is_asian)

    # ---- Stage 4: clinical CVD --------------------------------------------
    if any(_flag_true(x) for x in (has_mi, has_angina, has_stroke, has_chd, has_hf)):
        return 4

    # ---- Stage 3: PREVENT >= 20% OR very-high-risk CKD --------------------
    if not _is_missing(prevent_10yr_risk) and float(prevent_10yr_risk) >= PREVENT_STAGE3_THRESHOLD:
        return 3
    kdigo = kdigo_category(egfr, uacr)
    if kdigo == "very high":
        return 3
    # Severe albuminuria alone (A3) -> Stage 3 per Ndumele 2023.
    if kdigo_albuminuria_category(uacr) == "A3":
        return 3

    # ---- Stage 2: metabolic RF / moderate-to-high CKD ---------------------
    has_dm = _flag_true(has_diabetes)
    has_htn = _flag_true(has_hypertension)
    has_hypertg = _has_hypertriglyceridemia(triglycerides)
    has_mod_high_ckd = kdigo in ("moderate", "high")
    if has_dm or has_htn or has_hypertg or has_mod_high_ckd:
        return 2

    # ---- Stage 1: excess adiposity OR prediabetes -------------------------
    if _has_excess_adiposity(bmi, waist, sex_i, is_asian):
        return 1
    if _has_prediabetes(hba1c, fasting_glucose):
        return 1

    # ---- Stage 0 ----------------------------------------------------------
    return 0


def assign_ckm_stage_option_b(
    *,
    sex: int,
    is_asian: bool,
    bmi: Optional[float] = None,
    waist: Optional[float] = None,
    hba1c: Optional[float] = None,
    fasting_glucose: Optional[float] = None,
    triglycerides: Optional[float] = None,
    has_diabetes: Optional[bool] = None,
    has_hypertension: Optional[bool] = None,
    egfr: Optional[float] = None,
    uacr: Optional[float] = None,
    has_mi: Optional[bool] = None,
    has_angina: Optional[bool] = None,
    has_stroke: Optional[bool] = None,
    has_chd: Optional[bool] = None,
    has_hf: Optional[bool] = None,
    prevent_10yr_risk: Optional[float] = None,
) -> Optional[int]:
    """CKM stage 0-4: Option B cross-national label (KDIGO very-high Stage 3 only).

    PREVENT >= 20% and standalone A3 albuminuria do NOT assign Stage 3.
    `prevent_10yr_risk` is accepted for API parity but not used for staging.
    """
    if _is_missing(sex):
        return None
    try:
        sex_i = int(sex)
    except (TypeError, ValueError):
        return None
    if sex_i not in (0, 1):
        return None
    if _is_missing(is_asian):
        return None
    is_asian = bool(is_asian)

    if any(_flag_true(x) for x in (has_mi, has_angina, has_stroke, has_chd, has_hf)):
        return 4

    kdigo = kdigo_category(egfr, uacr)
    if kdigo == "very high":
        return 3

    has_dm = _flag_true(has_diabetes)
    has_htn = _flag_true(has_hypertension)
    has_hypertg = _has_hypertriglyceridemia(triglycerides)
    has_mod_high_ckd = kdigo in ("moderate", "high")
    if has_dm or has_htn or has_hypertg or has_mod_high_ckd:
        return 2

    if _has_excess_adiposity(bmi, waist, sex_i, is_asian):
        return 1
    if _has_prediabetes(hba1c, fasting_glucose):
        return 1

    return 0


# ===========================================================================
# Forward v2 derived features
# ===========================================================================


def homa_ir(insulin_uU_mL: Optional[float], glucose_mg_dL: Optional[float]) -> float:
    """HOMA-IR = insulin (uU/mL) * glucose (mg/dL) / 405."""
    if _is_missing(insulin_uU_mL) or _is_missing(glucose_mg_dL):
        return float("nan")
    ins = float(insulin_uU_mL)
    glu = float(glucose_mg_dL)
    if ins <= 0 or glu <= 0:
        return float("nan")
    return ins * glu / 405.0


def bp_variability(readings: list[Optional[float]]) -> tuple[float, float]:
    """Return (sd, range) over valid non-zero oscillometric readings."""
    vals = [float(v) for v in readings if not _is_missing(v) and float(v) > 0]
    if len(vals) < 2:
        return float("nan"), float("nan")
    import statistics

    sd = float(statistics.pstdev(vals))
    return sd, float(max(vals) - min(vals))


def waist_height_ratio(waist_cm: Optional[float], height_cm: Optional[float]) -> float:
    if _is_missing(waist_cm) or _is_missing(height_cm):
        return float("nan")
    h = float(height_cm)
    w = float(waist_cm)
    if h <= 0:
        return float("nan")
    return w / h
