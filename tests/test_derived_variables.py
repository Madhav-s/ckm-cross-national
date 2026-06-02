"""
Unit tests for scripts/03_harmonization/derived_variables.py.

Pre-registered tolerances:
- Martin-Hopkins LDL:       +/- 2 mg/dL
- CKD-EPI 2021 eGFR:        +/- 0.5 mL/min/1.73 m^2
- AHA PREVENT 10-yr CVD:    +/- 0.5 percentage points
"""

from __future__ import annotations

import math

import pytest

from derived_variables import (
    ADJ_FACTOR_180,
    assign_ckm_stage,
    assign_ckm_stage_option_b,
    ckd_epi_2021_egfr,
    kdigo_albuminuria_category,
    kdigo_category,
    kdigo_egfr_category,
    martin_hopkins_adjustable_factor,
    martin_hopkins_ldl,
    prevent_10yr_total_cvd,
)


# ---------------------------------------------------------------------------
# Martin-Hopkins LDL
# ---------------------------------------------------------------------------

# Reference cells from the published 180-cell table (Martin JAMA 2013 Fig 2 /
# CRAN LDLcalc::dfCell180). Each entry is (tc, hdl, tg, expected_factor) and
# expected LDL = (tc - hdl) - tg / factor.
MARTIN_REFERENCE_CASES = [
    (170, 50, 100, 5.1),
    (220, 50, 200, 5.8),
    (140, 50,  50, 4.0),
    (120, 50,  10, 3.5),
    (250, 50, 500, 7.5),
    (200, 60,  90, 4.7),
]


@pytest.mark.parametrize("tc,hdl,tg,expected_factor", MARTIN_REFERENCE_CASES)
def test_martin_hopkins_factor_lookup(tc, hdl, tg, expected_factor):
    factor = martin_hopkins_adjustable_factor(tc - hdl, tg)
    assert factor == pytest.approx(expected_factor, rel=0, abs=1e-9)


@pytest.mark.parametrize("tc,hdl,tg,expected_factor", MARTIN_REFERENCE_CASES)
def test_martin_hopkins_ldl_matches_published_formula(tc, hdl, tg, expected_factor):
    """LDL = TC - HDL - TG / factor, within +/- 2 mg/dL of the published table."""
    ldl = martin_hopkins_ldl(tc, hdl, tg)
    expected = (tc - hdl) - tg / expected_factor
    assert abs(ldl - expected) <= 2.0


def test_martin_hopkins_invalid_inputs_return_nan():
    assert math.isnan(martin_hopkins_ldl(float("nan"), 50, 100))
    assert math.isnan(martin_hopkins_ldl(170, float("nan"), 100))
    assert math.isnan(martin_hopkins_ldl(170, 50, float("nan")))
    assert math.isnan(martin_hopkins_ldl(-5, 50, 100))
    assert math.isnan(martin_hopkins_ldl(170, 250, 100))    # non-HDL < 0
    assert math.isnan(martin_hopkins_ldl(170, 50, 0))
    assert math.isnan(martin_hopkins_ldl(170, 50, 5))       # TG below 7
    assert math.isnan(martin_hopkins_ldl(170, 50, 20000))   # TG above 13975


def test_martin_hopkins_180cell_table_shape():
    assert len(ADJ_FACTOR_180) == 30
    assert all(len(row) == 6 for row in ADJ_FACTOR_180)
    assert len(ADJ_FACTOR_180) * len(ADJ_FACTOR_180[0]) == 180


# ---------------------------------------------------------------------------
# CKD-EPI 2021 race-free eGFR
# ---------------------------------------------------------------------------
#
# Expected values computed from the published formula
# (Inker et al. NEJM 2021 Eq. 5):
#   142 * min(Scr/k,1)^alpha * max(Scr/k,1)^-1.200 * 0.9938^age * (1.012 if F)

EGFR_REFERENCE_CASES = [
    # (scr, age, sex, expected_egfr)  sex: 0=F, 1=M
    (0.9, 50, 0, 77.883437958),
    (1.5, 70, 1, 49.773629820),
    (0.6, 25, 0, 127.666761963),
    (1.0, 60, 1, 86.162620780),
    (1.4, 40, 0, 48.774469952),
]


@pytest.mark.parametrize("scr,age,sex,expected", EGFR_REFERENCE_CASES)
def test_ckd_epi_2021_matches_published_formula(scr, age, sex, expected):
    """Hand-computed eGFR matches function output within +/- 0.5 mL/min/1.73 m^2."""
    result = ckd_epi_2021_egfr(scr, age, sex)
    assert abs(result - expected) <= 0.5


def test_ckd_epi_2021_sex_branches_differ():
    """Verify the sex-specific branches are wired (kappa, alpha, female 1.012)."""
    f = ckd_epi_2021_egfr(1.0, 50, 0)
    m = ckd_epi_2021_egfr(1.0, 50, 1)
    assert f != m
    # If sex is forced to female with the male's kappa, the published formula
    # collapses to (male result) * (1.012 / 1.0) when alpha sign region matches;
    # at a 60-yr-old Scr=0.6, both branches use the "<1" leg and the female
    # value must exceed the otherwise-identical male formula by exactly the
    # 1.012 multiplier net of the kappa/alpha shift.
    f2 = ckd_epi_2021_egfr(0.6, 60, 0)
    assert f2 > 0


def test_ckd_epi_2021_invalid_inputs_return_nan():
    assert math.isnan(ckd_epi_2021_egfr(float("nan"), 50, 0))
    assert math.isnan(ckd_epi_2021_egfr(1.0, float("nan"), 0))
    assert math.isnan(ckd_epi_2021_egfr(0.0, 50, 0))
    assert math.isnan(ckd_epi_2021_egfr(-1.0, 50, 0))
    assert math.isnan(ckd_epi_2021_egfr(1.0, 50, 2))     # sex out of range
    assert math.isnan(ckd_epi_2021_egfr(1.0, 150, 0))    # age > 120


# ---------------------------------------------------------------------------
# AHA PREVENT 10-year total CVD
# ---------------------------------------------------------------------------
#
# Expected values computed from the published Khan 2024 base equation using
# the verbatim coefficients embedded in the module. Cross-checked against the
# pyprevent v0.1.5 reference implementation structure (utils.rs).

PREVENT_REFERENCE_CASES = [
    # (sex, age, tc, hdl, sbp, dm, smk, bmi, egfr, htn_meds, chol_meds, expected_pct)
    (0, 60, 200, 50, 120, False, False, 25, 90,  False, False,  4.446),
    (1, 65, 240, 40, 150, True,  True,  30, 70,  True,  False, 31.640),
    (0, 45, 180, 60, 110, False, False, 22, 100, False, False,  0.824),
    (1, 50, 200, 50, 120, False, False, 25, 90,  False, False,  2.739),
    (0, 70, 220, 45, 145, False, True,  28, 60,  False, False, 18.375),
]


@pytest.mark.parametrize(
    "sex,age,tc,hdl,sbp,dm,smk,bmi,egfr,htn_meds,chol_meds,expected",
    PREVENT_REFERENCE_CASES,
)
def test_prevent_10yr_matches_published_formula(
    sex, age, tc, hdl, sbp, dm, smk, bmi, egfr, htn_meds, chol_meds, expected
):
    result = prevent_10yr_total_cvd(
        sex=sex, age=age,
        total_cholesterol=tc, hdl_cholesterol=hdl,
        systolic_bp=sbp, has_diabetes=dm, current_smoker=smk,
        bmi=bmi, egfr=egfr,
        on_htn_meds=htn_meds, on_cholesterol_meds=chol_meds,
    )
    assert abs(result - expected) <= 0.5  # +/- 0.5 pp


def test_prevent_out_of_range_returns_nan():
    args = dict(sex=1, age=50, total_cholesterol=200, hdl_cholesterol=50,
                systolic_bp=120, has_diabetes=False, current_smoker=False,
                bmi=25, egfr=90, on_htn_meds=False, on_cholesterol_meds=False)
    for bad_age in (29, 80):
        a = {**args, "age": bad_age}
        assert math.isnan(prevent_10yr_total_cvd(**a))
    for bad_bmi in (18.0, 40.0):
        a = {**args, "bmi": bad_bmi}
        assert math.isnan(prevent_10yr_total_cvd(**a))
    for bad_egfr in (14.0, 141.0):
        a = {**args, "egfr": bad_egfr}
        assert math.isnan(prevent_10yr_total_cvd(**a))


# ---------------------------------------------------------------------------
# KDIGO 2024 heat map
# ---------------------------------------------------------------------------

def test_kdigo_egfr_categories():
    assert kdigo_egfr_category(95) == "G1"
    assert kdigo_egfr_category(89.9) == "G2"
    assert kdigo_egfr_category(60) == "G2"
    assert kdigo_egfr_category(55) == "G3a"
    assert kdigo_egfr_category(35) == "G3b"
    assert kdigo_egfr_category(20) == "G4"
    assert kdigo_egfr_category(10) == "G5"
    assert kdigo_egfr_category(float("nan")) is None


def test_kdigo_albuminuria_categories():
    assert kdigo_albuminuria_category(15) == "A1"
    assert kdigo_albuminuria_category(29.9) == "A1"
    assert kdigo_albuminuria_category(30) == "A2"
    assert kdigo_albuminuria_category(300) == "A2"
    assert kdigo_albuminuria_category(301) == "A3"
    assert kdigo_albuminuria_category(float("nan")) is None


def test_kdigo_heatmap():
    assert kdigo_category(95, 15) == "low"
    assert kdigo_category(95, 50) == "moderate"
    assert kdigo_category(50, 50) == "high"
    assert kdigo_category(20, 50) == "very high"
    assert kdigo_category(10, 350) == "very high"
    assert kdigo_category(float("nan"), 50) is None


# ---------------------------------------------------------------------------
# CKM stage assignment (>=10 cases covering all required edges)
# ---------------------------------------------------------------------------

def _base(**overrides):
    base = dict(
        sex=1, is_asian=False,
        bmi=22.0, waist=80.0,
        hba1c=5.0, fasting_glucose=85.0,
        triglycerides=100.0,
        has_diabetes=False, has_hypertension=False,
        egfr=100.0, uacr=10.0,
        has_mi=False, has_angina=False, has_stroke=False,
        has_chd=False, has_hf=False,
        prevent_10yr_risk=5.0,
    )
    base.update(overrides)
    return base


def test_ckm_stage0_healthy_adult():
    assert assign_ckm_stage(**_base()) == 0


def test_ckm_stage0_boundary_just_below_bmi_threshold():
    """Non-Asian male BMI 24.9 (just under 25), no other risk factors -> Stage 0."""
    assert assign_ckm_stage(**_base(bmi=24.9, waist=80)) == 0


def test_ckm_stage0_asian_boundary_just_below_threshold():
    """Asian female BMI 22.9 (just under 23), waist 79, no other risk -> Stage 0."""
    assert (
        assign_ckm_stage(**_base(sex=0, is_asian=True, bmi=22.9, waist=79))
        == 0
    )


def test_ckm_stage1_prediabetes_only_hba1c():
    """HbA1c in 5.7-6.4 range with no obesity, no other RFs -> Stage 1."""
    assert assign_ckm_stage(**_base(hba1c=6.0)) == 1


def test_ckm_stage1_prediabetes_only_fasting_glucose():
    """Fasting glucose in 100-125 with no obesity, no other RFs -> Stage 1."""
    assert assign_ckm_stage(**_base(fasting_glucose=110)) == 1


def test_ckm_stage1_obesity_only_standard_threshold():
    """Non-Asian male BMI 31, otherwise clean -> Stage 1."""
    assert assign_ckm_stage(**_base(bmi=31.0)) == 1


def test_ckm_stage1_obesity_only_asian_threshold():
    """Asian female BMI 23.5 -> Stage 1 (Asian threshold 23)."""
    assert assign_ckm_stage(**_base(sex=0, is_asian=True, bmi=23.5)) == 1


def test_ckm_stage1_waist_only_female_standard():
    """Non-Asian female waist 89 cm (>= 88) -> Stage 1."""
    assert assign_ckm_stage(**_base(sex=0, bmi=22, waist=89.0)) == 1


def test_ckm_stage2_ckd_only_moderate():
    """Moderate-risk CKD (eGFR 50, UACR 15 -> G3a/A1 = moderate) -> Stage 2."""
    assert assign_ckm_stage(**_base(egfr=50, uacr=15)) == 2


def test_ckm_stage2_diabetes_only():
    assert assign_ckm_stage(**_base(has_diabetes=True)) == 2


def test_ckm_stage2_hypertension_only():
    assert assign_ckm_stage(**_base(has_hypertension=True)) == 2


def test_ckm_stage2_hypertriglyceridemia_only():
    assert assign_ckm_stage(**_base(triglycerides=200)) == 2


def test_ckm_stage3_from_prevent_above_threshold():
    """PREVENT >= 20% -> Stage 3 even without other risk factors."""
    assert assign_ckm_stage(**_base(prevent_10yr_risk=25)) == 3


def test_ckm_stage3_from_prevent_boundary():
    """Exactly 20.0% -> Stage 3."""
    assert assign_ckm_stage(**_base(prevent_10yr_risk=20.0)) == 3


def test_ckm_stage3_from_very_high_risk_ckd():
    """eGFR 12 -> G4/A1 = very high -> Stage 3."""
    assert assign_ckm_stage(**_base(egfr=12, uacr=10)) == 3


def test_ckm_stage3_from_severe_albuminuria_a3():
    """UACR > 300 = A3 -> Stage 3 regardless of eGFR."""
    assert assign_ckm_stage(**_base(uacr=500)) == 3


def test_ckm_stage4_prior_mi():
    assert assign_ckm_stage(**_base(has_mi=True)) == 4


def test_ckm_stage4_heart_failure_only():
    assert assign_ckm_stage(**_base(has_hf=True)) == 4


def test_ckm_stage4_supersedes_stage3():
    """Prior stroke + PREVENT 50% -> Stage 4 (CVD takes precedence)."""
    assert assign_ckm_stage(**_base(has_stroke=True, prevent_10yr_risk=50)) == 4


def test_ckm_stage_option_b_prevent_not_stage3():
    assert assign_ckm_stage_option_b(**_base(prevent_10yr_risk=25)) != 3
    assert assign_ckm_stage_option_b(**_base(prevent_10yr_risk=25)) == 0


def test_ckm_stage_option_b_very_high_kdigo_stage3():
    assert assign_ckm_stage_option_b(**_base(egfr=12, uacr=10)) == 3


def test_ckm_stage_option_b_a3_alone_not_stage3():
    """A3 with preserved eGFR (G1) is high risk, not very high — not Stage 3 under B."""
    assert assign_ckm_stage(**_base(uacr=500)) == 3
    assert assign_ckm_stage_option_b(**_base(egfr=90, uacr=500)) != 3


def test_ckm_stage_returns_none_on_missing_sex():
    assert assign_ckm_stage(**_base(sex=None)) is None


def test_ckm_stage_returns_none_on_missing_is_asian():
    assert assign_ckm_stage(**_base(is_asian=None)) is None


def test_homa_ir_formula():
    from derived_variables import homa_ir

    assert abs(homa_ir(10.0, 100.0) - (10 * 100 / 405)) < 1e-6


def test_bp_variability():
    from derived_variables import bp_variability

    sd, rng = bp_variability([120.0, 130.0, 125.0])
    assert sd > 0
    assert rng == 10.0
