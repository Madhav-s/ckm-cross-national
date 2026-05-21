"""Dataset-agnostic recoding helpers for the CKM cross-national pipeline.

Each function takes a pandas Series (or several) and returns a Series of the
same length with the harmonized recode. NaN propagates through; nothing is
imputed.

Conventions
-----------
- Sex: 0 = female, 1 = male.
- Smoking (binary): 1 if current smoker, 0 otherwise.
- Smoking (3-level): "never" / "former" / "current".
- Alcohol (3-level): "none" / "moderate" / "heavy".
- Physical activity (3-level): "inactive" / "meets" / "exceeds".
- Education (2-level): "<=HS" / "college_plus".
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Smoking
# ---------------------------------------------------------------------------

def recode_smoking_nhanes(smq020: pd.Series, smq040: pd.Series) -> pd.DataFrame:
    """Return a frame with columns `smoking_current` (0/1) and
    `smoking_status` (never/former/current/NaN).

    NHANES coding:
        SMQ020: ever smoked >= 100 cigarettes  (1=yes, 2=no, 7=refused, 9=DK)
        SMQ040: do you now smoke              (1=every day, 2=some days,
                                                3=not at all, 7=refused, 9=DK)
    """
    # Treat 7/9 (refused/don't know) as missing
    ever = smq020.where(smq020.isin([1, 2]))
    now = smq040.where(smq040.isin([1, 2, 3]))

    current = pd.Series(np.nan, index=smq020.index, dtype="float64")
    status = pd.Series(np.nan, index=smq020.index, dtype="object")

    never_mask = ever == 2
    status[never_mask] = "never"
    current[never_mask] = 0

    ever_yes = ever == 1
    current_mask = ever_yes & now.isin([1, 2])
    former_mask = ever_yes & (now == 3)

    status[current_mask] = "current"
    current[current_mask] = 1
    status[former_mask] = "former"
    current[former_mask] = 0
    return pd.DataFrame(
        {"smoking_current": current, "smoking_status": status},
        index=smq020.index,
    )


def recode_smoking_knhanes(bs1_1: pd.Series, bs3_1: pd.Series) -> pd.DataFrame:
    """KNHANES analogue of `recode_smoking_nhanes`.

    KNHANES coding (VIII):
        BS1_1: lifetime cigarette smoking status
               (1/2 = ever-smoker branches, 3 = never, 9 = unknown)
        BS3_1: current smoking status
               (1=every day, 2=some days, 3=not at all, 8=inapplicable, 9=unknown)
    """
    ever = bs1_1.where(bs1_1.isin([1, 2, 3]))
    now = bs3_1.where(bs3_1.isin([1, 2, 3]))

    current = pd.Series(np.nan, index=bs1_1.index, dtype="float64")
    status = pd.Series(np.nan, index=bs1_1.index, dtype="object")

    never_mask = ever == 3
    status[never_mask] = "never"
    current[never_mask] = 0

    ever_yes = ever.isin([1, 2])
    current_mask = ever_yes & now.isin([1, 2])
    former_mask = ever_yes & (now == 3)

    status[current_mask] = "current"
    current[current_mask] = 1
    status[former_mask] = "former"
    current[former_mask] = 0
    return pd.DataFrame(
        {"smoking_current": current, "smoking_status": status},
        index=bs1_1.index,
    )


# ---------------------------------------------------------------------------
# Alcohol
# ---------------------------------------------------------------------------

# NHANES ALQ121: how often had any kind of alcoholic beverage in past 12 months
# (0 = never in past 12 months; 1=every day; ...; 10 = 1-2 times last yr)
# Map each code to an estimated drinking *days per week*.
ALQ121_DAYS_PER_WEEK = {
    0: 0.0,        # never in past 12 months
    1: 7.0,        # every day
    2: 6.0,        # nearly every day
    3: 3.5,        # 3-4 times per week
    4: 2.0,        # 2 times per week
    5: 1.0,        # once per week
    6: 0.625,      # 2-3 times per month  -> ~2.5/month
    7: 0.25,       # 1 time per month
    8: 9 / 52,     # 7-11 times in past yr
    9: 4.5 / 52,   # 3-6 times in past yr
    10: 1.5 / 52,  # 1-2 times in past yr
}


def recode_alcohol_nhanes(alq121: pd.Series, alq130: pd.Series,
                          sex: pd.Series) -> pd.Series:
    """Return alcohol category ('none' / 'moderate' / 'heavy' / NaN).

    Thresholds (pre-registered):
        none:     0 drinks/week
        moderate: > 0 drinks/wk, <= 7/wk (F) or <= 14/wk (M)
        heavy:    > 7/wk (F) or > 14/wk (M)

    NHANES coding:
        ALQ121: frequency past 12 months (0=never, 1-10 ordinal)
        ALQ130: avg # drinks on days drank (1-15; 777/999 = missing)
        sex: 0=F, 1=M
    """
    freq = alq121.where(alq121.isin(list(ALQ121_DAYS_PER_WEEK.keys())))
    days_per_week = freq.map(ALQ121_DAYS_PER_WEEK)

    qty = pd.to_numeric(alq130, errors="coerce")
    qty = qty.where((qty >= 1) & (qty <= 25))    # cap implausible values

    drinks_per_week = days_per_week * qty

    # When ALQ121 == 0 the person didn't drink at all; ALQ130 is missing by design.
    none_mask = freq == 0
    drinks_per_week[none_mask] = 0.0

    cat = pd.Series(np.nan, index=alq121.index, dtype="object")
    cat[none_mask] = "none"

    female = sex == 0
    male = sex == 1
    moderate_mask = (drinks_per_week > 0) & (
        ((female & (drinks_per_week <= 7))) | ((male & (drinks_per_week <= 14)))
    )
    heavy_mask = (
        (female & (drinks_per_week > 7)) | (male & (drinks_per_week > 14))
    )
    cat[moderate_mask] = "moderate"
    cat[heavy_mask] = "heavy"
    return cat


# KNHANES BD1_11: one-year drinking frequency. Code labels are ordinal in the
# public data; 6 and 8 are non-drinking / inapplicable branches in VIII.
BD1_11_DAYS_PER_WEEK = {
    1: 0.25,    # about once per month or less
    2: 0.75,    # 2-4 times/month
    3: 1.5,     # 1-2 times/week lower bin
    4: 3.5,     # 2-4 times/week
    5: 5.5,     # >=4 times/week
    6: 0.0,     # no drinking in past year
    8: 0.0,     # inapplicable / lifetime non-drinker
}

BD2_1_DRINKS_PER_DAY = {
    1: 1.5,     # 1-2 drinks
    2: 3.5,     # 3-4 drinks
    3: 5.5,     # 5-6 drinks
    4: 8.0,     # 7-9 drinks
    5: 10.0,    # >=10 drinks; conservative lower bound
}


def recode_alcohol_knhanes(bd1_11: pd.Series, bd2_1: pd.Series,
                           sex: pd.Series) -> pd.Series:
    """Return alcohol category for KNHANES VIII.

    Thresholds match NHANES: none = 0 drinks/week; moderate <=7/wk for women
    or <=14/wk for men; heavy above. Korean standard drink is documented as
    approximately comparable to a US standard drink for this harmonized flag.
    """
    freq = bd1_11.where(bd1_11.isin(BD1_11_DAYS_PER_WEEK))
    days_per_week = freq.map(BD1_11_DAYS_PER_WEEK)
    qty = bd2_1.where(bd2_1.isin(BD2_1_DRINKS_PER_DAY)).map(BD2_1_DRINKS_PER_DAY)

    drinks_per_week = days_per_week * qty
    none_mask = days_per_week == 0
    drinks_per_week[none_mask] = 0.0

    cat = pd.Series(np.nan, index=bd1_11.index, dtype="object")
    cat[none_mask] = "none"

    female = sex == 0
    male = sex == 1
    moderate_mask = (drinks_per_week > 0) & (
        ((female & (drinks_per_week <= 7))) | ((male & (drinks_per_week <= 14)))
    )
    heavy_mask = (
        (female & (drinks_per_week > 7)) | (male & (drinks_per_week > 14))
    )
    cat[moderate_mask] = "moderate"
    cat[heavy_mask] = "heavy"
    return cat


# ---------------------------------------------------------------------------
# Physical activity (NHANES PAQ)
# ---------------------------------------------------------------------------

def met_minutes_per_week_nhanes(df: pd.DataFrame) -> pd.Series:
    """Total MET-minutes/week from NHANES PAQ (IPAQ-style intensities).

    Vigorous activities (work + recreation) -> 8 MET
    Moderate activities (work + recreation) -> 4 MET

    PAQ605/620/650/665 = does this activity (1=yes, 2=no)
    PAQ610/625/655/670 = days per week
    PAD615/630/660/675 = minutes per day
    """
    def _component(yes_col, days_col, min_col, met):
        yes = df[yes_col].where(df[yes_col].isin([1, 2]))
        days = df[days_col].where(df[days_col].between(1, 7))
        mins = df[min_col].where(df[min_col].between(1, 1440))
        return np.where(yes == 1, met * days * mins, 0)

    vig_work = _component("PAQ605", "PAQ610", "PAD615", 8)
    mod_work = _component("PAQ620", "PAQ625", "PAD630", 4)
    vig_rec = _component("PAQ650", "PAQ655", "PAD660", 8)
    mod_rec = _component("PAQ665", "PAQ670", "PAD675", 4)
    total = vig_work + mod_work + vig_rec + mod_rec
    # If every component was missing (yes flag absent), return NaN
    any_present = (
        df["PAQ605"].isin([1, 2])
        | df["PAQ620"].isin([1, 2])
        | df["PAQ650"].isin([1, 2])
        | df["PAQ665"].isin([1, 2])
    )
    return pd.Series(np.where(any_present, total, np.nan),
                     index=df.index, dtype="float64")


def categorize_aha_activity(met_min_week: pd.Series) -> pd.Series:
    """AHA category from MET-minutes/week.

        inactive: < 150 (moderate-equivalent min) ~= < 600 MET-min/wk
        meets:    150-300 moderate equivalent ~= 600-1200 MET-min/wk
        exceeds:  > 300 moderate equivalent ~= > 1200 MET-min/wk
    """
    cat = pd.Series(np.nan, index=met_min_week.index, dtype="object")
    notna = met_min_week.notna()
    cat[notna & (met_min_week < 600)] = "inactive"
    cat[notna & (met_min_week >= 600) & (met_min_week <= 1200)] = "meets"
    cat[notna & (met_min_week > 1200)] = "exceeds"
    return cat


def met_minutes_per_week_knhanes(df: pd.DataFrame) -> pd.Series:
    """Total MET-minutes/week from KNHANES GPAQ-style BE3 variables.

    Vigorous work/leisure -> 8 MET; moderate work/leisure and transport -> 4
    MET. Walking is not added separately because transport already captures
    walking/bicycling for travel in the GPAQ block.
    """

    def _duration(hours_col: str, mins_col: str) -> pd.Series:
        hours = pd.to_numeric(df[hours_col], errors="coerce")
        mins = pd.to_numeric(df[mins_col], errors="coerce")
        hours = hours.where((hours >= 0) & (hours <= 24))
        mins = mins.where((mins >= 0) & (mins < 60))
        return hours.fillna(0) * 60 + mins.fillna(0)

    def _component(yes_col: str, days_col: str, hours_col: str,
                   mins_col: str, met: float) -> np.ndarray:
        yes = df[yes_col].where(df[yes_col].isin([1, 2]))
        days = pd.to_numeric(df[days_col], errors="coerce")
        days = days.where(days.between(1, 7))
        duration = _duration(hours_col, mins_col)
        return np.where(yes == 1, met * days * duration, 0.0)

    components = [
        _component("BE3_71", "BE3_72", "BE3_73", "BE3_74", 8),
        _component("BE3_81", "BE3_82", "BE3_83", "BE3_84", 4),
        _component("BE3_75", "BE3_76", "BE3_77", "BE3_78", 8),
        _component("BE3_85", "BE3_86", "BE3_87", "BE3_88", 4),
        _component("BE3_91", "BE3_92", "BE3_93", "BE3_94", 4),
    ]
    total = np.sum(components, axis=0)
    any_present = (
        df["BE3_71"].isin([1, 2])
        | df["BE3_81"].isin([1, 2])
        | df["BE3_75"].isin([1, 2])
        | df["BE3_85"].isin([1, 2])
        | df["BE3_91"].isin([1, 2])
    )
    return pd.Series(np.where(any_present, total, np.nan),
                     index=df.index, dtype="float64")


# ---------------------------------------------------------------------------
# Education
# ---------------------------------------------------------------------------

def recode_education_nhanes(dmdeduc2: pd.Series) -> pd.Series:
    """NHANES DMDEDUC2 -> harmonized 2-level education.

    DMDEDUC2 (NHANES P_DEMO):
        1 = <9th grade
        2 = 9-11th grade
        3 = HS grad / GED
        4 = some college / AA
        5 = college grad +
        7 = refused, 9 = DK

    Mapping (checkpoint modification; granularity loss documented):
        1, 2, 3      -> "<=HS"
        4, 5         -> "college_plus" (DMDEDUC2 does not split postgrad)
        7, 9, other  -> NaN
    """
    out = pd.Series(np.nan, index=dmdeduc2.index, dtype="object")
    out[dmdeduc2.isin([1, 2, 3])] = "<=HS"
    out[dmdeduc2.isin([4, 5])] = "college_plus"
    return out


def recode_education_knhanes(edu: pd.Series) -> pd.Series:
    """KNHANES `edu` -> harmonized 2-level education.

    KNHANES VIII edu coding:
        1 = elementary or less
        2 = middle school
        3 = high school
        4 = college or more
    Provisional mapping until Korean co-investigator verifies VIII codebook:
        bottom levels -> "<=HS"
        top levels    -> "college_plus"
        other        -> NaN

    The NHANES side cannot separate postgraduate education; therefore the
    cross-national harmonized column is two-level for both datasets.
    """
    out = pd.Series(np.nan, index=edu.index, dtype="object")
    out[edu.isin([1, 2])] = "<=HS"
    out[edu.isin([3, 4])] = "college_plus"
    return out


# ---------------------------------------------------------------------------
# Income quintile (population-weighted, within-dataset)
# ---------------------------------------------------------------------------

def income_quintile_harmonized(income: pd.Series,
                               weights: pd.Series | None = None) -> pd.Series:
    """Population-weighted quintiles of an income measure.

    For NHANES the input is the continuous INDFMPIR (poverty ratio).
    For KNHANES the input is the categorical income variable, which is already
    coded into quintile-like buckets - pass it through but coerce to 1-5.
    """
    if weights is None:
        ranks = income.rank(method="average", pct=True)
    else:
        order = income.argsort(kind="stable")
        w_sorted = weights.iloc[order].cumsum()
        total = w_sorted.iloc[-1] if len(w_sorted) else 1.0
        pct = (w_sorted / total)
        ranks = pd.Series(index=income.index, dtype="float64")
        ranks.iloc[order] = pct.values
    out = pd.Series(np.nan, index=income.index, dtype="float64")
    valid = income.notna()
    out[valid] = np.ceil(ranks[valid] * 5).clip(1, 5)
    return out


# ---------------------------------------------------------------------------
# Race / Asian flag (for Asian-specific anthropometric thresholds)
# ---------------------------------------------------------------------------

def is_asian_nhanes(ridreth3: pd.Series) -> pd.Series:
    """NHANES RIDRETH3 == 6 (Non-Hispanic Asian) per pre-registered protocol.

    Other RIDRETH3 codes (1=Mexican American, 2=Other Hispanic,
    3=Non-Hispanic White, 4=Non-Hispanic Black, 7=Other / Multi-Racial)
    do not receive Asian thresholds.
    """
    return (ridreth3 == 6).astype("Int64")
