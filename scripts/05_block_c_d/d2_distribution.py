"""D2 - cross-dataset distribution comparison.

For every shared analytic feature (Set A + Set B intersection + audit
columns), report median and IQR for each dataset and a standardized mean
difference (Cohen's d for continuous, Cohen's h for proportions). Flag
features with |SMD| > 0.5.

Output:
    outputs/joint_qa/distribution_comparison.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "joint_qa"


CONTINUOUS_FEATURES = [
    "age",
    "bmi",
    "waist",
    "sbp_mean",
    "dbp_mean",
    "total_cholesterol",
    "hdl",
    "triglycerides",
    "ldl_martin_hopkins",
    "fasting_glucose",
    "hba1c",
    "serum_creatinine",
    "egfr_ckd_epi_2021",
    "urine_albumin",
    "urine_creatinine",
    "uacr",
    "prevent_10yr_total_cvd",
    "bun",
    "bun_creatinine_ratio",
    "tg_hdl_ratio",
    "tc_hdl_ratio",
    "ldl_hdl_ratio",
    "non_hdl",
    "alt",
    "ast",
    "hemoglobin",
    "hematocrit",
    "rbc",
    "wbc",
    "platelets",
    "pa_met_min_week",
    "indfmpir",
    "uric_acid",
    "mcv",
    "mch",
    "mchc",
    "fasting_hours",
    "ckm_stage",
    "ckm_stage_sensitivity_prevent10",
    "income_quintile_harmonized",
]


BINARY_FEATURES = [
    "sex",
    "is_asian",
    "smoking_current",
    "has_diabetes",
    "has_hypertension",
    "on_antihypertensive",
    "on_lipid_lowering",
    "on_glucose_lowering",
    "self_reported_mi",
    "self_reported_angina",
    "self_reported_stroke",
    "fasting_8h_plus",
    "cancer_history",
    "cancer_active_treatment",
    "analytic_sample_no_cancer",
]


MULTI_CATEGORICAL_FEATURES = {
    "smoking_status": ["never", "former", "current"],
    "alcohol_category": ["none", "moderate", "heavy"],
    "pa_category": ["inactive", "meets", "exceeds"],
    "education_2level": ["<=HS", "college_plus"],
    "kdigo_category": ["low", "moderate", "high", "very_high"],
}


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _to_binary(series: pd.Series) -> pd.Series:
    s = series
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.map({"True": 1, "False": 0, "1": 1, "0": 0}).astype("float64")
    else:
        s = pd.to_numeric(s, errors="coerce")
    s = s.where(s.isin([0, 1, 0.0, 1.0]))
    return s


def _cohens_d(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    x = x.dropna().astype(float)
    y = y.dropna().astype(float)
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    pooled = np.sqrt((sx ** 2 + sy ** 2) / 2.0)
    if pooled == 0 or np.isnan(pooled):
        return mx - my, np.nan
    d = (mx - my) / pooled
    return mx - my, d


def _cohens_h(p1: float, p2: float) -> float:
    p1 = max(0.0, min(1.0, p1))
    p2 = max(0.0, min(1.0, p2))
    return 2.0 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))


def _summary_continuous(series: pd.Series) -> tuple[int, float, float, float, float, float]:
    s = series.dropna().astype(float)
    if s.empty:
        return 0, np.nan, np.nan, np.nan, np.nan, np.nan
    return (
        len(s),
        float(s.mean()),
        float(s.std(ddof=1)),
        float(s.median()),
        float(s.quantile(0.25)),
        float(s.quantile(0.75)),
    )


def _proportion(series: pd.Series) -> tuple[int, float]:
    s = series.dropna()
    if s.empty:
        return 0, np.nan
    return len(s), float((s == 1).mean())


def compare_continuous(feature: str, n_df: pd.DataFrame, k_df: pd.DataFrame) -> dict:
    n_obs_n, n_mean, n_sd, n_med, n_q1, n_q3 = _summary_continuous(_to_numeric(n_df[feature]) if feature in n_df.columns else pd.Series(dtype=float))
    k_obs, k_mean, k_sd, k_med, k_q1, k_q3 = _summary_continuous(_to_numeric(k_df[feature]) if feature in k_df.columns else pd.Series(dtype=float))
    if feature in n_df.columns and feature in k_df.columns:
        _, d = _cohens_d(_to_numeric(n_df[feature]), _to_numeric(k_df[feature]))
    else:
        d = np.nan
    return {
        "feature": feature,
        "level": "",
        "type": "continuous",
        "nhanes_n": n_obs_n,
        "nhanes_mean": n_mean,
        "nhanes_sd": n_sd,
        "nhanes_median": n_med,
        "nhanes_iqr_lower": n_q1,
        "nhanes_iqr_upper": n_q3,
        "knhanes_n": k_obs,
        "knhanes_mean": k_mean,
        "knhanes_sd": k_sd,
        "knhanes_median": k_med,
        "knhanes_iqr_lower": k_q1,
        "knhanes_iqr_upper": k_q3,
        "nhanes_prop": np.nan,
        "knhanes_prop": np.nan,
        "cohens_d": d,
        "cohens_h": np.nan,
        "abs_smd": abs(d) if not np.isnan(d) else np.nan,
        "flagged": (not np.isnan(d)) and abs(d) > 0.5,
    }


def compare_binary(feature: str, n_df: pd.DataFrame, k_df: pd.DataFrame) -> dict:
    n_s = _to_binary(n_df[feature]) if feature in n_df.columns else pd.Series(dtype=float)
    k_s = _to_binary(k_df[feature]) if feature in k_df.columns else pd.Series(dtype=float)
    n_n, n_p = _proportion(n_s)
    k_n, k_p = _proportion(k_s)
    if (not np.isnan(n_p)) and (not np.isnan(k_p)):
        h = _cohens_h(n_p, k_p)
    else:
        h = np.nan
    return {
        "feature": feature,
        "level": "",
        "type": "binary",
        "nhanes_n": n_n,
        "nhanes_mean": np.nan,
        "nhanes_sd": np.nan,
        "nhanes_median": np.nan,
        "nhanes_iqr_lower": np.nan,
        "nhanes_iqr_upper": np.nan,
        "knhanes_n": k_n,
        "knhanes_mean": np.nan,
        "knhanes_sd": np.nan,
        "knhanes_median": np.nan,
        "knhanes_iqr_lower": np.nan,
        "knhanes_iqr_upper": np.nan,
        "nhanes_prop": n_p,
        "knhanes_prop": k_p,
        "cohens_d": np.nan,
        "cohens_h": h,
        "abs_smd": abs(h) if not np.isnan(h) else np.nan,
        "flagged": (not np.isnan(h)) and abs(h) > 0.5,
    }


def compare_multi(feature: str, levels: list[str], n_df: pd.DataFrame, k_df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    n_s = n_df[feature].astype("string") if feature in n_df.columns else pd.Series(dtype="string")
    k_s = k_df[feature].astype("string") if feature in k_df.columns else pd.Series(dtype="string")
    n_total = int(n_s.notna().sum())
    k_total = int(k_s.notna().sum())
    for level in levels:
        n_count = int((n_s == level).sum())
        k_count = int((k_s == level).sum())
        n_p = n_count / n_total if n_total else np.nan
        k_p = k_count / k_total if k_total else np.nan
        h = _cohens_h(n_p, k_p) if (not np.isnan(n_p) and not np.isnan(k_p)) else np.nan
        rows.append(
            {
                "feature": feature,
                "level": level,
                "type": "category_level",
                "nhanes_n": n_total,
                "nhanes_mean": np.nan,
                "nhanes_sd": np.nan,
                "nhanes_median": np.nan,
                "nhanes_iqr_lower": np.nan,
                "nhanes_iqr_upper": np.nan,
                "knhanes_n": k_total,
                "knhanes_mean": np.nan,
                "knhanes_sd": np.nan,
                "knhanes_median": np.nan,
                "knhanes_iqr_lower": np.nan,
                "knhanes_iqr_upper": np.nan,
                "nhanes_prop": n_p,
                "knhanes_prop": k_p,
                "cohens_d": np.nan,
                "cohens_h": h,
                "abs_smd": abs(h) if not np.isnan(h) else np.nan,
                "flagged": (not np.isnan(h)) and abs(h) > 0.5,
            }
        )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")

    rows: list[dict] = []
    for f in CONTINUOUS_FEATURES:
        rows.append(compare_continuous(f, nhanes, knhanes))
    for f in BINARY_FEATURES:
        rows.append(compare_binary(f, nhanes, knhanes))
    for f, levels in MULTI_CATEGORICAL_FEATURES.items():
        rows.extend(compare_multi(f, levels, nhanes, knhanes))

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "distribution_comparison.csv", index=False)
    flagged = out[out["flagged"]]
    print(f"D2: total comparisons={len(out)}, flagged (|SMD|>0.5)={len(flagged)}")
    if not flagged.empty:
        print(
            flagged[["feature", "level", "type", "cohens_d", "cohens_h", "abs_smd"]]
            .sort_values("abs_smd", ascending=False)
            .head(40)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
