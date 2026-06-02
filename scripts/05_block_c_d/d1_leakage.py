"""D1 - Set B vs Set A leakage diagnostic.

Spearman correlations between every Set B feature (23) and every continuous
Set A feature (15), separately for NHANES and KNHANES. Ordinal Set B
categoricals are encoded numerically as documented in the output header.

Outputs:
    outputs/leakage_audit/setb_seta_correlations_nhanes.csv
    outputs/leakage_audit/setb_seta_correlations_knhanes.csv
    outputs/leakage_audit/high_correlation_pairs.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "leakage_audit"


SET_A_CONTINUOUS = [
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
    "uacr",
    "prevent_10yr_total_cvd",
]


SET_B_FEATURES = [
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
    "alcohol_category",
    "pa_met_min_week",
    "pa_category",
    "education_2level",
    "indfmpir",
    "income_quintile_harmonized",
    "uric_acid",
    "mcv",
    "mch",
    "mchc",
]


ORDINAL_ENCODINGS = {
    "alcohol_category": {"none": 0, "moderate": 1, "heavy": 2},
    "pa_category": {"inactive": 0, "meets": 1, "exceeds": 2},
    "education_2level": {"<=HS": 0, "college_plus": 1},
}


HEADER_LINES = [
    "# Spearman correlation between Set B features (rows) and Set A continuous features (columns).",
    "# Pairwise complete observations only. Ordinal Set B encodings:",
    "# alcohol_category: none=0, moderate=1, heavy=2.",
    "# pa_category: inactive=0, meets=1, exceeds=2.",
    "# education_2level: <=HS=0, college_plus=1.",
    "# income_quintile_harmonized: 1-5 (already numeric).",
]


def _encode(series: pd.Series, feature: str) -> pd.Series:
    if feature in ORDINAL_ENCODINGS:
        mapping = ORDINAL_ENCODINGS[feature]
        return series.map(mapping).astype("float64")
    return pd.to_numeric(series, errors="coerce")


def compute_corr_grid(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (r_matrix, n_matrix) indexed by Set B (rows) x Set A (cols)."""
    r_grid = pd.DataFrame(
        np.nan, index=SET_B_FEATURES, columns=SET_A_CONTINUOUS, dtype=float
    )
    n_grid = pd.DataFrame(
        0, index=SET_B_FEATURES, columns=SET_A_CONTINUOUS, dtype=int
    )
    for b in SET_B_FEATURES:
        if b not in df.columns:
            continue
        b_series = _encode(df[b], b)
        for a in SET_A_CONTINUOUS:
            if a not in df.columns:
                continue
            a_series = pd.to_numeric(df[a], errors="coerce")
            mask = b_series.notna() & a_series.notna()
            n = int(mask.sum())
            n_grid.loc[b, a] = n
            if n < 5:
                continue
            if b_series[mask].nunique() < 2 or a_series[mask].nunique() < 2:
                continue
            r, _ = stats.spearmanr(b_series[mask], a_series[mask])
            r_grid.loc[b, a] = float(r)
    return r_grid, n_grid


def write_matrix(
    dataset: str, r_grid: pd.DataFrame, n_grid: pd.DataFrame, path: Path
) -> None:
    # Compose long-form correlation matrix where each pair gets r and n columns.
    rows = []
    for b in SET_B_FEATURES:
        row = {"set_b_feature": b}
        for a in SET_A_CONTINUOUS:
            row[f"{a}__r"] = r_grid.loc[b, a]
            row[f"{a}__n"] = n_grid.loc[b, a]
        rows.append(row)
    out_df = pd.DataFrame(rows)
    out_df.insert(0, "dataset", dataset)
    with path.open("w", encoding="utf-8", newline="") as fh:
        for line in HEADER_LINES:
            fh.write(line + "\n")
        out_df.to_csv(fh, index=False)


def long_pairs(dataset: str, r_grid: pd.DataFrame, n_grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b in SET_B_FEATURES:
        for a in SET_A_CONTINUOUS:
            r = r_grid.loc[b, a]
            n = int(n_grid.loc[b, a])
            if pd.isna(r):
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "set_b_feature": b,
                    "set_a_feature": a,
                    "spearman_r": r,
                    "n_pairwise_complete": n,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")

    r_nh, n_nh = compute_corr_grid(nhanes)
    r_kn, n_kn = compute_corr_grid(knhanes)

    write_matrix("NHANES_2017_2020", r_nh, n_nh, OUT / "setb_seta_correlations_nhanes.csv")
    write_matrix("KNHANES_VIII", r_kn, n_kn, OUT / "setb_seta_correlations_knhanes.csv")

    long_nh = long_pairs("NHANES_2017_2020", r_nh, n_nh)
    long_kn = long_pairs("KNHANES_VIII", r_kn, n_kn)
    long_all = pd.concat([long_nh, long_kn], ignore_index=True)
    long_all["abs_r"] = long_all["spearman_r"].abs()

    flagged = long_all[long_all["abs_r"] > 0.7].copy()
    # cross-dataset overlap
    other_pairs = {
        "NHANES_2017_2020": set(
            zip(
                flagged.loc[flagged["dataset"] == "KNHANES_VIII", "set_b_feature"],
                flagged.loc[flagged["dataset"] == "KNHANES_VIII", "set_a_feature"],
            )
        ),
        "KNHANES_VIII": set(
            zip(
                flagged.loc[flagged["dataset"] == "NHANES_2017_2020", "set_b_feature"],
                flagged.loc[flagged["dataset"] == "NHANES_2017_2020", "set_a_feature"],
            )
        ),
    }
    flagged["flagged_in_other_dataset"] = [
        (b, a) in other_pairs[ds]
        for ds, b, a in zip(
            flagged["dataset"], flagged["set_b_feature"], flagged["set_a_feature"]
        )
    ]
    flagged = flagged[
        [
            "dataset",
            "set_b_feature",
            "set_a_feature",
            "spearman_r",
            "n_pairwise_complete",
            "flagged_in_other_dataset",
        ]
    ].sort_values(
        ["dataset", "spearman_r"], key=lambda s: s.abs() if s.name == "spearman_r" else s,
        ascending=[True, False],
    )
    flagged.to_csv(OUT / "high_correlation_pairs.csv", index=False)

    n_flag_nh = int((flagged["dataset"] == "NHANES_2017_2020").sum())
    n_flag_kn = int((flagged["dataset"] == "KNHANES_VIII").sum())
    overlap = int(
        flagged.loc[
            flagged["dataset"] == "NHANES_2017_2020", "flagged_in_other_dataset"
        ].sum()
    )
    print(f"D1: NHANES flagged pairs={n_flag_nh}; KNHANES flagged pairs={n_flag_kn}")
    print(f"D1: cross-dataset overlap (both flagged) pairs={overlap}")
    if not flagged.empty:
        print("D1: top flagged pairs:")
        print(flagged.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
