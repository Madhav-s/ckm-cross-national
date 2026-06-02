"""D4 - generate Table 1 stratified by ckm_stage.

Produces four CSVs:

- outputs/joint_qa/table1_nhanes_weighted.csv
- outputs/joint_qa/table1_nhanes_unweighted.csv
- outputs/joint_qa/table1_knhanes_weighted.csv
- outputs/joint_qa/table1_knhanes_unweighted.csv

Unweighted versions use the `tableone` package. Weighted versions are
computed manually (weighted median/IQR for continuous; weighted percentage
for categorical) because `tableone` 0.9.6 does not expose a survey-weight
argument.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tableone import TableOne


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "joint_qa"


CONTINUOUS_VARS = [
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
    "bun",
    "non_hdl",
    "tc_hdl_ratio",
    "tg_hdl_ratio",
    "ldl_hdl_ratio",
    "alt",
    "ast",
    "hemoglobin",
    "hematocrit",
    "platelets",
    "pa_met_min_week",
    "uric_acid",
    "mcv",
    "mch",
    "mchc",
]

CATEGORICAL_VARS_BASE = [
    "sex",
    "is_asian",
    "smoking_status",
    "has_diabetes",
    "has_hypertension",
    "on_antihypertensive",
    "on_lipid_lowering",
    "on_glucose_lowering",
    "alcohol_category",
    "pa_category",
    "education_2level",
    "income_quintile_harmonized",
]

NHANES_EXTRA_CATEGORICAL = ["ridreth3"]

GROUPBY = "ckm_stage"


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Linear-interpolation weighted quantile."""
    mask = ~np.isnan(values) & ~np.isnan(weights) & (weights > 0)
    v = values[mask]
    w = weights[mask]
    if v.size == 0:
        return np.nan
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cw = np.cumsum(w)
    cw_norm = (cw - 0.5 * w) / w.sum()
    return float(np.interp(q, cw_norm, v))


def _weighted_summary_continuous(series: pd.Series, w: pd.Series) -> str:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    weights = pd.to_numeric(w, errors="coerce").to_numpy(dtype=float)
    med = _weighted_quantile(values, weights, 0.5)
    q1 = _weighted_quantile(values, weights, 0.25)
    q3 = _weighted_quantile(values, weights, 0.75)
    if np.isnan(med):
        return ""
    return f"{med:.2f} [{q1:.2f}, {q3:.2f}]"


def _weighted_counts_pct(series: pd.Series, w: pd.Series) -> dict[str, str]:
    s = series.astype("string")
    weights = pd.to_numeric(w, errors="coerce")
    mask = s.notna() & weights.notna() & (weights > 0)
    s = s[mask]
    weights = weights[mask]
    total_w = float(weights.sum())
    if total_w == 0:
        return {}
    out: dict[str, str] = {}
    levels = sorted(s.dropna().unique().tolist(), key=lambda x: str(x))
    for level in levels:
        sel = s == level
        n = int(sel.sum())
        pct = 100.0 * float(weights[sel].sum()) / total_w
        out[str(level)] = f"{n} ({pct:.1f})"
    return out


def build_weighted_table1(
    df: pd.DataFrame,
    weight_col: str,
    continuous_vars: list[str],
    categorical_vars: list[str],
    groupby: str,
) -> pd.DataFrame:
    groups = sorted(
        [g for g in df[groupby].dropna().unique().tolist()]
    )
    columns = ["Overall"] + [f"{groupby}={int(g)}" for g in groups]

    n_overall = int(df.shape[0])
    n_w_overall = float(df[weight_col].sum())
    header_rows = [
        {"variable": "n (unweighted)", "level": "", **{c: "" for c in columns}},
        {"variable": "weighted N", "level": "", **{c: "" for c in columns}},
    ]
    header_rows[0]["Overall"] = f"{n_overall}"
    header_rows[1]["Overall"] = f"{n_w_overall:.0f}"
    for g in groups:
        sub = df[df[groupby] == g]
        header_rows[0][f"{groupby}={int(g)}"] = f"{len(sub)}"
        header_rows[1][f"{groupby}={int(g)}"] = f"{sub[weight_col].sum():.0f}"

    body_rows: list[dict[str, object]] = []
    for v in continuous_vars:
        if v not in df.columns:
            continue
        row = {"variable": v, "level": "median [Q1, Q3]"}
        row["Overall"] = _weighted_summary_continuous(df[v], df[weight_col])
        for g in groups:
            sub = df[df[groupby] == g]
            row[f"{groupby}={int(g)}"] = _weighted_summary_continuous(sub[v], sub[weight_col])
        body_rows.append(row)

    for v in categorical_vars:
        if v not in df.columns:
            continue
        levels = sorted(
            df[v].dropna().astype("string").unique().tolist(), key=lambda x: str(x)
        )
        overall_counts = _weighted_counts_pct(df[v], df[weight_col])
        per_group_counts = {
            g: _weighted_counts_pct(df[df[groupby] == g][v], df[df[groupby] == g][weight_col])
            for g in groups
        }
        for level in levels:
            row = {"variable": v, "level": level}
            row["Overall"] = overall_counts.get(level, "")
            for g in groups:
                row[f"{groupby}={int(g)}"] = per_group_counts[g].get(level, "")
            body_rows.append(row)

    return pd.DataFrame(header_rows + body_rows, columns=["variable", "level"] + columns)


def build_unweighted_table1(
    df: pd.DataFrame,
    continuous_vars: list[str],
    categorical_vars: list[str],
    groupby: str,
) -> pd.DataFrame:
    cols = [c for c in continuous_vars + categorical_vars if c in df.columns]
    cat = [c for c in categorical_vars if c in df.columns]
    t1 = TableOne(
        df,
        columns=cols,
        categorical=cat,
        groupby=groupby,
        nonnormal=continuous_vars,
        pval=False,
        smd=False,
        missing=False,
    )
    # tableone .tableone has multi-index columns; flatten by stacking 'Grouped by' label.
    table = t1.tableone.copy()
    if isinstance(table.columns, pd.MultiIndex):
        table.columns = [
            " | ".join(str(x) for x in tup if str(x) != "")
            for tup in table.columns.to_flat_index()
        ]
    table = table.reset_index().rename(columns={"index": "variable_level"})
    return table


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")

    nh_cat = CATEGORICAL_VARS_BASE + NHANES_EXTRA_CATEGORICAL
    kn_cat = CATEGORICAL_VARS_BASE  # KNHANES has no ridreth3

    print("Building NHANES weighted Table 1...")
    nhw = build_weighted_table1(
        nhanes, "WTMECPRP", CONTINUOUS_VARS, nh_cat, GROUPBY
    )
    nhw.to_csv(OUT / "table1_nhanes_weighted.csv", index=False)

    print("Building NHANES unweighted Table 1...")
    nhu = build_unweighted_table1(nhanes, CONTINUOUS_VARS, nh_cat, GROUPBY)
    nhu.to_csv(OUT / "table1_nhanes_unweighted.csv", index=False)

    print("Building KNHANES weighted Table 1...")
    knw = build_weighted_table1(
        knhanes, "wt_itvex_3yr", CONTINUOUS_VARS, kn_cat, GROUPBY
    )
    knw.to_csv(OUT / "table1_knhanes_weighted.csv", index=False)

    print("Building KNHANES unweighted Table 1...")
    knu = build_unweighted_table1(knhanes, CONTINUOUS_VARS, kn_cat, GROUPBY)
    knu.to_csv(OUT / "table1_knhanes_unweighted.csv", index=False)

    for name, df in [
        ("table1_nhanes_weighted.csv", nhw),
        ("table1_nhanes_unweighted.csv", nhu),
        ("table1_knhanes_weighted.csv", knw),
        ("table1_knhanes_unweighted.csv", knu),
    ]:
        print(f"  {name}: shape={df.shape}")


if __name__ == "__main__":
    main()
