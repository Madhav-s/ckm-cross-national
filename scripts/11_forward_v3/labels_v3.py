"""In-memory CKM label variants for v3.2+ (no parquet rewrite)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from derived_variables import (  # noqa: E402
    assign_ckm_stage_option_b,
    kdigo_albuminuria_category,
    kdigo_category,
)

from paths import OUT_V3, SET_B_V2_INTERSECTION  # noqa: E402

PREVENT_THRESHOLD = 20.0


def load_feature_sets_v3_2() -> dict:
    base = pd.read_csv(SET_B_V2_INTERSECTION)["feature"].tolist()
    cfg = {
        "harmonized_25": base,
        "harmonized_26_with_prevent": base + ["prevent_10yr_total_cvd"],
    }
    path = OUT_V3 / "feature_sets_v3_2.yaml"
    OUT_V3.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg


def _row_stage_b(row: pd.Series) -> int | None:
    return assign_ckm_stage_option_b(
        sex=row.get("sex"),
        is_asian=row.get("is_asian"),
        bmi=row.get("bmi"),
        waist=row.get("waist"),
        hba1c=row.get("hba1c"),
        fasting_glucose=row.get("fasting_glucose"),
        triglycerides=row.get("triglycerides"),
        has_diabetes=row.get("has_diabetes"),
        has_hypertension=row.get("has_hypertension"),
        egfr=row.get("egfr_ckd_epi_2021"),
        uacr=row.get("uacr"),
        has_mi=row.get("self_reported_mi"),
        has_angina=row.get("self_reported_angina"),
        has_stroke=row.get("self_reported_stroke"),
        has_chd=row.get("self_reported_chd"),
        has_hf=row.get("self_reported_hf"),
        prevent_10yr_risk=row.get("prevent_10yr_total_cvd"),
    )


def attach_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ckm_stage_orig"] = pd.to_numeric(out["ckm_stage"], errors="coerce")
    out["ckm_stage_option_b"] = out.apply(_row_stage_b, axis=1)
    out["ckm_stage_option_b"] = pd.to_numeric(out["ckm_stage_option_b"], errors="coerce")
    y = out["ckm_stage_option_b"].astype("Int64")
    out["ckm_stage_option_c"] = y.copy()
    out.loc[out["ckm_stage_option_c"] == 3, "ckm_stage_option_c"] = 2
    out.loc[out["ckm_stage_option_c"] == 4, "ckm_stage_option_c"] = 3
    out["ckm_stage_option_c"] = out["ckm_stage_option_c"].astype("Int64")
    return out


def stage3_composition_table(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Among original Stage 3 rows: PREVENT-only / KDIGO-very-high-only / both."""
    s3 = df[df["ckm_stage_orig"] == 3].copy()
    n = len(s3)
    rows = []
    if n == 0:
        return pd.DataFrame(columns=["cohort", "trigger", "n", "pct_of_stage3"])
    for _, row in s3.iterrows():
        prevent = pd.notna(row.get("prevent_10yr_total_cvd")) and float(row["prevent_10yr_total_cvd"]) >= PREVENT_THRESHOLD
        kdigo_vh = row.get("kdigo_category") == "very high"
        if prevent and kdigo_vh:
            trig = "both"
        elif prevent:
            trig = "prevent_only"
        elif kdigo_vh:
            trig = "kdigo_very_high_only"
        else:
            trig = "other"
        rows.append(trig)
    for trig, cnt in pd.Series(rows).value_counts().items():
        pass
    out_rows = []
    for trig, cnt in pd.Series(rows).value_counts().items():
        out_rows.append(
            {
                "cohort": cohort,
                "trigger": trig,
                "n": int(cnt),
                "pct_of_stage3": 100 * cnt / n,
            }
        )
    return pd.DataFrame(out_rows)
