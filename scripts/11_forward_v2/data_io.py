"""Load harmonized cohorts and attach outcomes."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from outcome_definitions import construct_outcomes  # noqa: E402
from paths import DATA_KNHANES, DATA_NHANES


def load_cohort(name: str) -> pd.DataFrame:
    path = DATA_NHANES if name.upper() == "NHANES" else DATA_KNHANES
    df = pd.read_parquet(path)
    outcomes = construct_outcomes(df, cohort=name.upper())
    return pd.concat([df, outcomes], axis=1)


def survey_weight(df: pd.DataFrame, cohort: str) -> pd.Series | None:
    if cohort.upper() == "NHANES" and "WTMECPRP" in df.columns:
        return pd.to_numeric(df["WTMECPRP"], errors="coerce")
    if "wt_itvex_3yr" in df.columns:
        return pd.to_numeric(df["wt_itvex_3yr"], errors="coerce")
    return None


def psu_strata(df: pd.DataFrame, cohort: str) -> tuple[pd.Series | None, pd.Series | None]:
    if cohort.upper() == "NHANES":
        return (
            pd.to_numeric(df.get("SDMVPSU"), errors="coerce"),
            pd.to_numeric(df.get("SDMVSTRA"), errors="coerce"),
        )
    return (
        df.get("psu"),
        pd.to_numeric(df.get("kstrata"), errors="coerce"),
    )
