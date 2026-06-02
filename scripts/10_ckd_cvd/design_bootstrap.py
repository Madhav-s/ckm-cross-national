"""Cohort survey-design column mapping for PSU bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG


@dataclass(frozen=True)
class DesignCols:
    stratum_col: str
    psu_col: str
    weight_col: str


DESIGN_MAP = {
    "nhanes": DesignCols("SDMVSTRA", "SDMVPSU", "WTMECPRP"),
    "knhanes": DesignCols("kstrata", "psu", "wt_itvex_3yr"),
}

CONFIG_BY_PREFIX = {
    "nhanes": NHANES_CONFIG,
    "knhanes": KNHANES_CONFIG,
}


def get_design_arrays(df: pd.DataFrame, idx: np.ndarray, cohort_prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = DESIGN_MAP[cohort_prefix]
    sub = df.iloc[idx]
    stratum = sub[cols.stratum_col].to_numpy()
    psu = sub[cols.psu_col].astype(str).to_numpy()
    weight = sub[cols.weight_col].astype(float).to_numpy()
    return stratum, psu, weight
