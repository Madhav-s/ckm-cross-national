"""v6.2 feature set: Set B v2 (25) + MetS derived columns."""

from __future__ import annotations

import pandas as pd

from paths_v6_2 import SET_B_V2

METS_DERIVED = [
    "mets_component_count",
    "mets_fasting_missing",
    "mets_z_score",
    "mets_z_missing",
]


def set_b_v2_features() -> list[str]:
    return pd.read_csv(SET_B_V2)["feature"].tolist()


def feature_set_v6_2() -> list[str]:
    return set_b_v2_features() + METS_DERIVED


def sensitivity_no_mets_derived() -> list[str]:
    return set_b_v2_features()


def sensitivity_no_socioeconomic() -> list[str]:
    drop = {"education_2level", "indfmpir", "income_quintile_harmonized"}
    return [f for f in feature_set_v6_2() if f not in drop]
