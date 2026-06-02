"""v6.3 feature set: Set B v2 (25) + MetS derived (identical to v6.2; no ECG predictor)."""

from __future__ import annotations

import pandas as pd

from paths_v6_3 import SET_B_V2

METS_DERIVED = [
    "mets_component_count",
    "mets_fasting_missing",
    "mets_z_score",
    "mets_z_missing",
]


def set_b_v2_features() -> list[str]:
    return pd.read_csv(SET_B_V2)["feature"].tolist()


def feature_set_v6_3() -> list[str]:
    return set_b_v2_features() + METS_DERIVED
