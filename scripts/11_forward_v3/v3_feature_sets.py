"""Build and load v3 feature set definitions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from data_io import load_cohort
from paths import FEATURE_SETS_V3, OUT_V3, SET_B_V2_INTERSECTION


def load_harmonized_v3() -> list[str]:
    df = pd.read_csv(SET_B_V2_INTERSECTION)
    return df["feature"].tolist()


def build_feature_sets_v3() -> dict:
    harmonized = load_harmonized_v3()
    nhanes = load_cohort("NHANES")
    knhanes = load_cohort("KNHANES")
    native_nhanes = harmonized + [c for c in ("hscrp_mg_l", "lux_cap") if c in nhanes.columns]
    kn_only = [c for c in nhanes.columns if c in knhanes.columns and c not in harmonized]
    kn_only = [
        c
        for c in kn_only
        if c not in {
            "SEQN",
            "WTMECPRP",
            "WTINTPRP",
            "SDMVSTRA",
            "SDMVPSU",
            "ckm_stage",
            "pipeline_version",
        }
        and not c.startswith("self_reported")
        and "ckd" not in c.lower()
        and "cvd" not in c.lower()
        and "stage" not in c.lower()
    ]
    native_knhanes = harmonized + [c for c in kn_only if knhanes[c].notna().mean() < 0.95][:0]
    cfg = {
        "harmonized_v3": harmonized,
        "native_nhanes": native_nhanes,
        "native_knhanes": harmonized,
        "native_knhanes_note": "No KNHANES-only biomarkers beyond harmonized intersection in processed parquet.",
        "n_harmonized": len(harmonized),
        "n_native_nhanes": len(native_nhanes),
        "n_native_knhanes": len(harmonized),
    }
    OUT_V3.mkdir(parents=True, exist_ok=True)
    FEATURE_SETS_V3.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def load_feature_sets_v3() -> dict:
    if not FEATURE_SETS_V3.exists():
        return build_feature_sets_v3()
    with FEATURE_SETS_V3.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def features_for_cohort(model_class: str, cohort: str) -> list[str]:
    cfg = load_feature_sets_v3()
    if model_class == "harmonized":
        return cfg["harmonized_v3"]
    if cohort.upper() == "NHANES":
        return cfg["native_nhanes"]
    return cfg["native_knhanes"]
