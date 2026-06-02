"""Feature set definitions for CKD/CVD extension."""

from __future__ import annotations

from pathlib import Path

import yaml

from common import SET_B_FEATURES

ROOT = Path(__file__).resolve().parents[2]
FEATURE_YAML = ROOT / "outputs" / "ckd_cvd" / "feature_sets.yaml"

SET_A_FEATURES = [
    "age",
    "sex",
    "is_asian",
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
    "smoking_current",
    "has_diabetes",
    "has_hypertension",
]

CATEGORICAL_CKD_CVD = ["alcohol_category", "pa_category", "education_2level", "sex", "smoking_current"]


def load_feature_config() -> dict:
    with FEATURE_YAML.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def base_ab_features(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_feature_config()
    a = list(cfg.get("set_a_features", SET_A_FEATURES))
    b = list(cfg.get("set_b_features", SET_B_FEATURES))
    seen: set[str] = set()
    out: list[str] = []
    for f in a + b:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _minus(features: list[str], exclude: list[str]) -> list[str]:
    ex = set(exclude)
    return [f for f in features if f not in ex]


def feature_list_for_outcome(outcome_key: str, *, intersection: bool = False) -> list[str]:
    cfg = load_feature_config()
    base = base_ab_features(cfg)
    always = cfg.get("always_exclude", [])
    ckd_ex = cfg.get("ckd_model_exclude", [])
    cvd_ex = cfg.get("cvd_model_exclude", [])

    if intersection or outcome_key == "stage4_ckm":
        exclude = list(set(always + ckd_ex + cvd_ex))
        return _minus(base, exclude)

    if outcome_key in ("ckd_lab", "ckd_severe", "ckd_self_report"):
        return _minus(base, list(set(always + ckd_ex)))

    if outcome_key in ("cvd", "cvd_med_augmented"):
        return _minus(base, list(set(always + cvd_ex)))

    raise ValueError(f"Unknown outcome key: {outcome_key}")
