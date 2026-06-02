"""Feature set v5: Set B v2 (25) + egfr_ckd_epi_2021 + uacr."""

from __future__ import annotations

import yaml

from paths_v5 import EGFR_COL, FEATURE_SETS_V2, FEATURE_SET_V5, SET_B_V2_INTERSECTION, UACR_COL


def load_set_b_v2() -> list[str]:
    df = __import__("pandas").read_csv(SET_B_V2_INTERSECTION)
    if "feature" in df.columns:
        return df["feature"].tolist()
    with FEATURE_SETS_V2.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return list(cfg["set_b_v2_features"])


def load_feature_set_v5() -> list[str]:
    feats = load_set_b_v2()
    for col in (EGFR_COL, UACR_COL):
        if col not in feats:
            feats = feats + [col]
    return feats


def write_feature_set_v5_manifest() -> list[str]:
    feats = load_feature_set_v5()
    FEATURE_SET_V5.parent.mkdir(parents=True, exist_ok=True)
    with FEATURE_SET_V5.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "feature_set_v5": feats,
                "n_features": len(feats),
                "set_b_v2_count": len(load_set_b_v2()),
                "added": [EGFR_COL, UACR_COL],
                "label": "cardio_metabolic_disease",
                "label_uses_egfr": False,
                "label_uses_uacr": False,
                "uacr_formula_nhanes": "harmonized uacr = URXUMA/URXUCR*100 mg/g (URDACT not in export)",
                "uacr_formula_knhanes": "harmonized uacr = urine_albumin/urine_creatinine*100 mg/g",
            },
            fh,
            sort_keys=False,
        )
    return feats
