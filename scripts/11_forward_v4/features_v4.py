"""Feature set v4: Set B v2 (25) + egfr_ckd_epi_2021."""

from __future__ import annotations

import yaml

from paths_v4 import EGFR_COL, FEATURE_SETS_V2, FEATURE_SET_V4, SET_B_V2_INTERSECTION


def load_set_b_v2() -> list[str]:
    df = __import__("pandas").read_csv(SET_B_V2_INTERSECTION)
    if "feature" in df.columns:
        return df["feature"].tolist()
    with FEATURE_SETS_V2.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return list(cfg["set_b_v2_features"])


def load_feature_set_v4() -> list[str]:
    feats = load_set_b_v2()
    if EGFR_COL not in feats:
        feats = feats + [EGFR_COL]
    return feats


def write_feature_set_v4_manifest() -> list[str]:
    feats = load_feature_set_v4()
    FEATURE_SET_V4.parent.mkdir(parents=True, exist_ok=True)
    with FEATURE_SET_V4.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "feature_set_v4": feats,
                "n_features": len(feats),
                "set_b_v2_count": len(load_set_b_v2()),
                "added": [EGFR_COL],
                "label": "albuminuria_uacr30",
                "label_uses_egfr": False,
            },
            fh,
            sort_keys=False,
        )
    return feats
