"""v6.3 label definitions: Option B + optional ECG-augmented Stage 3."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))

from derived_variables import (  # noqa: E402
    _KDIGO_HEATMAP,
    assign_ckm_stage_option_b,
    kdigo_egfr_category,
)
from split_io import load_v2_split  # noqa: E402

from paths_v6_3 import (  # noqa: E402
    ECG_FLAG,
    LABEL_4,
    LABEL_4_ECG,
    LABEL_4_SEVERE_ALB,
    OUT_AUDIT,
)

LABEL_5 = "ckm_stage_option_b"
LABEL_5_ECG = "ckm_stage_option_b_ecg"
LABEL_5_SEVERE_ALB = "ckm_stage_option_b_severe_alb"


def kdigo_albuminuria_category_severe_alb(uacr: float) -> str | None:
    """Albuminuria for severe-alb sensitivity: only UACR >= 300 mg/g counts as elevated (A3)."""
    if pd.isna(uacr):
        return None
    uacr = float(uacr)
    if uacr < 300.0:
        return "A1"
    return "A3"


def kdigo_category_severe_alb(egfr: float, uacr: float) -> str | None:
    g = kdigo_egfr_category(egfr)
    a = kdigo_albuminuria_category_severe_alb(uacr)
    if g is None or a is None:
        return None
    return _KDIGO_HEATMAP[(g, a)]


def assign_ckm_stage_option_b_severe_alb(row: pd.Series) -> int | None:
    """Option B staging with KDIGO very-high requiring severely increased albuminuria (UACR >= 300)."""
    base = assign_ckm_stage_option_b(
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
    if base is None or base == 4:
        return base
    kdigo_std = row.get("kdigo_category")
    kdigo_sev = kdigo_category_severe_alb(row.get("egfr_ckd_epi_2021"), row.get("uacr"))
    if base == 3 and kdigo_std == "very high" and kdigo_sev != "very high":
        return 2
    if kdigo_sev == "very high":
        return 3
    return base


def attach_severe_albuminuria_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[LABEL_5_SEVERE_ALB] = out.apply(assign_ckm_stage_option_b_severe_alb, axis=1)
    out[LABEL_5_SEVERE_ALB] = pd.to_numeric(out[LABEL_5_SEVERE_ALB], errors="coerce")
    out[LABEL_4_SEVERE_ALB] = map_to_4class(out[LABEL_5_SEVERE_ALB])
    return out


def map_to_4class(option_b: pd.Series) -> pd.Series:
    """Merge Option B stages 2+3; renumber stage 4 -> 3."""
    y = option_b.astype("Int64")
    out = y.copy()
    out[out == 3] = 2
    out[out == 4] = 3
    return out.astype("Int64")


def build_stage5_ecg_augmented(option_b: pd.Series, ecg: pd.Series) -> pd.Series:
    """Stage 3 if KDIGO very-high (Option B stage 3) OR ecg_subclinical_cvd == 1."""
    ob = option_b.astype("Int64")
    out = ob.copy()
    ecg_pos = ecg == 1
    # Promote non-stage-4 participants with ECG abnormality to stage 3
    bump = ecg_pos & (ob < 3)
    out.loc[bump] = 3
    return out.astype("Int64")


def attach_ecg_labels(
    df: pd.DataFrame,
    ecg: pd.Series,
    *,
    cohort: str,
    ecg_augmentation_active: bool,
) -> pd.DataFrame:
    out = df.copy()
    out[ECG_FLAG] = ecg
    out[LABEL_5_ECG] = build_stage5_ecg_augmented(out[LABEL_5], ecg)
    out[LABEL_4_ECG] = map_to_4class(out[LABEL_5_ECG])
    if not ecg_augmentation_active and cohort.upper() == "KNHANES":
        # Kidney-only target retained when KNHANES ECG unavailable
        out[LABEL_4_ECG] = out[LABEL_4]
        out[LABEL_5_ECG] = out[LABEL_5]
    elif not ecg_augmentation_active:
        # NHANES: no ECG data — labels identical to v6.2 kidney-only
        out[LABEL_4_ECG] = out[LABEL_4]
        out[LABEL_5_ECG] = out[LABEL_5]
    return out


def stage_distribution(
    df: pd.DataFrame,
    cohort: str,
    *,
    label_col: str,
    split: str,
    idx: pd.Index | None = None,
    label_scheme: str,
) -> list[dict]:
    sub = df.loc[idx] if idx is not None else df
    y = sub[label_col].astype(int)
    n = len(y)
    n_classes = int(y.max()) + 1 if n else 4
    rows = []
    for stage in range(n_classes):
        cnt = int((y == stage).sum())
        rows.append(
            {
                "cohort": cohort,
                "split": split,
                "label_scheme": label_scheme,
                "label_column": label_col,
                "stage": stage,
                "n": cnt,
                "proportion": cnt / n if n else 0.0,
            }
        )
    return rows


def distribution_tables(df: pd.DataFrame, cohort: str, label_col: str, scheme: str) -> pd.DataFrame:
    train_idx, test_idx = load_v2_split(cohort)
    rows = []
    rows.extend(stage_distribution(df, cohort, label_col=label_col, split="overall", label_scheme=scheme))
    rows.extend(
        stage_distribution(df, cohort, label_col=label_col, split="train", idx=df.index[train_idx], label_scheme=scheme)
    )
    rows.extend(
        stage_distribution(df, cohort, label_col=label_col, split="test", idx=df.index[test_idx], label_scheme=scheme)
    )
    return pd.DataFrame(rows)


def ecg_uplift_counts(df: pd.DataFrame, cohort: str, *, split: str = "test") -> dict:
    """Count participants promoted from Option B stage 2 -> stage 3 by ECG."""
    _, test_idx = load_v2_split(cohort)
    idx = test_idx if split == "test" else df.index
    sub = df.iloc[idx] if split == "test" else df
    ob = sub[LABEL_5].astype(int)
    ecg5 = sub[LABEL_5_ECG].astype(int)
    promoted = int(((ob == 2) & (ecg5 == 3)).sum())
    merged_ecg = int((sub[LABEL_4_ECG].astype(int) == 2).sum())
    merged_v62 = int((sub[LABEL_4].astype(int) == 2).sum())
    return {
        "cohort": cohort,
        "split": split,
        "n_promoted_stage2_to_stage3_ecg": promoted,
        "merged_class2_n_ecg_label": merged_ecg,
        "merged_class2_n_v62_label": merged_v62,
    }


def load_ecg_augmentation_flag() -> bool:
    meta_path = OUT_AUDIT / "ecg_audit_metadata.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return not bool(meta.get("skip_ecg_label_augmentation", True))
