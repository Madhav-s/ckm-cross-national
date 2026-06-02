"""4-class CKM label creation and distribution audit."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))

from data_io import load_cohort  # noqa: E402
from labels_v3 import attach_labels  # noqa: E402
from split_io import load_v2_split  # noqa: E402

from paths_v6 import LABEL_4, LABEL_5  # noqa: E402


def map_to_4class(option_b: pd.Series) -> pd.Series:
    y = option_b.astype("Int64")
    out = y.copy()
    out[out == 3] = 2
    out[out == 4] = 3
    return out.astype("Int64")


def build_v6_frame(cohort: str) -> pd.DataFrame:
    sub = attach_labels(load_cohort(cohort))
    sub = sub[sub["ckm_stage_orig"].notna()].reset_index(drop=True)
    sub[LABEL_4] = map_to_4class(sub[LABEL_5])
    return sub


def stage_distribution(df: pd.DataFrame, cohort: str, *, split: str, idx: pd.Index | None = None) -> list[dict]:
    sub = df.loc[idx] if idx is not None else df
    rows = []
    for label_col, n_classes in ((LABEL_5, 5), (LABEL_4, 4)):
        y = sub[label_col].astype(int)
        n = len(y)
        for stage in range(n_classes):
            cnt = int((y == stage).sum())
            rows.append(
                {
                    "cohort": cohort,
                    "split": split,
                    "label_scheme": "5class" if label_col == LABEL_5 else "4class",
                    "stage": stage,
                    "n": cnt,
                    "proportion": cnt / n if n else 0.0,
                }
            )
    return rows


def distribution_tables(df: pd.DataFrame, cohort: str) -> pd.DataFrame:
    train_idx, test_idx = load_v2_split(cohort)
    rows = []
    rows.extend(stage_distribution(df, cohort, split="overall"))
    rows.extend(stage_distribution(df, cohort, split="train", idx=df.index[train_idx]))
    rows.extend(stage_distribution(df, cohort, split="test", idx=df.index[test_idx]))
    return pd.DataFrame(rows)


def merged_class_test_count(df: pd.DataFrame, cohort: str) -> int:
    _, test_idx = load_v2_split(cohort)
    y = df.iloc[test_idx][LABEL_4].astype(int)
    return int((y == 2).sum())
