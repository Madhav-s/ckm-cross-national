"""Generate reversed 1/3 train, 2/3 test splits per cohort × outcome."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from split_robustness.constants import (
    OUT_ROOT,
    OUTCOMES,
    SEED,
    STRATIFY_PP_TOLERANCE,
    TRAIN_FRAC,
    TRAIN_FRAC_TOLERANCE,
)


def reversed_class_stratified_split(
    y: np.ndarray,
    *,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign exactly floor(n/3) per class to train; remainder to test."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        shuffled = rng.permutation(idx)
        n_train = len(shuffled) // 3
        train_parts.append(shuffled[:n_train])
        test_parts.append(shuffled[n_train:])
    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    return train_idx, test_idx


def validate_split(
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    cohort: str,
    outcome: str,
) -> None:
    n = len(y)
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    if train_set & test_set:
        raise ValueError(f"{cohort}/{outcome}: train and test overlap")
    if len(train_set | test_set) != n:
        raise ValueError(f"{cohort}/{outcome}: train+test does not cover all rows")
    train_frac = len(train_idx) / n
    if abs(train_frac - TRAIN_FRAC) > TRAIN_FRAC_TOLERANCE:
        raise ValueError(
            f"{cohort}/{outcome}: train fraction {train_frac:.4f} "
            f"outside tolerance of {TRAIN_FRAC:.4f} ± {TRAIN_FRAC_TOLERANCE}"
        )
    prev_train = float(y[train_idx].mean())
    prev_test = float(y[test_idx].mean())
    if abs(prev_train - prev_test) > STRATIFY_PP_TOLERANCE:
        raise ValueError(
            f"{cohort}/{outcome}: class prevalence differs by "
            f"{abs(prev_train - prev_test):.4f} (> {STRATIFY_PP_TOLERANCE}): "
            f"train={prev_train:.4f}, test={prev_test:.4f}"
        )


def export_split_csv(
    df: pd.DataFrame,
    id_col: str,
    outcome: str,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cohort: str,
) -> Path:
    path = OUT_ROOT / f"split_indices_{cohort}_{outcome}.csv"
    rows: list[dict[str, Any]] = []
    for split_name, idx in [("train", train_idx), ("test", test_idx)]:
        for row_i in idx:
            rows.append(
                {
                    "row_index": int(row_i),
                    "patient_id": df.iloc[row_i][id_col],
                    "split": split_name,
                    "outcome": outcome,
                    "label": int(y[row_i]),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def build_all_splits(cohorts: dict[str, dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Return {(cohort, outcome): {train_idx, test_idx, y, stats}}."""
    splits: dict[tuple[str, str], dict[str, Any]] = {}
    for prefix, bundle in cohorts.items():
        df = bundle["df"]
        cfg = bundle["cfg"]
        outcomes = bundle["outcomes"]
        for outcome in OUTCOMES:
            if outcome not in outcomes.columns:
                continue
            y = outcomes[outcome].fillna(0).astype(int).to_numpy()
            train_idx, test_idx = reversed_class_stratified_split(y, seed=SEED)
            validate_split(y, train_idx, test_idx, cohort=prefix, outcome=outcome)
            export_split_csv(df, cfg.id_col, outcome, y, train_idx, test_idx, prefix)
            stats = {
                "n_total": len(y),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "train_frac": len(train_idx) / len(y),
                "prev_train": float(y[train_idx].mean()),
                "prev_test": float(y[test_idx].mean()),
            }
            splits[(prefix, outcome)] = {
                "train_idx": train_idx,
                "test_idx": test_idx,
                "y": y,
                "stats": stats,
            }
            print(
                f"  split {prefix}/{outcome}: train={stats['n_train']} "
                f"({stats['train_frac']:.3f}), test={stats['n_test']}, "
                f"prev train={stats['prev_train']:.4f} test={stats['prev_test']:.4f}",
                flush=True,
            )
    return splits
