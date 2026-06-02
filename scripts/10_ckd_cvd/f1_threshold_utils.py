"""F1-optimal threshold utilities for CKD/CVD F1 improvement pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from metrics_utils import (
    METRIC_NAMES,
    bootstrap_confusion_cis,
    confusion_metrics,
    metrics_to_rows,
    youden_threshold,
)

THRESHOLD_GRID = np.arange(0.05, 0.96, 0.01)


def f1_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return (best_threshold, best_train_f1) maximizing F1 on training data."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    best_t, best_f1 = 0.5, -1.0
    for t in THRESHOLD_GRID:
        m = confusion_metrics(y, p, float(t), sample_weight=sample_weight)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return best_t, best_f1


def evaluate_at_threshold(
    y_train: np.ndarray,
    p_train: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    *,
    sw_train: np.ndarray | None = None,
    sw_test: np.ndarray | None = None,
    n_boot: int,
    seed: int,
    dataset: str,
    outcome: str,
    model: str,
    weight_spec: str,
    use_f1_optimal: bool = True,
    fixed_threshold: float | None = None,
) -> tuple[list[dict], float]:
    """Evaluate test metrics at f1_optimal or fixed threshold; return rows + threshold."""
    if use_f1_optimal:
        sw_sel = sw_train if weight_spec == "weighted" else None
        tval, _ = f1_optimal_threshold(y_train, p_train, sample_weight=sw_sel)
        ttype = "f1_optimal"
    else:
        tval = fixed_threshold if fixed_threshold is not None else youden_threshold(y_train, p_train)
        ttype = "youden_train"

    prob_col_sw = sw_test if weight_spec == "weighted" else None
    cis = bootstrap_confusion_cis(
        y_test,
        p_test,
        tval,
        n_boot=n_boot,
        seed=seed,
        sample_weight=prob_col_sw,
    )
    rows = metrics_to_rows(
        dataset,
        model,
        ttype,
        tval,
        cis,
        outcome=outcome,
        weight_spec=weight_spec,
    )
    return rows, tval


def append_f1_optimal_rows(csv_path: Path, new_rows: list[dict]) -> None:
    """Idempotent append: remove prior f1_optimal rows, then concat."""
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[existing.threshold_type != "f1_optimal"]
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        combined = pd.DataFrame(new_rows)
    combined.to_csv(csv_path, index=False)


def f1_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    *,
    sample_weight: np.ndarray | None = None,
) -> float:
    return confusion_metrics(
        y_true, y_prob, threshold, sample_weight=sample_weight
    )["f1"]
