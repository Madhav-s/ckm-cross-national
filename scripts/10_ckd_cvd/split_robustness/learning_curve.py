"""Learning curves: LR AUROC vs training fraction with fixed 10% holdout."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from feature_sets import feature_list_for_outcome  # noqa: E402
from phase4_runner import tune_logreg  # noqa: E402
from prep_data import prep_xy_custom  # noqa: E402

from split_robustness.constants import (  # noqa: E402
    HOLDOUT_FRAC,
    LEARNING_FRACS,
    OUT_ROOT,
    OUTCOMES,
    SEED,
)


def _stratified_subsample(
    pool_idx: np.ndarray,
    y: np.ndarray,
    n_train: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_train >= len(pool_idx):
        return pool_idx.copy()
    parts: list[np.ndarray] = []
    for label in (0, 1):
        cls_idx = pool_idx[y[pool_idx] == label]
        n_cls = len(cls_idx)
        if n_cls == 0:
            continue
        n_from_cls = int(round(n_train * n_cls / len(pool_idx)))
        n_from_cls = min(n_from_cls, n_cls)
        if n_from_cls > 0:
            chosen = rng.choice(cls_idx, size=n_from_cls, replace=False)
            parts.append(chosen)
    selected = np.concatenate(parts) if parts else np.array([], dtype=int)
    if len(selected) < n_train:
        remaining = np.setdiff1d(pool_idx, selected)
        extra = min(n_train - len(selected), len(remaining))
        if extra > 0:
            extra_idx = rng.choice(remaining, size=extra, replace=False)
            selected = np.concatenate([selected, extra_idx])
    return selected[:n_train]


def run_learning_curves(cohorts: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict] = []
    for prefix, bundle in cohorts.items():
        df = bundle["df"]
        outcomes = bundle["outcomes"]
        for outcome in OUTCOMES:
            if outcome not in outcomes.columns:
                continue
            y = outcomes[outcome].fillna(0).astype(int).to_numpy()
            n = len(y)
            all_idx = np.arange(n)
            # sklearn returns (train, test); test_size=10% → holdout is 10%, pool is 90%
            pool_idx, holdout_idx = train_test_split(
                all_idx,
                test_size=HOLDOUT_FRAC,
                random_state=SEED,
                stratify=y,
            )
            features = feature_list_for_outcome(outcome)
            y_hold = y[holdout_idx]

            for frac in LEARNING_FRACS:
                n_train = max(2, int(round(frac * n)))
                n_train = min(n_train, len(pool_idx))
                frac_rng = np.random.default_rng(SEED + int(round(frac * 10000)))
                train_idx = _stratified_subsample(pool_idx, y, n_train, frac_rng)

                X_tr_df, y_tr, imp = prep_xy_custom(
                    df, train_idx, y[train_idx], features
                )
                X_ho_df, y_ho, _ = prep_xy_custom(
                    df, holdout_idx, y_hold, features, imp
                )
                X_tr = X_tr_df.to_numpy(dtype=float)
                X_ho = X_ho_df.to_numpy(dtype=float)

                params = tune_logreg(X_tr, y_tr, None, SEED)
                lr = LogisticRegression(
                    penalty="l2",
                    C=params["C"],
                    solver="lbfgs",
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=SEED,
                )
                lr.fit(X_tr, y_tr)
                p_ho = lr.predict_proba(X_ho)[:, 1]
                if len(np.unique(y_ho)) < 2:
                    auroc = float("nan")
                else:
                    auroc = float(roc_auc_score(y_ho, p_ho))

                rows.append(
                    {
                        "cohort": prefix,
                        "outcome": outcome,
                        "train_frac_of_full_n": frac,
                        "n_train": len(train_idx),
                        "n_holdout": len(holdout_idx),
                        "holdout_auroc": auroc,
                    }
                )

            sub = pd.DataFrame([r for r in rows if r["cohort"] == prefix and r["outcome"] == outcome])
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(
                sub["train_frac_of_full_n"] * 100,
                sub["holdout_auroc"],
                "o-",
                linewidth=2,
            )
            ax.axvline(33.3, color="gray", linestyle="--", alpha=0.7, label="reversed train %")
            ax.axvline(67.0, color="gray", linestyle=":", alpha=0.7, label="primary train %")
            ax.set_xlabel("Training fraction (% of full cohort)")
            ax.set_ylabel("AUROC on 10% holdout")
            ax.set_title(f"Learning curve — {prefix} {outcome}")
            ax.legend(fontsize=8)
            ax.set_ylim(0.4, 1.0)
            fig.tight_layout()
            png_path = OUT_ROOT / f"learning_curve_{prefix}_{outcome}.png"
            fig.savefig(png_path, dpi=120)
            plt.close(fig)
            print(f"  learning curve {prefix}/{outcome} -> {png_path.name}", flush=True)

    out = pd.DataFrame(rows)
    path = OUT_ROOT / "learning_curve_data.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path}", flush=True)
    return out
