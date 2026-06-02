"""Experiment 5: Balanced Random Forest vs primary LR/RF."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from feature_sets import feature_list_for_outcome  # noqa: E402
from phase4_runner import TUNERS  # noqa: E402
from prep_data import prep_xy_custom  # noqa: E402

from f1_internal_experiments.constants import (  # noqa: E402
    F1_WIN_VS_RF,
    OUTCOME,
    OUT_ROOT,
    PRIMARY_RF_F1,
    PRIMARY_RF_AUROC,
    SEED,
)
from f1_internal_experiments.load_data import load_nhanes_ckd_lab  # noqa: E402
from f1_internal_experiments.metrics import (  # noqa: E402
    comparison_to_primary,
    comparison_to_rf,
    evaluate_test_metrics,
    write_comparison_csv,
)

EXP5_ROOT = OUT_ROOT / "exp5_balanced_rf"
N_FOLDS = 5


def _top15_importances(model, feature_names: list[str]) -> pd.DataFrame:
    imp = model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": imp})
    return df.sort_values("importance", ascending=False).head(15)


def run_exp5(bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    if bundle is None:
        bundle = load_nhanes_ckd_lab()
    EXP5_ROOT.mkdir(parents=True, exist_ok=True)

    df = bundle["df"]
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    y = bundle["y"]
    cfg = bundle["cfg"]

    features = feature_list_for_outcome(OUTCOME)
    X_tr_df, y_tr, imp = prep_xy_custom(df, train_idx, y[train_idx], features)
    X_te_df, y_te, _ = prep_xy_custom(df, test_idx, y[test_idx], features, imp)
    X_tr = X_tr_df.to_numpy(dtype=float)
    X_te = X_te_df.to_numpy(dtype=float)

    brf = BalancedRandomForestClassifier(
        sampling_strategy="auto",
        replacement=True,
        random_state=SEED,
        n_jobs=-1,
    )
    param_grid = {
        "n_estimators": [200, 500, 1000],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 5, 10],
    }
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    gs = GridSearchCV(
        brf,
        param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_tr, y_tr)
    best = gs.best_estimator_
    best_params = gs.best_params_

    p_tr = best.predict_proba(X_tr)[:, 1]
    p_te = best.predict_proba(X_te)[:, 1]
    m = evaluate_test_metrics(
        y_tr, p_tr, y_te, p_te, cfg=cfg, df=df, test_idx=test_idx
    )

    test_prev = float(y_te.mean())
    cmp_lr = comparison_to_primary(
        m,
        experiment="exp5_balanced_rf",
        train_n=len(train_idx),
        test_n=len(test_idx),
        test_prevalence=test_prev,
    )
    cmp_rf = comparison_to_rf(
        m,
        experiment="exp5_balanced_rf",
        train_n=len(train_idx),
        test_n=len(test_idx),
        test_prevalence=test_prev,
    )
    write_comparison_csv(EXP5_ROOT / "comparison_to_primary_lr.csv", cmp_lr)
    write_comparison_csv(EXP5_ROOT / "comparison_to_primary_rf.csv", cmp_rf)

    rf_params = TUNERS["random_forest"](X_tr, y_tr, None, SEED)
    primary_rf = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        min_samples_leaf=rf_params["min_samples_leaf"],
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    primary_rf.fit(X_tr, y_tr)

    brf_top = _top15_importances(best, features)
    rf_top = _top15_importances(primary_rf, features)
    imp_merged = brf_top.merge(
        rf_top,
        on="feature",
        how="outer",
        suffixes=("_balanced_rf", "_primary_rf"),
    ).fillna(0.0)
    imp_merged = imp_merged.sort_values("importance_balanced_rf", ascending=False).head(15)
    imp_merged.to_csv(EXP5_ROOT / "feature_importances_top15.csv", index=False)

    result_row = {
        "experiment": "exp5_balanced_rf",
        "train_n": len(train_idx),
        "test_n": len(test_idx),
        "test_prevalence": test_prev,
        "cv_best_mean_f1": float(gs.best_score_),
        **best_params,
        **{k: m[k] for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv", "threshold"]},
    }
    pd.DataFrame([result_row]).to_csv(EXP5_ROOT / "balanced_rf_results.csv", index=False)
    (EXP5_ROOT / "best_hyperparameters.json").write_text(
        json.dumps(best_params, indent=2), encoding="utf-8"
    )

    delta_rf = m["f1"] - PRIMARY_RF_F1
    rf_win = delta_rf >= F1_WIN_VS_RF
    summary = f"""# Experiment 5: Balanced Random Forest

## Best hyperparameters (CV F1 = {gs.best_score_:.4f})

```json
{json.dumps(best_params, indent=2)}
```

## Test results (n={len(test_idx)})

| Metric | Balanced RF | Primary LR | Primary RF |
|--------|-------------|------------|------------|
| F1 | {m['f1']:.3f} | — | {PRIMARY_RF_F1:.3f} |
| AUROC | {m['auroc']:.3f} | — | {PRIMARY_RF_AUROC:.3f} |
| Sensitivity | {m['sensitivity']:.3f} | — | — |

## vs primary RF

ΔF1 = {delta_rf:+.3f} ({'beats RF by ≥0.02' if rf_win else 'within ±0.02 of primary RF'}).

Feature importances: see `feature_importances_top15.csv` (Balanced RF vs reference primary RF refit).
"""
    (EXP5_ROOT / "SUMMARY.md").write_text(summary, encoding="utf-8")

    print(
        f"  exp5: F1={m['f1']:.4f} dF1_lr={cmp_lr['delta_f1_vs_primary']:+.4f} "
        f"dF1_rf={delta_rf:+.4f}",
        flush=True,
    )
    return {"comparison": cmp_lr, "comparison_rf": cmp_rf, "metrics": m, "best_params": best_params}
