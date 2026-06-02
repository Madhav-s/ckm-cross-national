"""Experiment 2: SMOTE-NC reproducibility check vs supplementary ML pass."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from feature_sets import CATEGORICAL_CKD_CVD, feature_list_for_outcome  # noqa: E402

from f1_internal_experiments.constants import (  # noqa: E402
    OUTCOME,
    OUT_ROOT,
    PRIMARY_F1,
    SEED,
    SMOTE_REPRO_TOLERANCE,
)
from f1_internal_experiments.load_data import load_nhanes_ckd_lab  # noqa: E402
from f1_internal_experiments.metrics import (  # noqa: E402
    best_f1_threshold_supplementary,
    comparison_to_primary,
    evaluate_test_metrics,
    write_comparison_csv,
)

EXP2_ROOT = OUT_ROOT / "exp2_smote_nc"
SUPP_TABLE = ROOT / "outputs" / "ckd_cvd" / "supplementary_ml" / "tables" / "S-ML-1_smote_strategies.csv"


def _categorical_idx(features: list[str]) -> list[int]:
    return [i for i, f in enumerate(features) if f in CATEGORICAL_CKD_CVD]


def run_exp2(bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    if bundle is None:
        bundle = load_nhanes_ckd_lab()
    EXP2_ROOT.mkdir(parents=True, exist_ok=True)

    df = bundle["df"]
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    y = bundle["y"]
    cfg = bundle["cfg"]

    features = feature_list_for_outcome(OUTCOME)
    X = df[features].copy().apply(lambda c: pd.to_numeric(c, errors="coerce"))
    X_train = X.iloc[train_idx].to_numpy(dtype=float)
    X_test = X.iloc[test_idx].to_numpy(dtype=float)
    y_train = y[train_idx]
    y_test = y[test_idx]
    cat_idx = _categorical_idx(features)

    model = ImbPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("smote", SMOTENC(categorical_features=cat_idx, k_neighbors=5, random_state=SEED)),
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(model, {"lr__C": [1.0]}, cv=cv, scoring="roc_auc", n_jobs=-1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    p_test = best.predict_proba(X_test)[:, 1]
    p_train = best.predict_proba(X_train)[:, 1]
    thr = best_f1_threshold_supplementary(y_train, p_train)

    m = evaluate_test_metrics(
        y_train,
        p_train,
        y_test,
        p_test,
        cfg=cfg,
        df=df,
        test_idx=test_idx,
        threshold=thr,
    )
    test_prev = float(y_test.mean())
    train_n = len(train_idx)
    test_n = len(test_idx)

    result_row = {
        "experiment": "exp2_smote_nc",
        "train_n": train_n,
        "test_n": test_n,
        "test_prevalence": test_prev,
        "smote_k_neighbors": 5,
        **{k: m[k] for k in ["auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "npv", "threshold"]},
        **{f"{k}_ci_lower": m.get(f"{k}_ci_lower") for k in ["auroc", "f1"]},
        **{f"{k}_ci_upper": m.get(f"{k}_ci_upper") for k in ["auroc", "f1"]},
    }
    pd.DataFrame([result_row]).to_csv(EXP2_ROOT / "smote_nc_results.csv", index=False)

    cmp = comparison_to_primary(
        m,
        experiment="exp2_smote_nc",
        train_n=train_n,
        test_n=test_n,
        test_prevalence=test_prev,
    )
    write_comparison_csv(EXP2_ROOT / "comparison_to_primary.csv", cmp)

    supp_f1 = supp_auroc = np.nan
    repro_flag = "no_supplementary_reference"
    if SUPP_TABLE.exists():
        supp = pd.read_csv(SUPP_TABLE)
        sub = supp[
            (supp["cohort"] == "nhanes")
            & (supp["outcome"] == OUTCOME)
            & (supp["strategy"] == "smote_nc")
        ]
        supp_f1 = float(sub[sub["metric"] == "f1"]["point_estimate"].iloc[0])
        supp_auroc = float(sub[sub["metric"] == "auroc"]["point_estimate"].iloc[0])
        delta_f1_supp = m["f1"] - supp_f1
        repro_flag = (
            "reproducibility_issue"
            if abs(delta_f1_supp) > SMOTE_REPRO_TOLERANCE
            else "reproducible"
        )
        repro_rows = [
            {
                "source": "supplementary_ml",
                "metric": "f1",
                "point_estimate": supp_f1,
                "this_run": m["f1"],
                "delta": delta_f1_supp,
                "within_tolerance": abs(delta_f1_supp) <= SMOTE_REPRO_TOLERANCE,
            },
            {
                "source": "supplementary_ml",
                "metric": "auroc",
                "point_estimate": supp_auroc,
                "this_run": m["auroc"],
                "delta": m["auroc"] - supp_auroc,
                "within_tolerance": abs(m["auroc"] - supp_auroc) <= SMOTE_REPRO_TOLERANCE,
            },
        ]
        pd.DataFrame(repro_rows).to_csv(
            EXP2_ROOT / "comparison_to_supplementary_ml_run.csv", index=False
        )

    summary = f"""# Experiment 2: SMOTE-NC reproducibility

## Results (test set unchanged, n={test_n})

| Metric | This run | Primary LR | Supplementary ML |
|--------|----------|------------|------------------|
| F1 | {m['f1']:.3f} | {PRIMARY_F1:.3f} | {supp_f1:.3f} |
| AUROC | {m['auroc']:.3f} | — | {supp_auroc:.3f} |

Threshold (train F1-optimal, supplementary grid): {thr:.2f}

## Reproducibility

Flag: **{repro_flag}** (tolerance |ΔF1| ≤ {SMOTE_REPRO_TOLERANCE}).

Expected supplementary F1 ≈ 0.488. This run F1 = {m['f1']:.3f}.
"""
    (EXP2_ROOT / "SUMMARY.md").write_text(summary, encoding="utf-8")

    print(
        f"  exp2: F1={m['f1']:.4f} dF1={cmp['delta_f1_vs_primary']:+.4f} "
        f"repro={repro_flag}",
        flush=True,
    )
    return {"metrics": m, "comparison": cmp, "result_row": result_row, "repro_flag": repro_flag}
