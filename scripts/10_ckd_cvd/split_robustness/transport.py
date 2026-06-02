"""Cross-national transport on reversed splits (LR only)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from common import encode_categoricals  # noqa: E402
from feature_sets import feature_list_for_outcome  # noqa: E402
from f1_threshold_utils import f1_optimal_threshold  # noqa: E402
from metrics_utils import bootstrap_probabilistic_cis  # noqa: E402
from phase4_runner import _weights, tune_logreg  # noqa: E402
from prep_data import prep_xy_custom  # noqa: E402

from split_robustness.constants import N_BOOT, OUT_ROOT, OUTCOMES, SEED, WEIGHT_SPECS  # noqa: E402

TRANSPORT_DIRS = [
    ("NHANES", "KNHANES", "nhanes", "knhanes", "nhanes_to_knhanes"),
    ("KNHANES", "NHANES", "knhanes", "nhanes", "knhanes_to_nhanes"),
]


def _fit_transport_lr(
    source_df: pd.DataFrame,
    source_train_idx: np.ndarray,
    target_df: pd.DataFrame,
    target_test_idx: np.ndarray,
    y_source: np.ndarray,
    y_target: np.ndarray,
    features: list[str],
    source_cfg,
    *,
    weighted: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train_df, _, imputer = prep_xy_custom(
        source_df, source_train_idx, y_source[source_train_idx], features
    )
    sub = encode_categoricals(target_df.iloc[target_test_idx][features].copy())
    X_train = X_train_df.to_numpy(dtype=float)
    X_test = imputer.transform(sub).to_numpy(dtype=float)
    y_tr = y_source[source_train_idx]
    y_te = y_target[target_test_idx]
    sw = _weights(source_cfg, source_df, source_train_idx, weighted=weighted)

    params = tune_logreg(X_train, y_tr, sw if weighted else None, SEED)
    lr = LogisticRegression(
        penalty="l2",
        C=params["C"],
        solver="lbfgs",
        max_iter=5000,
        class_weight=None if weighted else "balanced",
        random_state=SEED,
    )
    lr.fit(X_train, y_tr, sample_weight=sw)
    p_tr = lr.predict_proba(X_train)[:, 1]
    p_te = lr.predict_proba(X_test)[:, 1]
    return y_tr, p_tr, y_te, p_te


def run_transport(
    cohorts: dict[str, dict[str, Any]],
    splits: dict[tuple[str, str], dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict] = []
    table4 = pd.read_csv(ROOT / "manuscript" / "tables" / "table4_transport.csv")

    for src_label, tgt_label, src_key, tgt_key, scenario in TRANSPORT_DIRS:
        src_bundle = cohorts[src_key]
        tgt_bundle = cohorts[tgt_key]
        src_df = src_bundle["df"]
        tgt_df = tgt_bundle["df"]
        src_cfg = src_bundle["cfg"]
        tgt_cfg = tgt_bundle["cfg"]
        y_src = src_bundle["outcomes"]
        y_tgt = tgt_bundle["outcomes"]

        for outcome in OUTCOMES:
            if outcome not in y_src.columns or outcome not in y_tgt.columns:
                continue
            ys = y_src[outcome].fillna(0).astype(int).to_numpy()
            yt = y_tgt[outcome].fillna(0).astype(int).to_numpy()
            src_tr = splits[(src_key, outcome)]["train_idx"]
            tgt_te = splits[(tgt_key, outcome)]["test_idx"]
            features = feature_list_for_outcome(outcome)

            for weight_spec, weighted in [("unweighted", False), ("weighted", True)]:
                y_tr, p_tr, y_te, p_te = _fit_transport_lr(
                    src_df,
                    src_tr,
                    tgt_df,
                    tgt_te,
                    ys,
                    yt,
                    features,
                    src_cfg,
                    weighted=weighted,
                )
                sw_tgt = _weights(tgt_cfg, tgt_df, tgt_te, weighted=True)
                sw_eval = sw_tgt if weight_spec == "weighted" else None
                prob_cis = bootstrap_probabilistic_cis(
                    y_te, p_te, n_boot=N_BOOT, seed=SEED, sample_weight=sw_eval
                )
                auroc = prob_cis["auroc"][0]
                direction = f"{src_label}->{tgt_label}"

                primary_row = table4[
                    (table4["scenario"] == scenario)
                    & (table4["outcome"] == outcome)
                    & (table4["metric"] == "auroc")
                ]
                primary_auroc = (
                    float(primary_row.iloc[0]["point_estimate"])
                    if not primary_row.empty
                    else np.nan
                )

                rows.append(
                    {
                        "outcome": outcome,
                        "direction": direction,
                        "scenario": scenario,
                        "weight_spec": weight_spec,
                        "primary_auroc": primary_auroc,
                        "reversed_auroc": auroc,
                        "delta_auroc": primary_auroc - auroc,
                        "auroc_ci_lower": prob_cis["auroc"][1],
                        "auroc_ci_upper": prob_cis["auroc"][2],
                        "source_train_n": len(src_tr),
                        "target_test_n": len(tgt_te),
                    }
                )
                print(
                    f"  transport {direction} {outcome} {weight_spec}: "
                    f"reversed AUROC={auroc:.4f} primary={primary_auroc:.4f}",
                    flush=True,
                )

    out = pd.DataFrame(rows)
    path = OUT_ROOT / "transport_comparison.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path}", flush=True)
    return out
