"""Phase E: cross-national transport for CKD/CVD outcomes (logreg primary)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd" / "transport"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import encode_categoricals, load_seeds
from feature_sets import feature_list_for_outcome
from metrics_utils import (
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
    metrics_to_rows,
    youden_threshold,
)
from model_runner import load_hp_map
from outcome_definitions import construct_outcomes
from phase4_runner import N_BOOT, _weights, load_primary_split_indices
from prep_data import get_outcome_y, prep_xy_custom
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

PRIMARY_OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]
SCENARIOS = [
    ("nhanes_internal", NHANES_CONFIG, NHANES_CONFIG),
    ("knhanes_internal", KNHANES_CONFIG, KNHANES_CONFIG),
    ("nhanes_to_knhanes", NHANES_CONFIG, KNHANES_CONFIG),
    ("knhanes_to_nhanes", KNHANES_CONFIG, NHANES_CONFIG),
]


def fit_transport_probs(
    source_cfg,
    target_cfg,
    outcome: str,
    *,
    weighted: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    src = pd.read_parquet(source_cfg.data_path)
    tgt = pd.read_parquet(target_cfg.data_path)
    y_src = get_outcome_y(construct_outcomes(src, cohort=source_cfg.name), outcome)
    y_tgt = get_outcome_y(construct_outcomes(tgt, cohort=target_cfg.name), outcome)
    features = feature_list_for_outcome(outcome)
    src_tr, _ = load_primary_split_indices(source_cfg, src)
    _, tgt_te = load_primary_split_indices(target_cfg, tgt)

    X_train_df, _, imputer = prep_xy_custom(src, src_tr, y_src[src_tr], features)
    sub = encode_categoricals(tgt.iloc[tgt_te][features].copy())
    X_test = imputer.transform(sub).to_numpy(dtype=float)
    X_train = X_train_df.to_numpy(dtype=float)
    sw = _weights(source_cfg, src, src_tr, weighted=weighted)

    hp = load_hp_map(source_cfg.hp_path)
    C = float(hp.get("logistic_regression", {}).get("C", 1.0))
    lr = LogisticRegression(
        penalty="l2", C=C, solver="lbfgs", max_iter=5000,
        class_weight="balanced" if sw is None else None, random_state=seed,
    )
    lr.fit(X_train, y_src[src_tr], sample_weight=sw)
    p_train = lr.predict_proba(X_train)[:, 1]
    p_test = lr.predict_proba(X_test)[:, 1]
    return y_src[src_tr], p_train, y_tgt[tgt_te], p_test


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    rows: list[dict] = []

    for scenario, src_cfg, tgt_cfg in SCENARIOS:
        for outcome in PRIMARY_OUTCOMES:
            for weight_spec, weighted in [("unweighted", False), ("weighted", True)]:
                y_tr, p_tr, y_te, p_te = fit_transport_probs(
                    src_cfg, tgt_cfg, outcome, weighted=weighted, seed=seeds["torch_seed"]
                )
                sw = None
                if weight_spec == "weighted":
                    tgt = pd.read_parquet(tgt_cfg.data_path)
                    _, tgt_te = load_primary_split_indices(tgt_cfg, tgt)
                    sw = _weights(tgt_cfg, tgt, tgt_te, weighted=True)

                prob_cis = bootstrap_probabilistic_cis(
                    y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw
                )
                for metric, (point, lo, hi) in prob_cis.items():
                    rows.append(
                        {
                            "scenario": scenario,
                            "outcome": outcome,
                            "train_dataset": src_cfg.output_prefix,
                            "test_dataset": tgt_cfg.output_prefix,
                            "model": "logistic_regression",
                            "weight_spec": weight_spec,
                            "threshold_type": "probabilistic",
                            "metric": metric,
                            "point_estimate": point,
                            "ci_lower": lo,
                            "ci_upper": hi,
                        }
                    )

                t_youden = youden_threshold(y_tr, p_tr)
                for ttype, tval in [("fixed_0.5", 0.5), ("youden_train", t_youden)]:
                    cis = bootstrap_confusion_cis(
                        y_te, p_te, tval, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw
                    )
                    for r in metrics_to_rows(
                        tgt_cfg.output_prefix,
                        "logistic_regression",
                        ttype,
                        tval,
                        cis,
                        scenario=scenario,
                        outcome=outcome,
                        weight_spec=weight_spec,
                    ):
                        r["train_dataset"] = src_cfg.output_prefix
                        r["test_dataset"] = tgt_cfg.output_prefix
                        rows.append(r)

                tgt_df = pd.read_parquet(tgt_cfg.data_path)
                _, tgt_te = load_primary_split_indices(tgt_cfg, tgt_df)
                pred_rows = pd.DataFrame(
                    {
                        "patient_id": tgt_df.iloc[tgt_te][tgt_cfg.id_col].values,
                        "true_label": y_te,
                        "predicted_probability": p_te,
                    }
                )
                pred_rows.to_csv(
                    OUT / f"{scenario}_{outcome}_{weight_spec}_logreg.csv", index=False
                )

    pd.DataFrame(rows).to_csv(OUT / "transport_metrics.csv", index=False)
    print(f"Phase E done -> {OUT}")


if __name__ == "__main__":
    main()
