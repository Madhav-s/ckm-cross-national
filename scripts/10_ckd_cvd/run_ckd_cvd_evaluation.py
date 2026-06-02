"""Phase D: threshold metrics and confusion matrices for CKD/CVD models."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "ckd_cvd"
PRED_DIR = OUT / "predictions"
CM_DIR = OUT / "confusion_matrices"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

import numpy as np
import pandas as pd

from common import load_seeds
from metrics_utils import (
    bootstrap_confusion_cis,
    bootstrap_probabilistic_cis,
    metrics_to_rows,
    plot_confusion_matrix,
    youden_threshold,
)
from phase4_runner import MODEL_ORDER, N_BOOT, _weights, load_primary_split_indices
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

PRIMARY_OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]
CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}
THRESHOLDS = [("fixed_0.3", 0.3), ("fixed_0.5", 0.5)]


def load_split_preds(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)
    return df[df.split == "train"], df[df.split == "test"]


def eval_model(
    cfg,
    outcome: str,
    model_name: str,
    *,
    seeds: dict,
) -> list[dict]:
    path = PRED_DIR / f"{cfg.output_prefix}_{outcome}_{model_name}.csv"
    if not path.exists():
        return []
    train, test = load_split_preds(path)
    df = pd.read_parquet(cfg.data_path)
    _, test_idx = load_primary_split_indices(cfg, df)
    sw_test = _weights(cfg, df, test_idx, weighted=True)
    if sw_test is None:
        sw_test = np.ones(int(test_idx.sum()))

    rows: list[dict] = []
    for weight_spec, prob_col in [
        ("unweighted", "predicted_probability"),
        ("weighted", "predicted_probability_weighted"),
    ]:
        y_tr = train.true_label.to_numpy(dtype=int)
        p_tr = train[prob_col].to_numpy(dtype=float)
        y_te = test.true_label.to_numpy(dtype=int)
        p_te = test[prob_col].to_numpy(dtype=float)
        sw = sw_test if weight_spec == "weighted" else None

        prob_cis = bootstrap_probabilistic_cis(
            y_te, p_te, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw
        )
        for metric, (point, lo, hi) in prob_cis.items():
            rows.append(
                {
                    "dataset": cfg.output_prefix,
                    "outcome": outcome,
                    "scenario": "internal",
                    "model": model_name,
                    "weight_spec": weight_spec,
                    "threshold_type": "probabilistic",
                    "threshold_value": np.nan,
                    "metric": metric,
                    "point_estimate": point,
                    "ci_lower": lo,
                    "ci_upper": hi,
                }
            )

        for ttype, tval in THRESHOLDS + [("youden_train", youden_threshold(y_tr, p_tr))]:
            cis = bootstrap_confusion_cis(
                y_te, p_te, tval, n_boot=N_BOOT, seed=seeds["bootstrap_seed"], sample_weight=sw
            )
            rows.extend(
                metrics_to_rows(
                    cfg.output_prefix,
                    model_name,
                    ttype,
                    tval,
                    cis,
                    outcome=outcome,
                    weight_spec=weight_spec,
                )
            )
            if model_name == "logistic_regression" and weight_spec == "unweighted":
                plot_confusion_matrix(
                    y_te,
                    p_te,
                    tval,
                    f"{cfg.name} {outcome} logreg {ttype}",
                    CM_DIR / f"{cfg.output_prefix}_{outcome}_logreg_{ttype}.png",
                )
    return rows


def main() -> None:
    CM_DIR.mkdir(parents=True, exist_ok=True)
    seeds = load_seeds()["phase4"]
    for outcome in PRIMARY_OUTCOMES:
        all_rows: list[dict] = []
        for cfg in CONFIGS.values():
            for model_name, _ in MODEL_ORDER:
                print(f"Eval {cfg.output_prefix} {outcome} {model_name}", flush=True)
                all_rows.extend(eval_model(cfg, outcome, model_name, seeds=seeds))
            sub = [r for r in all_rows if r["dataset"] == cfg.output_prefix]
            if sub:
                pd.DataFrame(sub).to_csv(
                    OUT / f"threshold_metrics_{outcome}_{cfg.output_prefix}.csv",
                    index=False,
                )
        if all_rows:
            pd.DataFrame(all_rows).to_csv(
                OUT / f"threshold_metrics_{outcome}_all.csv", index=False
            )
    print(f"Phase D done -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
