"""Regenerate Phase 4 pause report from existing outputs (no model retraining)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import advanced_ckm_outcome, load_seeds, split_train_test
from phase4_runner import DatasetConfig, _build_pause_report
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

CONFIGS = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}


def regenerate(cfg: DatasetConfig) -> None:
    seeds = load_seeds()["phase4"]
    df = pd.read_parquet(cfg.data_path)
    y_all = advanced_ckm_outcome(df)
    train_idx, test_idx = split_train_test(df, y_all, seed=seeds[cfg.split_seed_key])

    metrics_df = pd.read_csv(cfg.metrics_path)
    mi_df = pd.read_csv(cfg.mi_path)
    single_aurocs = {
        row["weight_spec"]: row["point_estimate"]
        for _, row in metrics_df[
            (metrics_df["model"] == "logistic_regression")
            & (metrics_df["metric"] == "auroc")
        ].iterrows()
    }
    logreg_auroc = single_aurocs["unweighted"]
    best_model = "logistic_regression"
    best_auroc = logreg_auroc
    designation_notes: list[str] = []
    for model_name, registry in [
        ("logistic_regression", "pre_registered"),
        ("random_forest", "pre_registered"),
        ("xgboost", "pre_registered"),
        ("lightgbm", "pre_registered"),
        ("svm_rbf", "pre_registered"),
        ("neural_network_shallow", "pre_registered"),
        ("catboost", "exploratory"),
        ("neural_network_deep", "exploratory"),
        ("ft_transformer", "exploratory"),
    ]:
        if model_name == "logistic_regression" or registry != "pre_registered":
            continue
        row = metrics_df[
            (metrics_df["model"] == model_name)
            & (metrics_df["metric"] == "auroc")
            & (metrics_df["weight_spec"] == "unweighted")
        ].iloc[0]
        diff = row["point_estimate"] - logreg_auroc
        if diff >= 0.02 and (row["ci_lower"] - logreg_auroc) > 0:
            best_model = model_name
            best_auroc = row["point_estimate"]
            designation_notes.append(
                f"- {model_name} exceeds logistic_regression by {diff:.3f} AUROC "
                "with non-overlapping CI."
            )

    report_text = _build_pause_report(
        cfg,
        metrics_df=metrics_df,
        mi_df=mi_df,
        train_idx=train_idx,
        test_idx=test_idx,
        y_all=y_all,
        best_model=best_model,
        best_auroc=best_auroc,
        logreg_auroc=logreg_auroc,
        designation_notes=designation_notes,
        elapsed_min=0.0,
        use_gpu=False,
        resumed_from=metrics_df[["model", "weight_spec"]].drop_duplicates().shape[0],
    )
    cfg.report_path.write_text(report_text, encoding="utf-8")
    print(f"Wrote {cfg.report_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["nhanes", "knhanes", "both"], default="both")
    args = parser.parse_args()
    keys = ["nhanes", "knhanes"] if args.dataset == "both" else [args.dataset]
    for key in keys:
        regenerate(CONFIGS[key])


if __name__ == "__main__":
    main()
