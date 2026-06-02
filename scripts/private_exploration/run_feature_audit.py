"""Block 8: additional feature audit + conditional logreg sensitivity (PRIVATE).

Run:
    python scripts/private_exploration/run_feature_audit.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "private_exploration"
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import SET_B_FEATURES, advanced_ckm_outcome, encode_categoricals, load_seeds
from phase4_runner import _prep_xy, load_primary_split_indices
from run_knhanes import KNHANES_CONFIG
from run_nhanes import NHANES_CONFIG

warnings.filterwarnings("ignore")

FEATURES_TO_AUDIT = [
    {
        "feature": "hs_crp",
        "nhanes_raw": "P_HSCRP (not downloaded)",
        "knhanes_raw": "No analogue",
        "harmonized_column": None,
    },
    {
        "feature": "insulin_lab",
        "nhanes_raw": "Lab insulin not in pipeline",
        "knhanes_raw": "HE_insulin",
        "harmonized_column": "insulin",
    },
    {
        "feature": "family_history_cvd",
        "nhanes_raw": "MCQ300A",
        "knhanes_raw": "HE_fh / IHD FH vars",
        "harmonized_column": "family_history_cvd",
    },
    {
        "feature": "cystatin_c",
        "nhanes_raw": "Not acquired",
        "knhanes_raw": "Not acquired",
        "harmonized_column": None,
    },
    {
        "feature": "apob",
        "nhanes_raw": "Not acquired",
        "knhanes_raw": "Not acquired",
        "harmonized_column": None,
    },
]


def missingness_pct(series: pd.Series) -> float:
    return float(series.isna().mean() * 100.0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nhanes = pd.read_parquet(NHANES_CONFIG.data_path)
    knhanes = pd.read_parquet(KNHANES_CONFIG.data_path)
    inventory = pd.read_csv(ROOT / "outputs" / "codebook_comparison" / "full_variable_inventory.csv")

    audit_rows = []
    for spec in FEATURES_TO_AUDIT:
        col = spec["harmonized_column"]
        nh_miss = np.nan
        kn_miss = np.nan
        if col and col in nhanes.columns:
            nh_miss = missingness_pct(nhanes[col])
        elif col:
            nh_miss = 100.0
        elif not col:
            nh_miss = np.nan
        if col and col in knhanes.columns:
            kn_miss = missingness_pct(knhanes[col])
        elif col:
            kn_miss = 100.0
        elif not col:
            kn_miss = np.nan
        audit_rows.append(
            {
                "feature": spec["feature"],
                "nhanes_source": spec["nhanes_raw"],
                "knhanes_source": spec["knhanes_raw"],
                "harmonized_column": col or "NA",
                "nhanes_missing_pct": nh_miss,
                "knhanes_missing_pct": kn_miss,
                "in_inventory": spec["feature"] in inventory["variable"].astype(str).values
                if "variable" in inventory.columns
                else False,
                "eligible_for_addition": False,
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    sens_rows = []
    seeds = load_seeds()["phase4"]
    nh_hp = json.loads(
        pd.read_csv(NHANES_CONFIG.hp_path)
        .query("model == 'logistic_regression' and weight_spec == 'unweighted'")
        .iloc[0]["best_params_json"]
    )

    for _, row in audit_df.iterrows():
        col = row["harmonized_column"]
        if col == "NA" or pd.isna(row["nhanes_missing_pct"]) or pd.isna(row["knhanes_missing_pct"]):
            continue
        if row["nhanes_missing_pct"] >= 30 or row["knhanes_missing_pct"] >= 30:
            continue
        if col not in nhanes.columns or col not in knhanes.columns:
            continue
        audit_df.loc[audit_df["feature"] == row["feature"], "eligible_for_addition"] = True

        for cfg, df in [(NHANES_CONFIG, nhanes), (KNHANES_CONFIG, knhanes)]:
            tr, te = load_primary_split_indices(cfg, df)
            feats = SET_B_FEATURES + [col]
            X_tr_df, y_tr, imp = _prep_xy(df, tr, features=feats)
            X_te_df, y_te, _ = _prep_xy(df, te, imp, features=feats)
            lr = LogisticRegression(
                penalty="l2",
                C=nh_hp["C"],
                solver="lbfgs",
                max_iter=5000,
                class_weight="balanced",
                random_state=seeds["cv_fold_seed"],
            )
            lr.fit(X_tr_df.to_numpy(float), y_tr)
            p = lr.predict_proba(X_te_df.to_numpy(float))[:, 1]
            auroc_new = float(roc_auc_score(y_te, p))

            X_base_tr, _, imp_b = _prep_xy(df, tr)
            X_base_te, y_base, _ = _prep_xy(df, te, imp_b)
            lr0 = LogisticRegression(
                penalty="l2",
                C=nh_hp["C"],
                solver="lbfgs",
                max_iter=5000,
                class_weight="balanced",
                random_state=seeds["cv_fold_seed"],
            )
            lr0.fit(X_base_tr.to_numpy(float), y_base)
            p0 = lr0.predict_proba(X_base_te.to_numpy(float))[:, 1]
            auroc_base = float(roc_auc_score(y_base, p0))
            sens_rows.append(
                {
                    "feature": row["feature"],
                    "dataset": cfg.name,
                    "auroc_baseline_set_b": auroc_base,
                    "auroc_with_feature": auroc_new,
                    "delta_auroc": auroc_new - auroc_base,
                }
            )

    audit_df.to_csv(OUT / "additional_features_audit.csv", index=False)
    sens_df = pd.DataFrame(sens_rows)
    if sens_df.empty:
        sens_df = pd.DataFrame(
            columns=[
                "feature",
                "dataset",
                "auroc_baseline_set_b",
                "auroc_with_feature",
                "delta_auroc",
            ]
        )
    sens_df.to_csv(OUT / "feature_addition_sensitivity.csv", index=False)
    print("Block 8 done.")


if __name__ == "__main__":
    main()
