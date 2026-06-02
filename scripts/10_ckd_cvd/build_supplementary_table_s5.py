"""Build Supplementary Table S5: 9 models x 3 outcomes x 2 cohorts at F1-optimal (unweighted internal)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from manuscript_common import MODEL, OUTCOME_LABELS, PRIMARY_OUTCOMES, TABLE_DIR

ROOT = Path(__file__).resolve().parents[2]
S1 = TABLE_DIR / "supplementary_table_s1_all_models.csv"
S5 = TABLE_DIR / "supplementary_table_s5_nine_model_f1_optimal.csv"

MODEL_ORDER = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "svm_rbf",
    "neural_network_shallow",
    "catboost",
    "neural_network_deep",
    "ft_transformer",
]
MODEL_LABEL = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "svm_rbf": "SVM (RBF)",
    "neural_network_shallow": "Neural network (shallow)",
    "catboost": "CatBoost",
    "neural_network_deep": "Neural network (deep)",
    "ft_transformer": "FT-Transformer",
}


def main() -> None:
    s1 = pd.read_csv(S1)
    rows: list[dict] = []

    for outcome in PRIMARY_OUTCOMES:
        for dataset in ["nhanes", "knhanes"]:
            base = s1[
                (s1.outcome == outcome)
                & (s1.dataset == dataset)
                & (s1.scenario == "internal")
                & (s1.weight_spec == "unweighted")
            ]
            disc = base[base.threshold_type == "probabilistic"].drop_duplicates(
                subset=["model", "metric"]
            )
            auroc = disc[disc.metric == "auroc"].set_index("model")["point_estimate"]
            op = base[base.threshold_type == "f1_optimal"]

            for model in MODEL_ORDER:
                m = op[op.model == model]
                if m.empty:
                    continue
                def _metric(name: str) -> float:
                    s = m[m.metric == name]["point_estimate"]
                    return float(s.iloc[0]) if len(s) else float("nan")

                rows.append(
                    {
                        "cohort": dataset.upper(),
                        "outcome": outcome,
                        "outcome_label": OUTCOME_LABELS[outcome],
                        "model": MODEL_LABEL[model],
                        "model_key": model,
                        "threshold_type": "f1_optimal",
                        "threshold_value": float(
                            m["threshold_value"].dropna().iloc[0]
                        ),
                        "auroc": float(auroc.get(model, float("nan"))),
                        "f1": _metric("f1"),
                        "sensitivity": _metric("sensitivity"),
                        "specificity": _metric("specificity"),
                        "ppv": _metric("ppv"),
                        "npv": _metric("npv"),
                        "tp": int(m["tp"].dropna().iloc[0]),
                        "fp": int(m["fp"].dropna().iloc[0]),
                        "fn": int(m["fn"].dropna().iloc[0]),
                        "tn": int(m["tn"].dropna().iloc[0]),
                        "source_file": "supplementary_table_s1_all_models.csv",
                        "pipeline": "ckd_cvd_manuscript",
                    }
                )

    out = pd.DataFrame(rows)
    out["model_sort"] = out["model_key"].map(
        {m: i for i, m in enumerate(MODEL_ORDER)}
    )
    out = out.sort_values(
        ["outcome", "cohort", "model_sort"]
    ).drop(columns=["model_sort"])
    out.to_csv(S5, index=False)
    print(f"Wrote {len(out)} rows to {S5}")


if __name__ == "__main__":
    main()
