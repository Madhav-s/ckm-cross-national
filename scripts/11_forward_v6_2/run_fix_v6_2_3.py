"""Fix v6.2.3 — early stopping + XGBoost regularization (H12, H13)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from checkpoint_v6_2 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from feature_set_v6_2 import feature_set_v6_2  # noqa: E402
from hash_guard_v6_2 import guard_verdict  # noqa: E402
from ordinal_decode_v3 import distance_weights  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from ordinal_v6_2 import (  # noqa: E402
    LABEL_4,
    cohort_indices,
    eval_ordinal_row,
    load_analytic,
    predict_cumulative,
    predict_ensemble,
    save_tuned_config,
)
from paths_v6_2 import OUT_INTERNAL  # noqa: E402
from train_models_v6_2 import (  # noqa: E402
    boosting_rounds,
    fit_lgb,
    fit_xgb,
    train_val_split,
)
from tuning_v6_2_es import tune_alpha_thresholds_joint_es  # noqa: E402

TRAIN_MODELS = Path(__file__).resolve().parent / "train_models_v6_2.py"
V620_BASELINE_QWK = 0.6558742777102304
ES_METRICS_CSV = OUT_INTERNAL / "es_tuned_metrics.csv"
ES_CONFIG_JSON = OUT_INTERNAL / "tuned_config_es.json"
PRIMARY_CONFIG_JSON = OUT_INTERNAL / "tuned_config.json"


def _fit_xgb_artifact(df, train_idx, alpha, thresholds, features):
    prep = FeaturePreparer(features).fit(df.iloc[train_idx])
    X = prep.transform(df.iloc[train_idx])
    y = df.iloc[train_idx][LABEL_4].astype(int).to_numpy()
    sw = distance_weights(y, alpha=alpha)
    X_fit, X_val, y_fit, y_val, sw_fit, _ = train_val_split(X, y, sw)
    model, best_iter = fit_xgb(X_fit, y_fit, X_val, y_val, sample_weight=sw_fit)
    return {
        "prep": prep,
        "model": model,
        "model_kind": "xgboost_tuned_es",
        "thresholds": np.asarray(thresholds, dtype=float),
        "alpha": alpha,
        "features": features,
        "best_iteration": boosting_rounds(model),
    }


def _fit_lgb_artifact(df, train_idx, alpha, thresholds, features):
    prep = FeaturePreparer(features).fit(df.iloc[train_idx])
    X = prep.transform(df.iloc[train_idx])
    y = df.iloc[train_idx][LABEL_4].astype(int).to_numpy()
    sw = distance_weights(y, alpha=alpha)
    X_fit, X_val, y_fit, y_val, sw_fit, _ = train_val_split(X, y, sw)
    model, _ = fit_lgb(X_fit, y_fit, X_val, y_val, sample_weight=sw_fit)
    return {
        "prep": prep,
        "model": model,
        "model_kind": "lightgbm_es",
        "thresholds": np.asarray(thresholds, dtype=float),
        "alpha": alpha,
        "features": features,
        "best_iteration": boosting_rounds(model),
    }


def main() -> int:
    print("Fix v6.2.3 — EARLY STOPPING + XGB REGULARIZATION")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"train_models_v6_2.py SHA-256: {file_sha256(TRAIN_MODELS)}")
    print(f"v6.2.0 ensemble baseline QWK gate: >= {V620_BASELINE_QWK:.4f}")

    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)
    features = feature_set_v6_2()
    prep = FeaturePreparer(features).fit(df.iloc[train_idx])
    X_tr = prep.transform(df.iloc[train_idx])
    y_tr = df.iloc[train_idx][LABEL_4].astype(int).to_numpy()

    tuned = tune_alpha_thresholds_joint_es(X_tr, y_tr)
    alpha = tuned["alpha"]
    thresholds = tuned["thresholds"]
    oof_qwk = tuned["oof_qwk"]
    print(f"ES OOF tuning: alpha={alpha}, thresholds={thresholds.tolist()}, oof_qwk={oof_qwk:.4f}")

    xgb_art = _fit_xgb_artifact(df, train_idx, alpha, thresholds, features)
    xgb_art["oof_qwk"] = oof_qwk
    lgb_art = _fit_lgb_artifact(df, train_idx, alpha, thresholds, features)

    ens_art = {
        "artifacts": [xgb_art, lgb_art],
        "thresholds": thresholds,
        "alpha": alpha,
        "features": features,
        "model_kind": "ensemble_xgb_lgb_es",
        "oof_qwk": oof_qwk,
    }

    y_te = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()
    pred_xgb, cum_xgb, _ = predict_cumulative(xgb_art, df, test_idx)
    row_xgb = eval_ordinal_row(
        y_te, pred_xgb, cum_xgb, cohort="NHANES", evaluation="internal_es", model_kind="xgboost_tuned_es"
    )
    pred_ens, cum_ens = predict_ensemble(ens_art, df, test_idx)
    row_ens = eval_ordinal_row(
        y_te, pred_ens, cum_ens, cohort="NHANES", evaluation="internal_es", model_kind="ensemble_xgb_lgb_es"
    )

    es_qwk = float(row_ens["qwk"])
    gate_pass = es_qwk >= V620_BASELINE_QWK
    surprises = [
        f"XGB best_iteration={xgb_art['best_iteration']}, LGB best_iteration={lgb_art['best_iteration']}",
    ]

    OUT_INTERNAL.mkdir(parents=True, exist_ok=True)
    es_payload = {
        "alpha": float(alpha),
        "thresholds": thresholds.tolist(),
        "oof_qwk": float(oof_qwk),
        "features": features,
        "num_class": 4,
        "xgb_best_iteration": xgb_art["best_iteration"],
        "lgb_best_iteration": lgb_art["best_iteration"],
        "ensemble_qwk": es_qwk,
    }
    touched = [ES_METRICS_CSV, ES_CONFIG_JSON]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    row_xgb["config"] = "v6_2_es"
    row_xgb["alpha"] = alpha
    row_xgb["oof_qwk"] = oof_qwk
    row_ens["config"] = "v6_2_es"
    row_ens["alpha"] = alpha
    row_ens["oof_qwk"] = oof_qwk
    metrics_df = pd.DataFrame([row_xgb, row_ens])
    metrics_df.to_csv(ES_METRICS_CSV, index=False)
    ES_CONFIG_JSON.write_text(json.dumps(es_payload, indent=2), encoding="utf-8")

    if gate_pass:
        save_tuned_config(ens_art, PRIMARY_CONFIG_JSON)
        touched.append(PRIMARY_CONFIG_JSON)
        surprises.append("Updated primary tuned_config.json with ES ensemble config.")
    else:
        surprises.append(
            f"ES ensemble QWK {es_qwk:.4f} < v6.2.0 baseline; primary tuned_config.json unchanged."
        )

    ha = {str(p): hash_file_before_write(p) for p in touched}

    summary = metrics_df[["config", "model", "qwk", "qwk_ci_lower", "qwk_ci_upper", "alpha", "oof_qwk"]]
    gate_detail = (
        f"ES ensemble QWK={es_qwk:.4f} vs v6.2.0 baseline={V620_BASELINE_QWK:.4f}; "
        f"primary config {'updated' if gate_pass else 'kept v6.2.0'}"
    )
    print_checkpoint("v6.2.3", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
