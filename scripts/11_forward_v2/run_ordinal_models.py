"""Train ordinal CKM stage models (Set B v2) — LightGBM, XGBoost, multinomial logistic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from metrics_v2 import ordinal_metrics  # noqa: E402
from paths import OUT_METRICS, OUT_MODELS, OUT_SPLITS, ROOT as PROOT
from prep_features import FeaturePreparer, lock_set_b_v2, load_set_b_v2  # noqa: E402

try:
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    import xgboost as xgb
except ImportError:
    xgb = None


def _seeds() -> dict:
    with (PROOT / "seeds.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)["forward_v2"]


def _load_split(cohort: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(OUT_SPLITS / f"split_{cohort.lower()}_ordinal.npz")
    return z["train_idx"], z["test_idx"]


def main() -> int:
    seeds = _seeds()
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    nhanes = load_cohort("NHANES")
    knhanes = load_cohort("KNHANES")
    from paths import SET_B_V2_INTERSECTION

    if not SET_B_V2_INTERSECTION.exists():
        lock_set_b_v2(nhanes, knhanes)
    features = load_set_b_v2()

    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = nhanes if cohort == "NHANES" else knhanes
        sub = df[df["ckm_stage"].notna()].reset_index(drop=True)
        train_idx, test_idx = _load_split(cohort)
        y = sub["ckm_stage"].astype(int).to_numpy()
        prep = FeaturePreparer(features).fit(sub.iloc[train_idx])
        X_train = prep.transform(sub.iloc[train_idx])
        X_test = prep.transform(sub.iloc[test_idx])
        y_train, y_test = y[train_idx], y[test_idx]

        models: dict[str, object] = {
            "multinomial_logistic": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=5000, solver="lbfgs", C=1.0)),
                ]
            ),
        }
        if lgb is not None:
            models["lightgbm"] = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=5,
                n_estimators=200,
                learning_rate=0.05,
                random_state=seeds["ordinal_model_seed"],
                verbose=-1,
            )
        if xgb is not None:
            models["xgboost"] = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=5,
                n_estimators=200,
                learning_rate=0.05,
                random_state=seeds["ordinal_model_seed"],
                eval_metric="mlogloss",
            )

        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            met = ordinal_metrics(y_test, pred)
            met.update({"cohort": cohort, "model": name, "n_train": len(train_idx), "n_test": len(test_idx)})
            rows.append(met)
            pred_df = pd.DataFrame(
                {"y_true": y_test, "y_pred": pred, "cohort": cohort, "model": name}
            )
            pred_df.to_csv(OUT_MODELS / f"ordinal_preds_{cohort.lower()}_{name}.csv", index=False)

    pd.DataFrame(rows).to_csv(OUT_METRICS / "ordinal_metrics_internal.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    qwk = pd.DataFrame(rows)["qwk"].min()
    if qwk < 0.50:
        print("WARNING: QWK < 0.50 — consider feature expansion before transport claims")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
