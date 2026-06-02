"""Fix 4: NHANES harmonized vs native sensitivity table + bootstrap QWK figure."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from hash_guard import assert_unchanged  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402
from paths import OUT_FIGURES, OUT_MANUSCRIPT, OUT_V3  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from seeds import load_forward_v2_seeds  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from train_xgb import build_xgb_classifier  # noqa: E402
from v3_feature_sets import features_for_cohort  # noqa: E402
from v3_log import log_step  # noqa: E402

# reuse v2 metrics via sklearn
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402


def _binary_row(sub, feats, train_idx, test_idx):
    from sklearn.linear_model import LogisticRegression
    from metrics_v3 import calibration_stats

    rows = {}
    for outcome in ("lab_suggestive_ckd", "cvd_harmonized_3item"):
        y = sub[outcome].astype(int).to_numpy()
        prep = FeaturePreparer(feats).fit(sub.iloc[train_idx])
        lr = LogisticRegression(max_iter=3000, C=1.0)
        lr.fit(prep.transform(sub.iloc[train_idx]), y[train_idx])
        prob = lr.predict_proba(prep.transform(sub.iloc[test_idx]))[:, 1]
        ic, sl = calibration_stats(y[test_idx], prob)
        key = "ckd" if "ckd" in outcome else "cvd"
        rows[f"AUROC_{key}"] = roc_auc_score(y[test_idx], prob)
        rows[f"AUPRC_{key}"] = average_precision_score(y[test_idx], prob)
        rows["cal_slope"] = sl
        rows["cal_intercept"] = ic
    return rows


def bootstrap_qwk(y_true, y_pred, n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(cohen_kappa_score(y_true[idx], y_pred[idx], weights="quadratic"))
    arr = np.array(scores)
    return float(arr.mean()), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def main() -> int:
    seeds = load_forward_v2_seeds()
    df = load_cohort("NHANES")
    sub = df[df["ckm_stage"].notna()].reset_index(drop=True)
    train_idx, test_idx = load_v2_split("NHANES")
    y_test_all = sub.iloc[test_idx]["ckm_stage"].astype(int).to_numpy()

    table_rows = []
    boot = {}
    for model_class in ("harmonized", "native"):
        feats = features_for_cohort(model_class, "NHANES")
        prep = FeaturePreparer(feats).fit(sub.iloc[train_idx])
        X_train = prep.transform(sub.iloc[train_idx])
        X_test = prep.transform(sub.iloc[test_idx])
        y_train = sub.iloc[train_idx]["ckm_stage"].astype(int).to_numpy()
        model = build_xgb_classifier()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        qwk = cohen_kappa_score(y_test_all, pred, weights="quadratic")
        bmean, blo, bhi = bootstrap_qwk(y_test_all, pred, 2000, seeds["bootstrap_seed"])
        binm = _binary_row(sub, feats, train_idx, test_idx)
        table_rows.append(
            {
                "model": "xgboost",
                "feature_set": model_class,
                "n_features": prep.n_features_out,
                "QWK": qwk,
                **binm,
            }
        )
        boot[model_class] = (qwk, blo, bhi, bmean)

    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(table_rows)
    tab.to_csv(OUT_MANUSCRIPT / "table_sensitivity_nhanes_only.csv", index=False)
    print(tab.to_string(index=False))

    tax = boot["native"][0] - boot["harmonized"][0]
    print(f"Harmonization tax (QWK native - harmonized): {tax:.4f}")

    OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["harmonized", "native"]
    means = [boot[k][0] for k in labels]
    err_lo = [means[i] - boot[labels[i]][1] for i in range(2)]
    err_hi = [boot[labels[i]][2] - means[i] for i in range(2)]
    ax.bar(labels, means, yerr=[err_lo, err_hi], capsize=6, color=["#4c72b0", "#55a868"])
    ax.set_ylabel("Quadratic-weighted kappa (NHANES test)")
    ax.set_title("NHANES: harmonized vs native feature sets")
    ax.axhline(0.50, linestyle="--", color="gray", linewidth=1, label="QWK=0.50 gate")
    fig.tight_layout()
    fig_path = OUT_FIGURES / "qwk_harmonized_vs_native_nhanes.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Figure: {fig_path}")

    pd.DataFrame([{"harmonization_tax_qwk": tax}]).to_csv(
        OUT_V3 / "fix4_harmonization_tax.csv", index=False
    )
    log_step("fix4_sensitivity", {"table": table_rows, "tax": tax, "figure": str(fig_path)})

    ok, _ = assert_unchanged()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
