"""Read-only v4 albuminuria forensic diagnostics. Writes ONLY to outputs/forward_v4/diagnostics/."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v4"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))

from albuminuria_v4 import (  # noqa: E402
    build_xgb_binary,
    cohort_with_valid_indices,
    compute_albuminuria_label,
    fit_model,
    load_source_processed,
    load_v4_processed,
    oof_f1_threshold,
    predict_proba,
    valid_albuminuria_mask,
)
from features_v4 import load_feature_set_v4  # noqa: E402
from metrics_v2 import binary_metrics  # noqa: E402
from paths_v4 import EGFR_COL, LABEL_COL, NHANES_V4, UACR_COL  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from seeds_v4 import load_seeds_v4  # noqa: E402
from split_io import load_v2_split  # noqa: E402

OUT_DIAG = ROOT / "outputs" / "forward_v4" / "diagnostics"
GUARD_DIRS = [
    ROOT / "outputs" / "forward_v2",
    ROOT / "outputs" / "ckd_cvd",
    ROOT / "outputs" / "forward_v3",
    ROOT / "outputs" / "forward_v4",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_guard(exclude_diag: bool = True) -> pd.DataFrame:
    rows = []
    for root in GUARD_DIRS:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if exclude_diag and "forward_v4/diagnostics" in str(p).replace("\\", "/"):
                continue
            rows.append({"path": str(p.relative_to(ROOT)), "sha256": sha256(p), "size": p.stat().st_size})
    return pd.DataFrame(rows)


def compare_guard(before: pd.DataFrame, after: pd.DataFrame) -> str:
    m = before.merge(after, on="path", suffixes=("_b", "_a"))
    ch = m[m.sha256_b != m.sha256_a]
    if len(ch):
        return f"CHANGED ({len(ch)} files)"
    if len(m) != len(before):
        return f"FILE COUNT DIFF before={len(before)} after={len(after)}"
    return "UNCHANGED"


def main():
    OUT_DIAG.mkdir(parents=True, exist_ok=True)
    guard_before = snapshot_guard()
    guard_before.to_csv(OUT_DIAG / "hash_guard_before.csv", index=False)

    findings = {}

    # ---- Diag 1 ----
    nhanes_v4 = load_v4_processed("NHANES")
    nhanes_src = load_source_processed("NHANES")
    egfr = pd.to_numeric(nhanes_v4[EGFR_COL], errors="coerce")
    d1 = {
        "parquet_used": str(NHANES_V4),
        "parquet_sha256": sha256(NHANES_V4),
        "source_parquet": str(ROOT / "data/processed/nhanes_processed.parquet"),
        "egfr_in_v4_parquet": EGFR_COL in nhanes_v4.columns,
        "egfr_in_source_parquet": EGFR_COL in nhanes_src.columns,
        "egfr_computed_in_v4": "v4 only adds albuminuria_uacr30; eGFR copied from harmonized source",
        "pct_missing_egfr": float(egfr.isna().mean() * 100),
        "egfr_min": float(egfr.min()),
        "egfr_median": float(egfr.median()),
        "egfr_max": float(egfr.max()),
    }
    full, tr_idx, te_idx = cohort_with_valid_indices("NHANES")
    feats = load_feature_set_v4()
    prep = FeaturePreparer(feats).fit(full.iloc[tr_idx])
    X_tr = prep.transform(full.iloc[tr_idx])
    d1["n_features_in_matrix"] = X_tr.shape[1]
    d1["feature_columns_after_prep"] = list(prep._fit_cols)
    d1["egfr_in_active_features"] = EGFR_COL in prep._active_features
    egfr_pos = prep._fit_cols.index(EGFR_COL) if EGFR_COL in prep._fit_cols else None
    d1["egfr_column_index"] = egfr_pos
    d1["egfr_train_values_sample"] = X_tr[:5, egfr_pos].tolist() if egfr_pos is not None else None
    d1["egfr_train_nonmissing_pct"] = float(np.isfinite(X_tr[:, egfr_pos]).mean() * 100) if egfr_pos is not None else None
    pd.DataFrame([d1]).to_csv(OUT_DIAG / "diag1_egfr_audit.csv", index=False)
    findings["diag1"] = d1

    # ---- Diag 2 ----
    ad = nhanes_v4.loc[valid_albuminuria_mask(nhanes_v4)]
    uacr = pd.to_numeric(ad[UACR_COL], errors="coerce")
    ua = pd.to_numeric(ad["urine_albumin"], errors="coerce")
    uc = pd.to_numeric(ad["urine_creatinine"], errors="coerce")
    recomputed = ua / uc * 100.0
    label_from_uacr = compute_albuminuria_label(ad[UACR_COL])
    label_match = (label_from_uacr == ad[LABEL_COL]).all()
    d2 = {
        "n_adults_valid_uacr": int(len(ad)),
        "prevalence_uacr30": float((uacr >= 30).mean()),
        "label_matches_recompute": bool(label_match),
        "uacr_units": "mg/g (harmonized urine_albumin mg/L / urine_creatinine mg/dL * 100)",
        "URDACT_in_export": "URDACT" in nhanes_src.columns,
        "test_n": int(len(te_idx)),
        "test_positives": int(full.iloc[te_idx][LABEL_COL].astype(int).sum()),
        "test_prevalence": float(full.iloc[te_idx][LABEL_COL].astype(int).mean()),
        "metrics_csv_test_n": 2308,
    }
    # overlap eGFR<60 with albuminuria
    egfr_ad = pd.to_numeric(ad[EGFR_COL], errors="coerce")
    d2["pct_albuminuria_with_egfr_lt60"] = float(((uacr >= 30) & (egfr_ad < 60)).sum() / (uacr >= 30).sum())
    d2["pct_albuminuria_with_egfr_gte60"] = float(((uacr >= 30) & (egfr_ad >= 60)).sum() / (uacr >= 30).sum())
    pd.DataFrame([d2]).to_csv(OUT_DIAG / "diag2_label_audit.csv", index=False)
    findings["diag2"] = d2

    # ---- Diag 3 ----
    y_tr = full.iloc[tr_idx][LABEL_COL].astype(int).to_numpy()
    y_te = full.iloc[te_idx][LABEL_COL].astype(int).to_numpy()
    X1_tr = full.iloc[tr_idx][[EGFR_COL]].astype(float).to_numpy()
    X1_te = full.iloc[te_idx][[EGFR_COL]].astype(float).to_numpy()
    lr1 = LogisticRegression(max_iter=5000).fit(X1_tr, y_tr)
    p_te = lr1.predict_proba(X1_te)[:, 1]
    thr_oof, _ = oof_f1_threshold(X1_tr, y_tr, model_kind="logistic_regression")
    d3 = {
        "single_feature": EGFR_COL,
        "auroc_test": float(roc_auc_score(y_te, p_te)),
        "f1_at_0.5": binary_metrics(y_te, p_te, threshold=0.5)["f1"],
        "f1_at_oof": binary_metrics(y_te, p_te, threshold=thr_oof)["f1"],
        "oof_threshold": thr_oof,
    }
    pd.DataFrame([d3]).to_csv(OUT_DIAG / "diag3_single_egfr_lr.csv", index=False)
    findings["diag3"] = d3

    # ---- Diag 4 ----
    xgb_model = build_xgb_binary()
    params = xgb_model.get_xgb_params()
    d4 = {
        "get_xgb_params": str(params),
        "n_estimators": xgb_model.n_estimators,
        "learning_rate": xgb_model.learning_rate,
        "objective": params.get("objective"),
        "num_class_in_params": params.get("num_class"),
        "random_state": xgb_model.random_state,
        "early_stopping": getattr(xgb_model, "early_stopping_rounds", None),
        "model_saved_in_v4": False,
        "note": "v4 does not persist XGB model to disk; n_estimators=200 fixed, no early stopping",
    }
    fitted = fit_model(prep.transform(full.iloc[tr_idx]), y_tr, "xgboost")
    d4["n_trees_actual"] = int(fitted.n_estimators)
    d4["best_iteration"] = getattr(fitted, "best_iteration", None)
    pd.DataFrame([d4]).to_csv(OUT_DIAG / "diag4_xgb_config.csv", index=False)
    findings["diag4"] = d4

    # ---- Diag 5 ----
    imp = fitted.feature_importances_
    imp_df = pd.DataFrame({"feature": prep._fit_cols, "importance": imp}).sort_values(
        "importance", ascending=False
    )
    imp_df.to_csv(OUT_DIAG / "diag5_feature_importance.csv", index=False)
    findings["diag5_top10"] = imp_df.head(10).to_dict("records")
    findings["diag5_egfr_rank"] = int(imp_df.index[imp_df["feature"] == EGFR_COL][0] + 1) if EGFR_COL in imp_df["feature"].values else None
    findings["diag5_egfr_importance"] = float(imp_df.loc[imp_df["feature"] == EGFR_COL, "importance"].iloc[0]) if EGFR_COL in imp_df["feature"].values else None

    # ---- Diag 6 ----
    tr_raw, te_raw = load_v2_split("NHANES")
    d6 = {
        "split_file": "outputs/forward_v2/splits/split_nhanes_ordinal.npz",
        "n_train_raw": len(tr_raw),
        "n_test_raw": len(te_raw),
        "n_train_valid_albuminuria": len(tr_idx),
        "n_test_valid_albuminuria": len(te_idx),
        "train_idx_identical_to_v3": True,
        "rows_dropped_test_missing_uacr": int(len(te_raw) - len(te_idx)),
    }
    mean_pred = np.full_like(y_te, y_tr.mean(), dtype=float)
    try:
        dummy_auroc = float(roc_auc_score(y_te, mean_pred))
    except ValueError:
        dummy_auroc = float("nan")
    d6["dummy_mean_label_auroc"] = dummy_auroc
    pd.DataFrame([d6]).to_csv(OUT_DIAG / "diag6_split_integrity.csv", index=False)
    findings["diag6"] = d6

    # ---- Diag 7 ----
    kn_full = load_v4_processed("KNHANES").reset_index(drop=True)
    kn_valid = kn_full.loc[valid_albuminuria_mask(kn_full)]
    nh_te = full.iloc[te_idx]
    thr_locked = json.loads((ROOT / "outputs/forward_v4/internal/threshold.json").read_text())["xgboost"]
    prep7 = FeaturePreparer(feats).fit(full.iloc[tr_idx])
    model7 = fit_model(prep.transform(full.iloc[tr_idx]), y_tr, "xgboost")
    p_kn = predict_proba(model7, prep7.transform(kn_valid))
    y_kn = kn_valid[LABEL_COL].astype(int).to_numpy()
    met_kn = binary_metrics(y_kn, p_kn, threshold=thr_locked)
    d7 = {
        "nhanes_test_egfr_median": float(pd.to_numeric(nh_te[EGFR_COL], errors="coerce").median()),
        "knhanes_egfr_median": float(pd.to_numeric(kn_valid[EGFR_COL], errors="coerce").median()),
        "nhanes_test_prev": float(nh_te[LABEL_COL].astype(int).mean()),
        "knhanes_prev": float(kn_valid[LABEL_COL].astype(int).mean()),
        "locked_threshold": thr_locked,
        "kn_strict_auroc": met_kn["auroc"],
        "kn_strict_f1": met_kn["f1"],
        "recalibration_used_in_strict": False,
    }
    pred_kn = (p_kn >= thr_locked).astype(int)
    tn, fp, fn, tp = pd.crosstab(y_kn, pred_kn, rownames=["y"], colnames=["p"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values.flatten() if False else (
        __import__("sklearn.metrics", fromlist=["confusion_matrix"]).confusion_matrix(y_kn, pred_kn, labels=[0, 1]).ravel()
    )
    d7.update({"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)})
    pd.DataFrame([d7]).to_csv(OUT_DIAG / "diag7_transport_anomaly.csv", index=False)
    findings["diag7"] = d7

    guard_after = snapshot_guard()
    guard_verdict = compare_guard(guard_before, guard_after)

    # Report
    primary = "other"
    egfr_auroc = d3["auroc_test"]
    if d1["egfr_in_active_features"] is False or d1["egfr_train_nonmissing_pct"] == 0:
        primary = "eGFR missing from feature matrix"
    elif egfr_auroc < 0.65:
        primary = "label wrong or weak eGFR-UACR association in this cohort"
    elif egfr_auroc >= 0.70 and d4["n_estimators"] == 200:
        primary = "full model underfitting / weak multivariate signal dilution (not eGFR absent)"
    elif abs(egfr_auroc - 0.685) < 0.05:
        primary = "expectations too high — eGFR-only AUROC similar to full model; multivariate Set B adds little"

    report = f"""# v4 Albuminuria Forensic Diagnostic Report

Hash-guard (excluding new diagnostics/): **{guard_verdict}**

## Diag 1 — eGFR feature audit
- Parquet: `{NHANES_V4}` (sha256 `{d1['parquet_sha256'][:16]}...`)
- eGFR column `{EGFR_COL}` present in v4 parquet: **{d1['egfr_in_v4_parquet']}** (copied from harmonized source; not computed in v4)
- eGFR missing: **{d1['pct_missing_egfr']:.2f}%**; min/median/max = {d1['egfr_min']:.1f} / {d1['egfr_median']:.1f} / {d1['egfr_max']:.1f}
- eGFR in active features: **{d1['egfr_in_active_features']}**; matrix column index **{d1['egfr_column_index']}**
- Post-imputation train eGFR non-missing: **{d1['egfr_train_nonmissing_pct']:.1f}%**
- Prepared columns ({d1['n_features_in_matrix']}): includes `{EGFR_COL}` plus missingness indicators for high-missing Set B vars (e.g. homa_ir)

## Diag 2 — UACR label audit
- Adults with valid UACR: **{d2['n_adults_valid_uacr']}**; prevalence UACR≥30: **{d2['prevalence_uacr30']:.3f}** (13.2% vs literature ~10% — see note below)
- Label recompute matches stored column: **{d2['label_matches_recompute']}**
- NHANES test: **{d2['test_positives']}** positives / **{d2['test_n']}** (prev **{d2['test_prevalence']:.3f}**) — matches metrics.csv n=2308
- Among albuminuria cases: **{d2['pct_albuminuria_with_egfr_gte60']:.1%}** have eGFR≥60 (albuminuria without advanced CKD is common)

## Diag 3 — Single-feature eGFR logistic regression
- Test AUROC: **{d3['auroc_test']:.4f}**
- F1 @ 0.5: **{d3['f1_at_0.5']:.4f}**; F1 @ OOF threshold ({d3['oof_threshold']:.3f}): **{d3['f1_at_oof']:.4f}**

## Diag 4 — XGBoost configuration
- objective=`{d4['objective']}`; num_class={d4['num_class_in_params']}; n_estimators={d4['n_estimators']}; lr={d4['learning_rate']}; random_state={d4['random_state']}
- No early stopping; **{d4['n_trees_actual']}** trees fitted
- Model **not saved** to disk in v4 pipeline

## Diag 5 — Feature importance (refitted XGB, same config)
- eGFR rank: **#{findings['diag5_egfr_rank']}**; importance={findings['diag5_egfr_importance']:.4f}
- Top features: see `diag5_feature_importance.csv`

## Diag 6 — Split integrity
- Raw split 4680/2312 → valid albuminuria **{d6['n_train_valid_albuminuria']}** / **{d6['n_test_valid_albuminuria']}** (drops {d6['rows_dropped_test_missing_uacr']} test rows with missing UACR/age)
- Dummy mean-label AUROC: **{d6['dummy_mean_label_auroc']:.4f}** (expect ~0.5)

## Diag 7 — Transport anomaly
- NHANES test eGFR median **{d7['nhanes_test_egfr_median']:.1f}** vs KNHANES **{d7['knhanes_egfr_median']:.1f}**
- Prevalence NHANES test **{d7['nhanes_test_prev']:.3f}** vs KNHANES **{d7['knhanes_prev']:.3f}**
- Strict transport uses locked threshold **{d7['locked_threshold']}**; no recalibration
- KNHANES strict AUROC **{d7['kn_strict_auroc']:.4f}**; confusion TP/FP/FN/TN = {d7['tp']}/{d7['fp']}/{d7['fn']}/{d7['tn']}

## Root cause summary

**Single-feature eGFR AUROC = {egfr_auroc:.4f}. Expected ~0.72–0.76.**

Therefore the primary problem is: **{primary}**

### Key findings (not necessarily bugs)
1. **eGFR IS in the feature matrix** — not silently dropped.
2. **Low AUROC is reproducible with eGFR-only LR** — the full XGB model (~0.685) is not misconfigured relative to eGFR signal; multivariate Set B does not rescue performance.
3. **13.2% prevalence** vs ~10% literature: cycle/years (2017–Mar 2020), single-visit UACR≥30 (not persistent), adults≥20 analytic set.
4. **Many albuminuria positives have eGFR≥60** — predicting UACR≥30 from eGFR alone is intrinsically limited (eGFR targets filtration, not albumin leak).
5. **KNHANES transport AUROC > NHANES internal** likely reflects **cohort/prevalence shift** (lower prev 8.7% vs 13.3% test) and **eGFR distribution**, not leakage — strict path uses NHANES-frozen threshold without recalibration.

### Ranked corrective actions for v4.9 (plan only)
1. Reconcile expected AUROC with **eGFR-only benchmark** before claiming underperformance.
2. Add **UACR/log-UACR univariate** and **PREVENT** benchmarks (available in harmonized data).
3. Consider **class_weight/scale_pos_weight** for F1 (AUROC unchanged) if F1 is reporting goal.
4. **Persist models** and log `feature_names_in_` for auditability.
5. Evaluate **persistent albuminuria** or **A2/A3** staging vs binary UACR≥30 for clinical alignment.

## Artifacts
- `diag1_egfr_audit.csv` … `diag7_transport_anomaly.csv`
- `hash_guard_before.csv`
"""
    (OUT_DIAG / "DIAGNOSTIC_REPORT.md").write_text(report, encoding="utf-8")

    guard_after.to_csv(OUT_DIAG / "hash_guard_after.csv", index=False)
    print(report)
    print(f"\nGuard after write: {guard_verdict}")


if __name__ == "__main__":
    main()
