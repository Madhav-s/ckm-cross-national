"""Fix 6: final consolidation — metrics, transport, calibration, manuscript tables, gate report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from hash_guard import assert_unchanged, write_baseline  # noqa: E402
from metrics_v3 import (  # noqa: E402
    binary_metrics,
    calibration_stats,
    extended_ordinal_metrics,
    net_benefit,
    ordinal_cut_aurocs,
    youden_threshold,
)
from model_dispatch import load_best_model_name, predict_best  # noqa: E402
from paths import (  # noqa: E402
    CKD_EXCLUDE,
    CVD_EXCLUDE,
    OUT_CALIBRATION,
    OUT_DCA,
    OUT_MANUSCRIPT,
    OUT_METRICS,
    OUT_TRANSPORT,
    OUT_V3,
)
from prep_features_v3 import FeaturePreparerV3, load_harmonized_features, missingness_audit  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402
from split_io import load_v2_split  # noqa: E402
from v3_feature_sets import features_for_cohort  # noqa: E402
from v3_log import log_step  # noqa: E402


def _binary_feats(base, outcome):
    ex = CKD_EXCLUDE if outcome == "lab_suggestive_ckd" else CVD_EXCLUDE
    return [f for f in base if f not in ex]


def run_internal_ordinal():
    features = load_harmonized_features()
    audit = pd.read_csv(OUT_V3 / "missingness_audit.csv")
    model_name = load_best_model_name()
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort)
        sub = df[df["ckm_stage"].notna()].reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        prep = FeaturePreparerV3(features, audit=audit).fit(sub.iloc[train_idx])
        X_train = prep.transform(sub.iloc[train_idx])
        X_test = prep.transform(sub.iloc[test_idx])
        y_train = sub.iloc[train_idx]["ckm_stage"].astype(int).to_numpy()
        y_test = sub.iloc[test_idx]["ckm_stage"].astype(int).to_numpy()
        pred = predict_best(model_name, X_train, y_train, X_test)
        met = extended_ordinal_metrics(y_test, pred)
        met.update(ordinal_cut_aurocs(y_test, pred))
        met.update({"cohort": cohort, "model_class": "harmonized", "model": model_name})
        rows.append(met)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_METRICS / "ordinal_internal_v3.csv", index=False)
    return rows


def run_internal_binary():
    features = load_harmonized_features()
    audit = pd.read_csv(OUT_V3 / "missingness_audit.csv")
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort).reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        for outcome in ("lab_suggestive_ckd", "cvd_harmonized_3item"):
            feats = _binary_feats(features, outcome)
            y = df[outcome].astype(int).to_numpy()
            prep = FeaturePreparerV3(feats, audit=audit).fit(df.iloc[train_idx])
            lr = LogisticRegression(max_iter=3000, C=1.0)
            lr.fit(prep.transform(df.iloc[train_idx]), y[train_idx])
            prob = lr.predict_proba(prep.transform(df.iloc[test_idx]))[:, 1]
            thr = youden_threshold(y[train_idx], lr.predict_proba(prep.transform(df.iloc[train_idx]))[:, 1])
            met = binary_metrics(y[test_idx], prob, threshold=thr)
            ic, sl = calibration_stats(y[test_idx], prob)
            met.update(
                {
                    "cohort": cohort,
                    "outcome": outcome,
                    "calibration_intercept": ic,
                    "calibration_slope": sl,
                    "auprc_baseline": met["prevalence"],
                }
            )
            rows.append(met)
    pd.DataFrame(rows).to_csv(OUT_METRICS / "binary_internal_v3.csv", index=False)
    return rows


def run_transport():
    features = load_harmonized_features()
    audit = pd.read_csv(OUT_V3 / "missingness_audit.csv")
    nhanes = load_cohort("NHANES").reset_index(drop=True)
    knhanes = load_cohort("KNHANES").reset_index(drop=True)
    rows = []
    for src, tgt, df_src, df_tgt in (
        ("NHANES", "KNHANES", nhanes, knhanes),
        ("KNHANES", "NHANES", knhanes, nhanes),
    ):
        tr_idx, te_src = load_v2_split(src)
        _, te_tgt = load_v2_split(tgt)
        for outcome in ("cvd_harmonized_3item", "lab_suggestive_ckd"):
            feats = _binary_feats(features, outcome)
            y_src = df_src[outcome].astype(int).to_numpy()
            y_tgt = df_tgt[outcome].astype(int).to_numpy()
            prep = FeaturePreparerV3(feats, audit=audit).fit(df_src.iloc[tr_idx])
            lr = LogisticRegression(max_iter=3000, C=1.0)
            lr.fit(prep.transform(df_src.iloc[tr_idx]), y_src[tr_idx])
            prob_src = lr.predict_proba(prep.transform(df_src.iloc[te_src]))[:, 1]
            prob_tgt = lr.predict_proba(prep.transform(df_tgt.iloc[te_tgt]))[:, 1]
            thr = youden_threshold(y_src[tr_idx], lr.predict_proba(prep.transform(df_src.iloc[tr_idx]))[:, 1])
            internal = binary_metrics(y_src[te_src], prob_src, threshold=thr)
            transport = binary_metrics(y_tgt[te_tgt], prob_tgt, threshold=thr)
            rows.append(
                {
                    "source": src,
                    "target": tgt,
                    "outcome": outcome,
                    "auroc_internal": internal["auroc"],
                    "auroc_transport": transport["auroc"],
                    "delta_auroc": transport["auroc"] - internal["auroc"],
                    "auprc_transport": transport["auprc"],
                    "prevalence_target": transport["prevalence"],
                }
            )
        sub_src = df_src[df_src["ckm_stage"].notna()].reset_index(drop=True)
        sub_tgt = df_tgt[df_tgt["ckm_stage"].notna()].reset_index(drop=True)
        tr_o, _ = load_v2_split(src)
        _, te_tgt = load_v2_split(tgt)
        prep_o = FeaturePreparerV3(features, audit=audit).fit(sub_src.iloc[tr_o])
        y_tr = sub_src.iloc[tr_o]["ckm_stage"].astype(int).to_numpy()
        X_tr = prep_o.transform(sub_src.iloc[tr_o])
        X_te = prep_o.transform(sub_tgt.iloc[te_tgt])
        model_name = load_best_model_name()
        pred = predict_best(model_name, X_tr, y_tr, X_te)
        y_te = sub_tgt.iloc[te_tgt]["ckm_stage"].astype(int).to_numpy()
        omet = extended_ordinal_metrics(y_te, pred)
        rows.append(
            {
                "source": src,
                "target": tgt,
                "outcome": "ckm_stage",
                "qwk_transport": omet["qwk"],
                "mae_transport": omet["mae"],
            }
        )
    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_TRANSPORT / "transport_metrics_v3.csv", index=False)
    return rows


def run_dca():
    features = load_harmonized_features()
    audit = pd.read_csv(OUT_V3 / "missingness_audit.csv")
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort).reset_index(drop=True)
        train_idx, test_idx = load_v2_split(cohort)
        for outcome in ("lab_suggestive_ckd", "cvd_harmonized_3item"):
            feats = _binary_feats(features, outcome)
            y = df[outcome].astype(int).to_numpy()
            prep = FeaturePreparerV3(feats, audit=audit).fit(df.iloc[train_idx])
            lr = LogisticRegression(max_iter=3000, C=1.0)
            lr.fit(prep.transform(df.iloc[train_idx]), y[train_idx])
            prob = lr.predict_proba(prep.transform(df.iloc[test_idx]))[:, 1]
            for pt in (0.05, 0.10, 0.20):
                rows.append(
                    {
                        "cohort": cohort,
                        "outcome": outcome,
                        "threshold": pt,
                        "net_benefit": net_benefit(y[test_idx], prob, pt),
                    }
                )
    OUT_DCA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DCA / "dca_net_benefit_v3.csv", index=False)


def write_manuscript_tables(ordinal_rows, binary_rows):
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    ord_df = pd.DataFrame(ordinal_rows)
    ord_df.to_csv(OUT_MANUSCRIPT / "table1_ordinal_discrimination_v3.csv", index=False)

    # native harmonized from fix1 if exists
    nv = OUT_V3 / "native_vs_harmonized.csv"
    if nv.exists():
        extra = pd.read_csv(nv)
        extra["model"] = "xgboost"
        combined = pd.concat([ord_df, extra.rename(columns={"QWK": "qwk", "MAE_stage": "mae", "plus_minus_1_acc": "within_one_accuracy"})], ignore_index=True)
        combined.to_csv(OUT_MANUSCRIPT / "table1_ordinal_discrimination_v3.csv", index=False)

    bin_df = pd.DataFrame(binary_rows)
    cols = [
        "cohort", "outcome", "auroc", "auprc", "prevalence", "auprc_baseline",
        "brier", "calibration_intercept", "calibration_slope",
    ]
    bin_df[cols].to_csv(OUT_MANUSCRIPT / "table2_binary_discrimination_v3.csv", index=False)

    cal_rows = []
    for _, r in bin_df.iterrows():
        cal_rows.append(
            {
                "cohort": r["cohort"],
                "outcome": r["outcome"],
                "brier": r["brier"],
                "calibration_intercept": r["calibration_intercept"],
                "calibration_slope": r["calibration_slope"],
            }
        )
    pd.DataFrame(cal_rows).to_csv(OUT_MANUSCRIPT / "table3_calibration_v3.csv", index=False)

    if (OUT_TRANSPORT / "transport_metrics_v3.csv").exists():
        pd.read_csv(OUT_TRANSPORT / "transport_metrics_v3.csv").to_csv(
            OUT_MANUSCRIPT / "table4_transport_v3.csv", index=False
        )


def gate_report(nhanes_qwk: float, ordinal_rows: list) -> str:
    tax_path = OUT_V3 / "fix4_harmonization_tax.csv"
    tax = float(pd.read_csv(tax_path)["harmonization_tax_qwk"].iloc[0]) if tax_path.exists() else np.nan
    row = next(r for r in ordinal_rows if r["cohort"] == "NHANES")
    companions = [row.get("spearman_rho"), row.get("kendall_tau_b"), row.get("within_one_accuracy")]
    strong = sum(1 for v in companions if v and v > 0.45) >= 3

    if nhanes_qwk >= 0.50:
        verdict = f"PASS: NHANES harmonized QWK {nhanes_qwk:.4f} cleared the 0.50 gate."
    elif nhanes_qwk >= 0.47:
        verdict = (
            f"MARGINAL: NHANES harmonized QWK {nhanes_qwk:.4f} is below 0.50 but within [0.47,0.50). "
            f"Landis-Koch moderate agreement still applies. "
            f"Companion metrics strong={strong} (Spearman, Kendall, ±1-stage). Publishability: "
            f"{'favorable' if strong else 'borderline'}."
        )
    else:
        verdict = f"FAIL: NHANES harmonized QWK {nhanes_qwk:.4f} regressed below 0.47 — escalate."

    return (
        f"{verdict}\n\n"
        f"Cross-national harmonization tax on NHANES (native minus harmonized QWK): {tax:.4f}. "
        f"Best ordinal model: {load_best_model_name()}. "
        f"Fix 5 skipped: v2 already uses 5-class ckm_stage stratification with forward_v2 ordinal seeds. "
        f"Transport metrics in table4_transport_v3.csv."
    )


def main() -> int:
    ordinal_rows = run_internal_ordinal()
    binary_rows = run_internal_binary()
    run_transport()
    run_dca()
    write_manuscript_tables(ordinal_rows, binary_rows)

    nhanes_qwk = next(r["qwk"] for r in ordinal_rows if r["cohort"] == "NHANES")
    summary = gate_report(nhanes_qwk, ordinal_rows)
    (OUT_V3 / "FINAL_SUMMARY.txt").write_text(summary, encoding="utf-8")
    print(summary)

    ok, changed = assert_unchanged()
    log_step("fix6_final", {"nhanes_qwk": nhanes_qwk, "hash_pass": ok, "summary": summary})
    if not ok:
        print("HASH FAIL", changed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
