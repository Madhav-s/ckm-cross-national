"""Fix 2 — KNHANES self-report kidney variable (Branch A from raw files).

Build a `ckd_self_report` column from raw NHANES KIQ022 and KNHANES DN1_dg without
touching processed parquets. Train primary-style LR on this self-report outcome,
run NHANES<->KNHANES transport, compare against lab-CKD predictions, and produce a
healthcare-access awareness-selection 2x2 stratified by education / income / diabetes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from feature_sets import feature_list_for_outcome
from metrics_utils import bootstrap_confusion_cis, bootstrap_probabilistic_cis
from prep_data import prep_xy_custom

from .common import (
    COHORT_NAMES,
    N_BOOT,
    ROOT,
    SEED,
    load_cohorts,
    load_hp_params,
    load_primary_lr_predictions,
)


def _read_nhanes_kiq() -> pd.DataFrame:
    """KIQ022: 1=yes, 2=no, 7=refused, 9=don't know, .=missing → ckd_self_report 0/1/NaN."""
    df = pd.read_sas(ROOT / "data" / "raw" / "nhanes" / "P_KIQ_U.XPT", format="xport")
    df = df[["SEQN", "KIQ022"]].copy()
    df["SEQN"] = df["SEQN"].astype(int)
    val = pd.to_numeric(df["KIQ022"], errors="coerce")
    df["ckd_self_report"] = np.where(val == 1, 1.0, np.where(val == 2, 0.0, np.nan))
    df["source_value"] = val
    df["source_cycle"] = "P_2017_2020"
    return df.rename(columns={"SEQN": "patient_id"})


def _read_knhanes_dn1() -> pd.DataFrame:
    """DN1_dg: 0=no, 1=yes, 8=non-applicable, 9=unknown/refused, NaN=missing."""
    import pyreadstat

    frames = []
    for cycle in ["HN19", "HN20", "HN21"]:
        df, _ = pyreadstat.read_sav(
            str(ROOT / "data" / "raw" / "knhanes" / f"{cycle}_all.sav"),
            usecols=["ID", "DN1_dg"],
            apply_value_formats=False,
        )
        df["source_cycle"] = cycle
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    val = pd.to_numeric(raw["DN1_dg"], errors="coerce")
    raw["ckd_self_report"] = np.where(val == 1, 1.0, np.where(val == 0, 0.0, np.nan))
    raw["source_value"] = val
    return raw.rename(columns={"ID": "patient_id"})[
        ["patient_id", "ckd_self_report", "source_value", "source_cycle"]
    ]


def _build_self_report_labels(cohorts: dict[str, dict[str, Any]]) -> dict[str, pd.DataFrame]:
    nhanes_sr = _read_nhanes_kiq()
    knhanes_sr = _read_knhanes_dn1()
    out = {}
    for prefix, raw in [("nhanes", nhanes_sr), ("knhanes", knhanes_sr)]:
        cfg = cohorts[prefix]["cfg"]
        df = cohorts[prefix]["df"]
        ids = df[cfg.id_col].astype(raw["patient_id"].dtype)
        analytic = pd.DataFrame({cfg.id_col: ids})
        joined = analytic.merge(
            raw, how="left", left_on=cfg.id_col, right_on="patient_id"
        )
        join_rate = joined["ckd_self_report"].notna().mean()
        n_pos = int(joined["ckd_self_report"].fillna(0).sum())
        n_obs = int(joined["ckd_self_report"].notna().sum())
        print(
            f"  [{prefix}] join: {n_obs}/{len(joined)} ({join_rate:.1%}) "
            f"non-missing self-report; positives={n_pos}",
            flush=True,
        )
        if join_rate < 0.80:
            print(
                f"  WARN: {prefix} join rate {join_rate:.1%} < 80%; continuing per spec.",
                flush=True,
            )
        out[prefix] = joined[["patient_id", "ckd_self_report", "source_value", "source_cycle"]]
    return out


def _fit_predict_self_report(
    cohorts: dict[str, dict[str, Any]],
    sr_labels: dict[str, pd.DataFrame],
    paths: dict[str, Path],
) -> dict[str, dict[str, Any]]:
    """Fit primary-style LR per cohort, save predictions + metrics CSV."""
    features = feature_list_for_outcome("ckd_lab")
    features = [f for f in features if f != "ckd_self_report"]
    results: dict[str, dict[str, Any]] = {}

    metric_rows = []
    for prefix, bundle in cohorts.items():
        cfg = bundle["cfg"]
        df = bundle["df"]
        train_idx, test_idx = bundle["train_idx"], bundle["test_idx"]
        sr = sr_labels[prefix].set_index("patient_id")["ckd_self_report"]
        y = (
            df[cfg.id_col]
            .map(sr)
            .astype(float)
            .to_numpy()
        )
        train_mask_present = ~np.isnan(y[train_idx])
        test_mask_present = ~np.isnan(y[test_idx])
        train_idx_f = train_idx[train_mask_present]
        test_idx_f = test_idx[test_mask_present]
        y_train_int = y[train_idx_f].astype(int)
        y_test_int = y[test_idx_f].astype(int)
        n_train_pos = int(y_train_int.sum())
        n_test_pos = int(y_test_int.sum())
        if n_train_pos < 10 or n_test_pos < 5:
            print(
                f"  SKIP {prefix}: too few positives (train={n_train_pos}, test={n_test_pos})",
                flush=True,
            )
            continue

        hp_uw = load_hp_params(prefix, weighted=False)
        hp_w = load_hp_params(prefix, weighted=True)
        sw_train = bundle["sw_train"][train_mask_present] if bundle["sw_train"] is not None else None
        sw_test = bundle["sw_test"][test_mask_present] if bundle["sw_test"] is not None else None

        for weighted, hp_dict, ws_label, sw_tr_arg in [
            (False, hp_uw, "unweighted", None),
            (True, hp_w, "weighted", sw_train),
        ]:
            X_tr_df, _, imputer = prep_xy_custom(df, train_idx_f, y_train_int, features)
            X_te_df, _, _ = prep_xy_custom(df, test_idx_f, y_test_int, features, imputer)
            X_tr = X_tr_df.to_numpy(dtype=float)
            X_te = X_te_df.to_numpy(dtype=float)
            C = float(hp_dict.get("C", 1.0))
            lr = LogisticRegression(
                penalty="l2", C=C, solver="lbfgs", max_iter=5000,
                class_weight="balanced", random_state=SEED,
            )
            lr.fit(X_tr, y_train_int, sample_weight=sw_tr_arg)
            p_train = lr.predict_proba(X_tr)[:, 1]
            p_test = lr.predict_proba(X_te)[:, 1]

            preds_df = pd.DataFrame(
                {
                    "split": ["train"] * len(p_train) + ["test"] * len(p_test),
                    "patient_id": np.concatenate(
                        [
                            df.iloc[train_idx_f][cfg.id_col].astype(str).to_numpy(),
                            df.iloc[test_idx_f][cfg.id_col].astype(str).to_numpy(),
                        ]
                    ),
                    "true_label": np.concatenate([y_train_int, y_test_int]),
                    "predicted_probability": np.concatenate([p_train, p_test]),
                    "weight_spec": ws_label,
                }
            )
            pred_path = (
                paths["knhanes_sr_predictions"]
                / f"{prefix}_ckd_self_report_lr_{ws_label}.csv"
            )
            preds_df.to_csv(pred_path, index=False)

            from f1_threshold_utils import f1_optimal_threshold

            tval, _ = f1_optimal_threshold(
                y_train_int, p_train, sample_weight=sw_tr_arg
            )
            prob_cis = bootstrap_probabilistic_cis(
                y_test_int, p_test,
                n_boot=N_BOOT, seed=SEED, sample_weight=sw_test if weighted else None,
            )
            conf_cis = bootstrap_confusion_cis(
                y_test_int, p_test, tval,
                n_boot=N_BOOT, seed=SEED, sample_weight=sw_test if weighted else None,
            )
            row = {
                "cohort": COHORT_NAMES[prefix],
                "weight_spec": ws_label,
                "n_train": int(len(y_train_int)),
                "n_test": int(len(y_test_int)),
                "n_train_pos": n_train_pos,
                "n_test_pos": n_test_pos,
                "threshold": tval,
            }
            for k in ("auroc", "auprc", "brier"):
                row[f"{k}_point"], row[f"{k}_lo"], row[f"{k}_hi"] = prob_cis[k]
            for k in ("sensitivity", "specificity", "ppv", "npv", "f1"):
                row[f"{k}_point"], row[f"{k}_lo"], row[f"{k}_hi"] = conf_cis[k]
            metric_rows.append(row)

            if ws_label == "unweighted":
                results[prefix] = {
                    "imputer": imputer,
                    "lr": lr,
                    "features": features,
                    "p_test": p_test,
                    "y_test": y_test_int,
                    "test_idx_f": test_idx_f,
                    "threshold": tval,
                }

    pd.DataFrame(metric_rows).to_csv(paths["knhanes_self_report"] / "metrics.csv", index=False)
    return results


def _transport(
    cohorts: dict[str, dict[str, Any]],
    sr_labels: dict[str, pd.DataFrame],
    paths: dict[str, Path],
) -> None:
    """Fit on source train, predict on target test for self-report outcome."""
    features = feature_list_for_outcome("ckd_lab")
    features = [f for f in features if f != "ckd_self_report"]
    rows = []
    for src, tgt in [("nhanes", "knhanes"), ("knhanes", "nhanes")]:
        src_b, tgt_b = cohorts[src], cohorts[tgt]
        src_sr = sr_labels[src].set_index("patient_id")["ckd_self_report"]
        tgt_sr = sr_labels[tgt].set_index("patient_id")["ckd_self_report"]
        y_src = (
            src_b["df"][src_b["cfg"].id_col].map(src_sr).astype(float).to_numpy()
        )
        y_tgt = (
            tgt_b["df"][tgt_b["cfg"].id_col].map(tgt_sr).astype(float).to_numpy()
        )
        tr_idx = src_b["train_idx"]
        tr_mask = ~np.isnan(y_src[tr_idx])
        tr_idx_f = tr_idx[tr_mask]
        te_idx = tgt_b["test_idx"]
        te_mask = ~np.isnan(y_tgt[te_idx])
        te_idx_f = te_idx[te_mask]
        y_tr_int = y_src[tr_idx_f].astype(int)
        y_te_int = y_tgt[te_idx_f].astype(int)
        if y_tr_int.sum() < 10 or y_te_int.sum() < 5:
            continue

        X_tr_df, _, imputer = prep_xy_custom(src_b["df"], tr_idx_f, y_tr_int, features)
        X_te_df, _, _ = prep_xy_custom(tgt_b["df"], te_idx_f, y_te_int, features, imputer)

        hp_dict = load_hp_params(src, weighted=False)
        C = float(hp_dict.get("C", 1.0))
        lr = LogisticRegression(
            penalty="l2", C=C, solver="lbfgs", max_iter=5000,
            class_weight="balanced", random_state=SEED,
        )
        lr.fit(X_tr_df.to_numpy(dtype=float), y_tr_int)
        p_te = lr.predict_proba(X_te_df.to_numpy(dtype=float))[:, 1]

        cis = bootstrap_probabilistic_cis(
            y_te_int, p_te, n_boot=N_BOOT, seed=SEED, sample_weight=None,
        )
        row = {
            "source": COHORT_NAMES[src],
            "target": COHORT_NAMES[tgt],
            "outcome": "ckd_self_report",
            "n_train_src": int(len(y_tr_int)),
            "n_test_tgt": int(len(y_te_int)),
            "n_test_pos_tgt": int(y_te_int.sum()),
        }
        for k in ("auroc", "auprc", "brier"):
            row[f"{k}_point"], row[f"{k}_lo"], row[f"{k}_hi"] = cis[k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(paths["knhanes_self_report"] / "transport_results.csv", index=False)


def _lab_vs_self_report(
    cohorts: dict[str, dict[str, Any]],
    sr_results: dict[str, dict[str, Any]],
    paths: dict[str, Path],
) -> None:
    """Spearman ρ on per-patient probs; Jaccard at F1-optimal."""
    from scipy.stats import spearmanr
    from sklearn.metrics import jaccard_score

    rows = []
    for prefix in ("nhanes", "knhanes"):
        if prefix not in sr_results:
            continue
        bundle = cohorts[prefix]
        cfg = bundle["cfg"]
        df = bundle["df"]

        lab = load_primary_lr_predictions(prefix, "ckd_lab")
        lab_test = lab[lab["split"] == "test"].set_index("patient_id")
        sr_pred = pd.DataFrame(
            {
                "patient_id": df.iloc[sr_results[prefix]["test_idx_f"]][cfg.id_col].to_numpy(),
                "p_sr": sr_results[prefix]["p_test"],
                "y_sr": sr_results[prefix]["y_test"],
            }
        )
        sr_pred["patient_id"] = sr_pred["patient_id"].astype(lab_test.index.dtype)
        merged = sr_pred.merge(
            lab_test[["predicted_probability", "true_label"]],
            left_on="patient_id", right_index=True, how="inner",
        ).rename(columns={"predicted_probability": "p_lab", "true_label": "y_lab"})
        if merged.empty:
            continue

        rho, p = spearmanr(merged["p_lab"], merged["p_sr"])
        sr_thr = sr_results[prefix]["threshold"]
        lab_thr = 0.5  # spec: F1-optimal of self-report side compared against lab default
        try:
            # use lab f1-optimal threshold from primary thresholds file when present
            thr_path = ROOT / "outputs" / "ckd_cvd" / "f1_optimal_thresholds.csv"
            if thr_path.exists():
                df_thr = pd.read_csv(thr_path)
                sel = df_thr[
                    (df_thr.get("dataset", "").astype(str).str.lower() == prefix)
                    & (df_thr.get("outcome", "") == "ckd_lab")
                    & (df_thr.get("model", "") == "logistic_regression")
                ]
                if not sel.empty:
                    lab_thr = float(sel.iloc[0].get("threshold", 0.5))
        except Exception:
            pass
        sr_bin = (merged["p_sr"] >= sr_thr).astype(int).to_numpy()
        lab_bin = (merged["p_lab"] >= lab_thr).astype(int).to_numpy()
        jac = float(jaccard_score(lab_bin, sr_bin, zero_division=0))
        rows.append(
            {
                "cohort": COHORT_NAMES[prefix],
                "n_overlap": int(len(merged)),
                "spearman_rho_probs": float(rho),
                "spearman_p_value": float(p),
                "jaccard_binary": jac,
                "lab_threshold": lab_thr,
                "self_report_threshold": sr_thr,
            }
        )
    pd.DataFrame(rows).to_csv(
        paths["knhanes_self_report"] / "lab_vs_self_report_comparison.csv", index=False
    )


def _awareness_selection(
    cohorts: dict[str, dict[str, Any]],
    sr_labels: dict[str, pd.DataFrame],
    paths: dict[str, Path],
) -> None:
    """2x2 lab vs self-report flag, stratified by education / income / diabetes."""
    rows = []
    for prefix in ("nhanes", "knhanes"):
        bundle = cohorts[prefix]
        df = bundle["df"]
        cfg = bundle["cfg"]
        outcomes = bundle["outcomes"]
        sr_idx = sr_labels[prefix].set_index("patient_id")
        sr_aligned = df[cfg.id_col].map(sr_idx["ckd_self_report"]).astype(float)
        lab = outcomes["ckd_lab"].astype(float)

        for strat_col, label in [
            ("education_2level", "education_2level"),
            ("income_quintile_harmonized", "income_quintile"),
            ("has_diabetes", "has_diabetes_proxy"),
        ]:
            if strat_col not in df.columns:
                rows.append({"cohort": COHORT_NAMES[prefix], "stratifier": label, "level": "(missing column)",
                             "n": 0, "lab_only": 0, "sr_only": 0, "both": 0, "neither": 0})
                continue
            sub = pd.DataFrame(
                {
                    "level": df[strat_col].astype("object"),
                    "lab": lab,
                    "sr": sr_aligned,
                }
            )
            sub = sub.dropna(subset=["lab", "sr", "level"])
            if sub.empty:
                continue
            for lvl, g in sub.groupby("level"):
                lab_b = (g["lab"] >= 0.5).astype(int)
                sr_b = (g["sr"] >= 0.5).astype(int)
                rows.append(
                    {
                        "cohort": COHORT_NAMES[prefix],
                        "stratifier": label,
                        "level": str(lvl),
                        "n": int(len(g)),
                        "lab_only": int(((lab_b == 1) & (sr_b == 0)).sum()),
                        "sr_only": int(((lab_b == 0) & (sr_b == 1)).sum()),
                        "both": int(((lab_b == 1) & (sr_b == 1)).sum()),
                        "neither": int(((lab_b == 0) & (sr_b == 0)).sum()),
                    }
                )
    pd.DataFrame(rows).to_csv(
        paths["knhanes_self_report"] / "awareness_selection_analysis.csv", index=False
    )


def run(paths: dict[str, Path]) -> None:
    cohorts = load_cohorts()
    sr_labels = _build_self_report_labels(cohorts)
    for prefix, lab in sr_labels.items():
        lab.to_csv(
            paths["knhanes_self_report"]
            / f"ckd_self_report_labels_{prefix}.csv",
            index=False,
        )
    sr_results = _fit_predict_self_report(cohorts, sr_labels, paths)
    _transport(cohorts, sr_labels, paths)
    _lab_vs_self_report(cohorts, sr_results, paths)
    _awareness_selection(cohorts, sr_labels, paths)

    summary = (
        "# Fix 2 — Self-report kidney variable (Branch A)\n\n"
        "Built `ckd_self_report` directly from raw cohort data:\n"
        "- NHANES: `data/raw/nhanes/P_KIQ_U.XPT` → `KIQ022` (1=yes, 2=no, else dropped).\n"
        "- KNHANES: concatenation of `HN19/20/21_all.sav` → `DN1_dg` (0=no, 1=yes, "
        "8/9/NaN dropped).\n\n"
        "Files produced:\n"
        "- `ckd_self_report_labels_{cohort}.csv` (per-patient label + source provenance)\n"
        "- `predictions/{cohort}_ckd_self_report_lr_{unweighted,weighted}.csv`\n"
        "- `metrics.csv` (AUROC, AUPRC, Brier, F1, sens/spec/PPV/NPV with naive bootstrap CIs)\n"
        "- `transport_results.csv` (NHANES↔KNHANES transport for ckd_self_report)\n"
        "- `lab_vs_self_report_comparison.csv` (Spearman ρ on per-patient probabilities + Jaccard)\n"
        "- `awareness_selection_analysis.csv` (2x2 lab vs self-report by education / income / diabetes)\n\n"
        "Processed parquets are **never** modified; the new label column is computed at runtime.\n"
    )
    (paths["knhanes_self_report"] / "SUMMARY.md").write_text(summary, encoding="utf-8")
    print("  Fix 2 outputs written.", flush=True)
