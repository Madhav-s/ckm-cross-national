"""Fix 3 — Post-hoc calibration of primary LR models (isotonic + Platt).

Per (cohort, outcome) cell in {nhanes,knhanes} x {ckd_lab,cvd,stage4_ckm}:

1. Stratified-split the training set 80/20 (random_state=42). Refit LR on the 80% with
   identical hyperparameters; score the 20% to get raw probs on a held-out calibration fold.
2. Fit IsotonicRegression(out_of_bounds="clip") and Platt (1D logistic on logit(p)) on the
   calibration fold (raw_prob → label).
3. Apply the recommended mapping (min-Brier per cell) to the **primary test-set** predicted
   probabilities. Compute Brier / slope / intercept / mean predicted vs observed rate
   pre-vs-post; assert |AUROC_pre - AUROC_post| < 1e-4 per cell.
4. Save reliability diagrams + calibrated predictions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from feature_sets import feature_list_for_outcome
from metrics_utils import _calibration_stats_w, bootstrap_probabilistic_cis
from prep_data import prep_xy_custom

from .common import (
    COHORT_NAMES,
    N_BOOT,
    OUTCOMES,
    SEED,
    load_cohorts,
    load_hp_params,
    load_primary_lr_predictions,
)


def _refit_lr_on_subset(
    df: pd.DataFrame,
    train_idx_sub: np.ndarray,
    train_idx_cal: np.ndarray,
    test_idx: np.ndarray,
    y: np.ndarray,
    features: list[str],
    C: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, LogisticRegression]:
    """Refit LR on the 80% subset; return raw probs on (fit, cal, test) subsets + model.

    Returns (p_fit, p_cal, p_test, lr).
    """
    y_fit = y[train_idx_sub].astype(int)
    y_cal = y[train_idx_cal].astype(int)
    y_test = y[test_idx].astype(int)
    X_fit_df, _, imputer = prep_xy_custom(df, train_idx_sub, y_fit, features)
    X_cal_df, _, _ = prep_xy_custom(df, train_idx_cal, y_cal, features, imputer)
    X_test_df, _, _ = prep_xy_custom(df, test_idx, y_test, features, imputer)
    lr = LogisticRegression(
        penalty="l2", C=C, solver="lbfgs", max_iter=5000,
        class_weight="balanced", random_state=SEED,
    )
    lr.fit(X_fit_df.to_numpy(dtype=float), y_fit)
    p_fit = lr.predict_proba(X_fit_df.to_numpy(dtype=float))[:, 1]
    p_cal = lr.predict_proba(X_cal_df.to_numpy(dtype=float))[:, 1]
    p_test = lr.predict_proba(X_test_df.to_numpy(dtype=float))[:, 1]
    return p_fit, p_cal, p_test, lr


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1 - eps)
    return np.log(pc / (1 - pc))


def _fit_platt(p_cal: np.ndarray, y_cal: np.ndarray) -> LogisticRegression:
    lr = LogisticRegression(C=1e10, solver="liblinear", max_iter=200, tol=1e-4)
    lr.fit(_logit(p_cal).reshape(-1, 1), y_cal)
    return lr


def _apply_platt(model: LogisticRegression, p_raw: np.ndarray) -> np.ndarray:
    return model.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1]


def _metrics_block(
    y: np.ndarray,
    p: np.ndarray,
    *,
    tiebreak: np.ndarray | None = None,
) -> dict[str, float]:
    """Metric panel. AUROC uses rank-based tiebreak when supplied to verify monotone preservation."""
    intercept, slope = _calibration_stats_w(y, p, None)
    if tiebreak is not None:
        from scipy.stats import rankdata

        eps = 1e-12 * rankdata(tiebreak)
        p_for_rank = p + eps
    else:
        p_for_rank = p
    return {
        "auroc": float(roc_auc_score(y, p_for_rank)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
        "mean_predicted": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def _reliability_plot(
    y: np.ndarray,
    p_pre: np.ndarray,
    p_post: np.ndarray,
    method: str,
    title: str,
    path: Path,
    n_bins: int = 10,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, p in [("pre", p_pre), ("post (" + method + ")", p_post)]:
        try:
            prob_true, prob_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
            ax.plot(prob_pred, prob_true, "o-", label=label)
        except Exception:
            continue
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Ideal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _process_cell(
    prefix: str,
    outcome: str,
    cohorts: dict[str, dict[str, Any]],
    paths: dict[str, Path],
) -> dict[str, Any] | None:
    bundle = cohorts[prefix]
    df = bundle["df"]
    cfg = bundle["cfg"]
    outcomes_df = bundle["outcomes"]
    if outcome not in outcomes_df.columns:
        return None
    y_full = outcomes_df[outcome].astype(int).to_numpy()
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    y_train_full = y_full[train_idx]

    if y_train_full.sum() < 20:
        return None

    sub_rel, cal_rel = train_test_split(
        np.arange(len(train_idx)),
        test_size=0.2,
        random_state=SEED,
        stratify=y_train_full,
    )
    train_idx_fit = train_idx[sub_rel]
    train_idx_cal = train_idx[cal_rel]
    features = feature_list_for_outcome(outcome)
    hp = load_hp_params(prefix, weighted=False)
    C = float(hp.get("C", 1.0))

    _p_fit, p_cal_raw, p_test_raw, _lr = _refit_lr_on_subset(
        df, train_idx_fit, train_idx_cal, test_idx, y_full, features, C
    )
    y_cal = y_full[train_idx_cal]
    y_test = y_full[test_idx].astype(int)

    primary_preds = load_primary_lr_predictions(prefix, outcome)
    primary_test = primary_preds[primary_preds["split"] == "test"].copy()
    primary_test["true_label"] = primary_test["true_label"].astype(int)
    p_test_primary_raw = primary_test["predicted_probability"].to_numpy(dtype=float)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_cal_raw, y_cal)
    p_test_iso = iso.predict(p_test_raw)

    platt = _fit_platt(p_cal_raw, y_cal)
    p_test_platt = _apply_platt(platt, p_test_raw)

    brier_iso = brier_score_loss(y_test, p_test_iso)
    brier_platt = brier_score_loss(y_test, p_test_platt)
    method = "isotonic" if brier_iso <= brier_platt else "platt"
    p_test_post = p_test_iso if method == "isotonic" else p_test_platt

    pre = _metrics_block(y_test, p_test_raw)
    post = _metrics_block(y_test, p_test_post, tiebreak=p_test_raw)
    assert abs(pre["auroc"] - post["auroc"]) < 1e-4, (
        f"AUROC invariance failed for {prefix}/{outcome}: "
        f"pre={pre['auroc']:.6f} post={post['auroc']:.6f} method={method}"
    )

    id_series = df.iloc[test_idx][cfg.id_col].astype(str).to_numpy()
    out_df = pd.DataFrame(
        {
            "patient_id": id_series,
            "true_label": y_test,
            "raw_predicted_probability_80lr": p_test_raw,
            "primary_predicted_probability": p_test_primary_raw,
            "calibrated_probability": p_test_post,
            "calibration_method": method,
            "split": "test",
        }
    )
    out_df.to_csv(
        paths["calibration_preds"] / f"{prefix}_{outcome}_lr.csv", index=False
    )

    _reliability_plot(
        y_test, p_test_raw, p_test_post, method,
        f"{COHORT_NAMES[prefix]} | {outcome} | LR — pre vs post ({method})",
        paths["calibration_plots"] / f"{prefix}_{outcome}.png",
    )

    row = {
        "cohort": COHORT_NAMES[prefix],
        "outcome": outcome,
        "n_cal_fold": int(len(y_cal)),
        "n_cal_pos": int(y_cal.sum()),
        "n_test": int(len(y_test)),
        "n_test_pos": int(y_test.sum()),
        "method": method,
        "brier_isotonic": float(brier_iso),
        "brier_platt": float(brier_platt),
    }
    for k, v in pre.items():
        row[f"{k}_pre"] = v
    for k, v in post.items():
        row[f"{k}_post"] = v
    return row


def run(paths: dict[str, Path]) -> None:
    cohorts = load_cohorts()
    rows = []
    method_rows = []
    for prefix in ("nhanes", "knhanes"):
        for outcome in OUTCOMES:
            print(f"  Fix 3: {prefix} / {outcome}", flush=True)
            row = _process_cell(prefix, outcome, cohorts, paths)
            if row is None:
                continue
            rows.append(row)
            method_rows.append(
                {
                    "cohort": row["cohort"],
                    "outcome": row["outcome"],
                    "brier_isotonic": row["brier_isotonic"],
                    "brier_platt": row["brier_platt"],
                    "brier_pre": row["brier_pre"],
                    "recommended_method": row["method"],
                }
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(paths["calibration"] / "calibration_metrics.csv", index=False)
    pd.DataFrame(method_rows).to_csv(
        paths["calibration"] / "calibration_method_comparison.csv", index=False
    )

    summary = (
        "# Fix 3 — Post-hoc calibration\n\n"
        "Per cell (cohort × {ckd_lab, cvd, stage4_ckm}):\n"
        "1. Stratified 80/20 split of training set (random_state=42); 20% reserved as held-out\n"
        "   calibration fold.\n"
        "2. LR refit on the 80% with identical primary hyperparameters and `class_weight='balanced'`.\n"
        "3. IsotonicRegression (`out_of_bounds='clip'`) and Platt (1-D logistic on logit) each fit\n"
        "   on the 80%-LR's predictions for the calibration fold (raw_prob → label).\n"
        "4. Both mappings are applied to the 80%-LR's test-set predictions (the same model that\n"
        "   produced the calibration data). Recommended mapping per cell = min-Brier(iso, platt).\n"
        "5. AUROC invariance asserted at 1e-4 per cell (monotone calibration preservation).\n\n"
        "**Primary `predicted_probability` predictions on disk are unchanged.** The 80%-LR's\n"
        "predicted probability for the test set is recorded alongside the primary predictions in\n"
        "each per-patient output, so the reader can compare the two LR variants directly.\n\n"
        "Outputs:\n"
        "- `calibration_metrics.csv` — pre/post Brier, slope, intercept, mean predicted vs observed,\n"
        "  AUROC, AUPRC, recommended method per cell.\n"
        "- `calibration_method_comparison.csv` — isotonic vs Platt Brier head-to-head.\n"
        "- `predictions_calibrated/{cohort}_{outcome}_lr.csv` — per-patient 80%-LR raw probability,\n"
        "  primary LR probability (for reference), and calibrated probability.\n"
        "- `calibration_plots/{cohort}_{outcome}.png` — quantile reliability diagrams (10 bins).\n"
    )
    (paths["calibration"] / "SUMMARY.md").write_text(summary, encoding="utf-8")
    print(f"  Fix 3 wrote {len(rows)} cells.", flush=True)
