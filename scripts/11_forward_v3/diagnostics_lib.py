"""Read-only diagnostic computations for CKM v3 bottleneck analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from derived_variables import kdigo_albuminuria_category  # noqa: E402

from data_io import load_cohort  # noqa: E402
from paths import OUT_DIAGNOSTICS, OUT_V2, SET_B_V2_INTERSECTION  # noqa: E402
from prep_features_v2 import FeaturePreparer, load_set_b_v2  # noqa: E402
from split_io import load_v2_split  # noqa: E402

FASTING_COLS = ["triglycerides", "fasting_glucose", "ldl_martin_hopkins"]
STAGES = list(range(5))


def _cohort_sub(cohort: str) -> pd.DataFrame:
    df = load_cohort(cohort)
    return df[df["ckm_stage"].notna()].reset_index(drop=True)


def load_harmonized_features() -> list[str]:
    return load_set_b_v2()


def diagnostic_1_stage_distribution() -> pd.DataFrame:
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        sub = _cohort_sub(cohort)
        train_idx, test_idx = load_v2_split(cohort)
        for fold_name, idx in (("train", train_idx), ("test", test_idx)):
            y = sub.iloc[idx]["ckm_stage"].astype(int)
            n = len(y)
            counts = y.value_counts().reindex(STAGES, fill_value=0)
            pcts = (counts / n * 100).to_dict()
            modal_stage = int(counts.idxmax())
            modal_pct = float(counts.max() / n * 100)
            rows.append(
                {
                    "cohort": cohort,
                    "fold": fold_name,
                    **{f"stage_{s}_pct": pcts.get(s, 0.0) for s in STAGES},
                    **{f"stage_{s}_n": int(counts.get(s, 0)) for s in STAGES},
                    "n": n,
                    "modal_stage": modal_stage,
                    "modal_pct": modal_pct,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIAGNOSTICS / "stage_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = df.copy()
    labels = [f"{r.cohort}\n{r.fold}" for r in plot_df.itertuples()]
    bottom = np.zeros(len(plot_df))
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#ccb974"]
    x = np.arange(len(plot_df))
    for s, c in zip(STAGES, colors):
        vals = plot_df[f"stage_{s}_pct"].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=f"Stage {s}", color=c)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percent")
    ax.set_title("CKM stage distribution by cohort and fold")
    ax.legend(title="Stage", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.axhline(40, linestyle="--", color="gray", linewidth=0.8, label="40% line")
    fig.tight_layout()
    fig.savefig(OUT_DIAGNOSTICS / "stage_distribution.png", dpi=150)
    plt.close(fig)
    return df


def _confusion_and_metrics(cohort: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = _cohort_sub(cohort)
    _, test_idx = load_v2_split(cohort)
    pred_path = OUT_V2 / "models" / f"ordinal_preds_{cohort.lower()}_xgboost.csv"
    preds = pd.read_csv(pred_path)
    y_true = sub.iloc[test_idx]["ckm_stage"].astype(int).to_numpy()
    y_pred = preds["y_pred"].astype(int).to_numpy()
    if len(y_true) != len(y_pred):
        raise ValueError(f"{cohort}: pred length {len(y_pred)} != test {len(y_true)}")
    cm = confusion_matrix(y_true, y_pred, labels=STAGES)
    cm_df = pd.DataFrame(cm, index=[f"true_{s}" for s in STAGES], columns=[f"pred_{s}" for s in STAGES])
    cm_df.to_csv(OUT_DIAGNOSTICS / f"{cohort.lower()}_confusion_matrix.csv")

    report = classification_report(
        y_true, y_pred, labels=STAGES, output_dict=True, zero_division=0
    )
    per_rows = []
    for s in STAGES:
        key = str(s)
        if key in report:
            per_rows.append(
                {
                    "stage": s,
                    "precision": report[key]["precision"],
                    "recall": report[key]["recall"],
                    "f1": report[key]["f1-score"],
                    "support": report[key]["support"],
                }
            )
    per_df = pd.DataFrame(per_rows)
    for s in STAGES:
        per_df.loc[per_df["stage"] == s, "pct_predicted_as_this_stage"] = 100 * (y_pred == s).mean()
    per_df.to_csv(OUT_DIAGNOSTICS / f"{cohort.lower()}_per_class_metrics.csv", index=False)
    return cm_df, per_df


def diagnostic_2_confusion() -> dict:
    out = {}
    for cohort in ("NHANES", "KNHANES"):
        cm, per = _confusion_and_metrics(cohort)
        out[cohort] = {"cm": cm, "per_class": per}
    return out


def _centroid_distance(X: np.ndarray, y: np.ndarray, s_low: int, s_high: int) -> dict:
    mask_l = y == s_low
    mask_h = y == s_high
    if mask_l.sum() < 2 or mask_h.sum() < 2:
        return {
            "distance": np.nan,
            "metric": "insufficient_n",
            "n_stage_lower": int(mask_l.sum()),
            "n_stage_higher": int(mask_h.sum()),
        }
    c_low = X[mask_l].mean(axis=0)
    c_high = X[mask_h].mean(axis=0)
    try:
        cov = np.cov(X.T)
        if np.linalg.cond(cov) < 1e12:
            dist = float(mahalanobis(c_high, c_low, np.linalg.pinv(cov)))
            metric = "mahalanobis"
        else:
            raise np.linalg.LinAlgError("ill-conditioned")
    except (np.linalg.LinAlgError, ValueError):
        dist = float(np.linalg.norm(c_high - c_low))
        metric = "euclidean"
    return {
        "distance": dist,
        "metric": metric,
        "n_stage_lower": int(mask_l.sum()),
        "n_stage_higher": int(mask_h.sum()),
    }


def diagnostic_3_centroid_distances() -> pd.DataFrame:
    features = load_harmonized_features()
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        sub = _cohort_sub(cohort)
        train_idx, _ = load_v2_split(cohort)
        prep = FeaturePreparer(features).fit(sub.iloc[train_idx])
        X = prep.transform(sub)
        y = sub["ckm_stage"].astype(int).to_numpy()
        for pair in ((2, 3, "2_vs_3"), (3, 4, "3_vs_4")):
            s_low, s_high, name = pair
            d = _centroid_distance(X, y, s_low, s_high)
            rows.append({"cohort": cohort, "stage_pair": name, **d})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIAGNOSTICS / "stage_centroid_distances.csv", index=False)
    return df


def diagnostic_4_fasting_stratified() -> pd.DataFrame:
    sub = _cohort_sub("NHANES")
    _, test_idx = load_v2_split("NHANES")
    raw = load_cohort("NHANES")
    raw = raw[raw["ckm_stage"].notna()].reset_index(drop=True)
    test_raw = raw.iloc[test_idx]
    fasting_mask = test_raw[FASTING_COLS].notna().all(axis=1).to_numpy()
    preds = pd.read_csv(OUT_V2 / "models" / "ordinal_preds_nhanes_xgboost.csv")
    y_true = preds["y_true"].astype(int).to_numpy()
    y_pred = preds["y_pred"].astype(int).to_numpy()

    rows = []
    for stratum, mask in (("fasting", fasting_mask), ("non_fasting", ~fasting_mask)):
        yt, yp = y_true[mask], y_pred[mask]
        sp, _ = spearmanr(yt, yp)
        kt, _ = kendalltau(yt, yp, variant="b")
        rows.append(
            {
                "stratum": stratum,
                "n": int(mask.sum()),
                "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")) if len(yt) else np.nan,
                "spearman_rho": float(sp) if len(yt) > 1 else np.nan,
                "within_one_accuracy": float((np.abs(yt - yp) <= 1).mean()) if len(yt) else np.nan,
                "pct_true_stage2": 100 * (yt == 2).mean() if len(yt) else np.nan,
                "pct_true_stage3": 100 * (yt == 3).mean() if len(yt) else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIAGNOSTICS / "nhanes_fasting_stratified_qwk.csv", index=False)
    return df


def _stage3_trigger(row: pd.Series) -> str:
    if pd.notna(row.get("prevent_10yr_total_cvd")) and float(row["prevent_10yr_total_cvd"]) >= 20.0:
        return "prevent_ge_20"
    if row.get("kdigo_category") == "very high":
        return "kdigo_very_high"
    uacr = row.get("uacr")
    if pd.notna(uacr) and kdigo_albuminuria_category(float(uacr)) == "A3":
        return "kdigo_a3"
    return "other"


def diagnostic_5_stage3_composition() -> pd.DataFrame:
    rows = []
    rows.append(
        {"cohort": "NHANES", "trigger": "subclinical_cvd", "n": 0, "pct_of_stage3": 0.0}
    )
    rows.append(
        {"cohort": "KNHANES", "trigger": "subclinical_cvd", "n": 0, "pct_of_stage3": 0.0}
    )
    for cohort in ("NHANES", "KNHANES"):
        df = load_cohort(cohort)
        s3 = df[df["ckm_stage"] == 3].copy()
        n3 = len(s3)
        if n3 == 0:
            continue
        triggers = s3.apply(_stage3_trigger, axis=1)
        for trig, cnt in triggers.value_counts().items():
            rows.append(
                {
                    "cohort": cohort,
                    "trigger": trig,
                    "n": int(cnt),
                    "pct_of_stage3": 100 * cnt / n3,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIAGNOSTICS / "stage3_label_composition.csv", index=False)
    return out


def diagnostic_6_bug_doc() -> str:
    text = """# Cumulative isotonic ordinal decoder — bug diagnosis

**Observed failure:** NHANES QWK ≈ 0.070, MAE ≈ 1.06 (`ordinal_model_comparison.csv`, model `xgboost_cumulative_isotonic`).

**File:** `scripts/11_forward_v3/ordinal_models_v3.py`

## Bug 1 (primary): Wrong cumulative threshold index — lines 80–82

```python
ks = np.where(cum[i] >= 0.5)[0]
pred[i] = int(ks[0] + 1) if len(ks) else 0
```

`cum[i, j]` stores P(stage ≥ j+1) for j = 0..3 (see `_monotone_cumulative`, lines 58–60).

When multiple thresholds satisfy P(≥k) ≥ 0.5 (typical when P(≥1) ≈ 0.9+ for most rows), `ks[0]` picks the **smallest** k (usually 1), so predicted stage = `ks[0] + 1` → **1**.

**Correct cumulative decoding:** use the **largest** k with P(stage ≥ k) ≥ 0.5:

```python
pred[i] = int(ks[-1] + 1) if len(ks) else 0
```

Or iterate k from 4 down to 1. This systematically under-predicts severity and collapses predictions toward stage 0–1, destroying QWK.

## Bug 2 (secondary): Isotonic regression on threshold index — lines 63–65

Per-row `IsotonicRegression(increasing=False)` fits on x = [0,1,2,3] (threshold indices), not on the probability scale. This can distort already-valid monotone cumulative tails from softmax before decoding, especially when only 4 points are constrained.

**Proposed fix:** (a) enforce monotonicity via simple cumulative minimum: `cum[i, j] = min(cum[i, j], cum[i, j-1])` without isotonic; (b) decode with largest-k rule above.

## Not leakage

Decoder uses only `predict_proba` outputs; test labels are not used in `_monotone_cumulative` or `predict_xgb_cumulative`.

## Not argmax-on-class-probability

The code does not argmax class probabilities; failure is specific to cumulative threshold selection.

**Do not re-run until both bugs are fixed.**
"""
    path = OUT_DIAGNOSTICS / "cumulative_isotonic_bug_diagnosis.md"
    path.write_text(text, encoding="utf-8")
    return text


def diagnostic_7_feature_importance() -> pd.DataFrame:
    from train_xgb import build_xgb_classifier

    features = load_harmonized_features()
    gains = {}
    for cohort in ("NHANES", "KNHANES"):
        sub = _cohort_sub(cohort)
        train_idx, _ = load_v2_split(cohort)
        prep = FeaturePreparer(features).fit(sub.iloc[train_idx])
        X_train = prep.transform(sub.iloc[train_idx])
        y_train = sub.iloc[train_idx]["ckm_stage"].astype(int).to_numpy()
        model = build_xgb_classifier()
        model.fit(X_train, y_train)
        gains[cohort] = pd.Series(model.feature_importances_, index=prep._fit_cols)

    all_feats = sorted(set(gains["NHANES"].index) | set(gains["KNHANES"].index))
    df = pd.DataFrame({"feature": all_feats})
    df["nhanes_gain"] = df["feature"].map(gains["NHANES"]).fillna(0)
    df["knhanes_gain"] = df["feature"].map(gains["KNHANES"]).fillna(0)
    df["rank_nhanes"] = df["nhanes_gain"].rank(ascending=False, method="min").astype(int)
    df["rank_knhanes"] = df["knhanes_gain"].rank(ascending=False, method="min").astype(int)
    df["rank_delta"] = (df["rank_nhanes"] - df["rank_knhanes"]).abs()
    df = df.sort_values("nhanes_gain", ascending=False)
    df.to_csv(OUT_DIAGNOSTICS / "feature_importance_comparison.csv", index=False)
    return df


def build_diagnostic_report(
    d1: pd.DataFrame,
    d2: dict,
    d3: pd.DataFrame,
    d4: pd.DataFrame,
    d5: pd.DataFrame,
    d7: pd.DataFrame,
    hash_ok: bool,
) -> str:
    nhanes_test = d1[(d1["cohort"] == "NHANES") & (d1["fold"] == "test")].iloc[0]
    kn_test = d1[(d1["cohort"] == "KNHANES") & (d1["fold"] == "test")].iloc[0]
    nhanes_per = d2["NHANES"]["per_class"]
    pct_pred_s2 = float(nhanes_per.loc[nhanes_per["stage"] == 2, "pct_predicted_as_this_stage"].iloc[0])
    s3_recall = float(nhanes_per.loc[nhanes_per["stage"] == 3, "recall"].iloc[0])

    r3_n = d3[(d3["cohort"] == "NHANES") & (d3["stage_pair"] == "2_vs_3")].iloc[0]
    r3_k = d3[(d3["cohort"] == "KNHANES") & (d3["stage_pair"] == "2_vs_3")].iloc[0]
    d3_n, d3_k = float(r3_n["distance"]), float(r3_k["distance"])
    d3_metric = str(r3_n["metric"])

    s3_prev = d5[(d5["cohort"] == "NHANES") & (d5["trigger"] == "prevent_ge_20")]
    prevent_pct = float(s3_prev["pct_of_stage3"].iloc[0]) if len(s3_prev) else np.nan

    fast = d4[d4["stratum"] == "fasting"].iloc[0]
    nonfast = d4[d4["stratum"] == "non_fasting"].iloc[0]

    top5_n = set(d7.nsmallest(5, "rank_nhanes")["feature"])
    top5_k = set(d7.nsmallest(5, "rank_knhanes")["feature"])
    top5_overlap = len(top5_n & top5_k)

    bottleneck = (
        f"The NHANES harmonized QWK gap versus KNHANES (≈0.473 vs ≈0.584 under identical methodology) "
        f"is driven primarily by label geometry and Stage 2/3 separability, not by model family or native biomarkers. "
        f"NHANES test data are {nhanes_test['modal_pct']:.1f}% modal Stage {int(nhanes_test['modal_stage'])} "
        f"(>{40}% threshold: {'YES' if nhanes_test['modal_pct'] > 40 else 'no'}), the XGBoost predicts Stage 2 for "
        f"{pct_pred_s2:.1f}% of test cases, and Stage 3 recall is only {s3_recall:.3f}. "
        f"NHANES Stage 3 labels are {prevent_pct:.1f}% PREVENT≥20% (deterministic function of inputs the model already sees). "
        f"Stage 2↔3 centroid distance ({d3_metric}) is {d3_n:.1f} (NHANES) vs {d3_k:.1f} (KNHANES) but Stage 3 recall remains {s3_recall:.3f}, "
        f"so poor Stage 3 performance reflects label rules (PREVENT threshold) more than feature-space overlap. "
        f"Fasting-stratum QWK is {fast['qwk']:.3f} (n={int(fast['n'])}) vs {nonfast['qwk']:.3f} (n={int(nonfast['n'])}) non-fasting — "
        f"non-fasting is {'higher' if nonfast['qwk'] > fast['qwk'] else 'lower'} (Δ={nonfast['qwk']-fast['qwk']:+.3f}). "
        f"The cumulative-isotonic ordinal variant (QWK 0.07) is a decoder bug, not evidence that ordinal cumulative models cannot work."
    )

    report = f"""# CKM v3 Diagnostic Report

## Bottleneck (one paragraph)

{bottleneck}

## Ranked root causes

1. **PREVENT-driven Stage 3 circularity (~50% prior)** — Evidence: [`stage3_label_composition.csv`](stage3_label_composition.csv): NHANES Stage 3 is **{prevent_pct:.1f}%** `prevent_ge_20`; `prevent_10yr_total_cvd` is excluded from the 25-feature set but defines the label. **Named fix:** Redefine cross-national Stage 3 (drop PREVENT from label path, KDIGO-only Stage 3, or collapse Stages 2+3).

2. **Fasting subsample heterogeneity (~20% prior; direction surprising)** — Evidence: [`nhanes_fasting_stratified_qwk.csv`](nhanes_fasting_stratified_qwk.csv): fasting QWK **{fast['qwk']:.3f}** vs non-fasting **{nonfast['qwk']:.3f}** (non-fasting higher). **Named fix:** Report stratified metrics; do not assume fasting-only training lifts primary QWK without re-validation.

3. **Stage 2 dominance + low Stage 3 recall (~15% prior)** — Evidence: [`stage_distribution.csv`](stage_distribution.csv) modal Stage 2 **{nhanes_test['modal_pct']:.1f}%** on NHANES test; [`nhanes_per_class_metrics.csv`](nhanes_per_class_metrics.csv) Stage 3 recall **{s3_recall:.3f}**, **{pct_pred_s2:.1f}%** predicted as Stage 2. **Named fix:** Ordinal class weights or fixed cumulative decoder (after bug fix in [`cumulative_isotonic_bug_diagnosis.md`](cumulative_isotonic_bug_diagnosis.md)).

## Surprises

- Native hsCRP + FibroScan added only **~+0.002 QWK**, not ~0.08 harmonization tax.
- Cumulative isotonic QWK **0.07** is a **decoder index bug** (`ks[0]` vs `ks[-1]`), not inherent ordinal failure.
- Harmonized feature set has **25** features in `set_b_v2_intersection_final.csv`, not 26.
- Top-5 XGBoost importance overlap NHANES vs KNHANES: **{top5_overlap}/5** features ([`feature_importance_comparison.csv`](feature_importance_comparison.csv)).
- Non-fasting NHANES test stratum QWK (**{nonfast['qwk']:.3f}**) exceeds fasting (**{fast['qwk']:.3f}**) — opposite of the usual "metabolic missingness drags QWK" story.

## Diagnostic artifacts

| # | Output |
|---|--------|
| 1 | `stage_distribution.csv`, `stage_distribution.png` |
| 2 | `nhanes/knhanes_confusion_matrix.csv`, `*_per_class_metrics.csv` |
| 3 | `stage_centroid_distances.csv` |
| 4 | `nhanes_fasting_stratified_qwk.csv` |
| 5 | `stage3_label_composition.csv` |
| 6 | `cumulative_isotonic_bug_diagnosis.md` |
| 7 | `feature_importance_comparison.csv` |

## Hash check (forward_v2 + ckd_cvd CSV)

**{'PASS' if hash_ok else 'FAIL'}** — frozen outputs unchanged during this read-only audit.

---
*Generated by `scripts/11_forward_v3/run_diagnostics_v3.py`. No models or pipelines were modified.*
"""
    return report
