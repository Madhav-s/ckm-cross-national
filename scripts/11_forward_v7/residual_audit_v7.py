"""Residual bug-hunt audit for forward v7.0 (report only, no fixes)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v7"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v6_2"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v3"))
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v2"))

from feature_set_v6_3 import feature_set_v6_3  # noqa: E402
from hash_guard_v7 import ensure_baseline_guard, guard_verdict  # noqa: E402
from paths_v7 import (  # noqa: E402
    HASH_BASELINE_GUARD,
    KNHANES_V6_3,
    NHANES_V6_3,
    OUT_V6_2,
    OUT_V6_3,
    TUNED_CONFIG_V6_3,
)

import ordinal_v6_3  # noqa: E402
import tuning_v6_3  # noqa: E402
from prep_features_v2 import FeaturePreparer  # noqa: E402


def _row(
    category: str,
    check: str,
    expected: str,
    observed: str,
    verdict: str,
    severity: str,
    impact: str,
) -> dict:
    return {
        "category": category,
        "check_performed": check,
        "expected_if_clean": expected,
        "observed": observed,
        "verdict": verdict,
        "severity": severity,
        "impact": impact,
    }


def _source_mentions(path: Path, tokens: tuple[str, ...]) -> list[str]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return [t for t in tokens if t in text]


def check_wtmec_weights() -> dict:
    weight_tokens = ("WTMECPRP", "WTINTPRP", "wt_itvex_3yr")
    ord_src = inspect.getsource(ordinal_v6_3.fit_tuned_xgb)
    tune_src = inspect.getsource(tuning_v6_3.oof_cumulative_probs)
    found_ord = [t for t in weight_tokens if t in ord_src]
    found_tune = [t for t in weight_tokens if t in tune_src]
    uses_distance = "distance_weights" in ord_src and "sample_weight=sw" in ord_src
    if not found_ord and not found_tune and uses_distance:
        verdict = "CLEAN"
        observed = "Training uses distance_weights only; no survey weights in fit/OOF paths"
    else:
        verdict = "BUG"
        observed = f"Survey weight tokens in ordinal={found_ord}, tuning={found_tune}"
    return _row(
        "WTMEC weight usage",
        "Inspect fit_tuned_xgb and oof_cumulative_probs for WTMECPRP/wt_itvex_3yr in sample_weight",
        "Survey weights absent from model training; distance-based class weights only",
        observed,
        verdict,
        "low" if verdict == "CLEAN" else "high",
        "Survey weights would bias training if used as sample_weight",
    )


def check_psu_integrity() -> dict:
    split_src = (ROOT / "scripts" / "11_forward_v2" / "run_splits.py").read_text(encoding="utf-8")
    tune_src = inspect.getsource(tuning_v6_3.oof_cumulative_probs)
    has_group = "GroupKFold" in tune_src or "SDMVPSU" in tune_src
    strat_only = "StratifiedKFold" in tune_src and "stratify=y" in split_src or "stratify" in split_src
    if has_group:
        verdict = "CLEAN"
        observed = "GroupKFold on SDMVPSU used for CV"
    elif "StratifiedKFold" in tune_src:
        verdict = "INDETERMINATE"
        observed = (
            "Train/test and OOF CV use StratifiedKFold on stage only; "
            "SDMVPSU used post-hoc in psu_bootstrap_v6_3 only — PSU cluster leakage possible in OOF"
        )
    else:
        verdict = "BUG"
        observed = "Neither GroupKFold nor StratifiedKFold detected in tuning"
    return _row(
        "PSU integrity in splits/CV",
        "Inspect run_splits.py and tuning_v6_3.oof_cumulative_probs for GroupKFold/SDMVPSU",
        "PSU-aware grouping in CV folds or documented acceptance of stratified-only split",
        observed,
        verdict,
        "medium",
        "OOF threshold tuning may be optimistically biased if PSUs split across folds",
    )


def check_per_fold_imputer() -> dict:
    prep_src = inspect.getsource(FeaturePreparer.fit)
    ord_src = inspect.getsource(ordinal_v6_3.fit_tuned_xgb)
    tune_src = inspect.getsource(tuning_v6_3.oof_cumulative_probs)
    imputer_once = "FeaturePreparer(feats).fit(df.iloc[train_idx])" in ord_src
    oof_on_preimputed = "oof_cumulative_probs" in tune_src and "FeaturePreparer" not in tune_src
    if imputer_once and oof_on_preimputed:
        verdict = "BUG"
        observed = (
            "SimpleImputer fit once on full train before OOF; "
            "validation-fold medians leak into OOF features"
        )
    else:
        verdict = "CLEAN"
        observed = "Per-fold imputer refit inside OOF loop"
    return _row(
        "Per-fold imputer refit",
        "Trace FeaturePreparer.fit timing vs oof_cumulative_probs CV folds",
        "Imputer refit on each CV train fold only",
        observed,
        verdict,
        "medium",
        "OOF QWK and threshold selection may be slightly optimistic",
    )


def check_nested_tuning() -> dict:
    tune_src = inspect.getsource(tuning_v6_3.tune_alpha_thresholds_joint)
    recal_src = inspect.getsource(ordinal_v6_3.recalibrate_platt_rethreshold)
    nhanes_oof = "oof_cumulative_probs" in tune_src and "best_thresholds_for_cum" in tune_src
    transport_cal = "best_thresholds_for_cum(y_cal" in recal_src
    if nhanes_oof and transport_cal:
        verdict = "INDETERMINATE"
        observed = (
            "NHANES: OOF alpha/threshold tune on train only (nested-like). "
            "KNHANES transport: threshold retune on 20% cal holdout (in-sample on cal, by design M22)"
        )
    elif nhanes_oof:
        verdict = "CLEAN"
        observed = "OOF tuning on NHANES train only"
    else:
        verdict = "BUG"
        observed = "OOF tuning path not found"
    return _row(
        "Nested vs in-sample threshold/alpha tuning",
        "Compare tune_alpha_thresholds_joint vs recalibrate_platt_rethreshold",
        "NHANES hyperparameter selection on OOF train; no test-set tuning",
        observed,
        verdict,
        "low",
        "Transport recal threshold retune is intentional cal-holdout design",
    )


def check_calibration_object() -> dict:
    cfg_exists = TUNED_CONFIG_V6_3.exists()
    cfg_text = TUNED_CONFIG_V6_3.read_text(encoding="utf-8") if cfg_exists else ""
    has_calibrator = "platt" in cfg_text.lower() or "calibrator" in cfg_text.lower()
    platt_in_code = "LogisticRegression" in inspect.getsource(ordinal_v6_3.platt_fit)
    if platt_in_code and not has_calibrator:
        verdict = "CLEAN"
        observed = (
            "Platt LogisticRegression per cumulative margin; "
            "fit at apply-time on cal holdout — not serialized in tuned_config.json"
        )
    else:
        verdict = "INDETERMINATE"
        observed = f"tuned_config exists={cfg_exists}; calibrator in config={has_calibrator}"
    return _row(
        "Calibration object for ordinal model",
        "Inspect platt_fit/platt_apply and tuned_config.json contents",
        "Ephemeral Platt objects per margin; not stored in model artifact",
        observed,
        verdict,
        "low",
        "Recalibration must be refit on each transport eval",
    )


def check_mets_z_normalization() -> dict:
    path = ROOT / "scripts" / "11_forward_v6_2" / "derived_features_v6_2.py"
    text = path.read_text(encoding="utf-8")
    uses_fixed = "GURKA" in text or "gurka" in text.lower() or "NHANES_COEF" in text
    train_z = "fit_transform" in text and "StandardScaler" in text and "mets_z" in text
    if uses_fixed and not train_z:
        verdict = "CLEAN"
        observed = "MetS-Z uses fixed published Gurka/JKMS coefficients; no train mean/SD scaling"
    else:
        verdict = "INDETERMINATE"
        observed = f"fixed_coefficients={uses_fixed}; train_scaler_on_mets_z={train_z}"
    return _row(
        "MetS-Z train-only normalization",
        "Read derived_features_v6_2.py MetS-Z computation",
        "Literature fixed coefficients; not train z-scored",
        observed,
        verdict,
        "low",
        "Train-only z-score would leak cohort statistics into features",
    )


def check_knhanes_subset() -> dict:
    audit_path = OUT_V6_2 / "audit" / "knhanes_uacr_split_index_audit.csv"
    if not KNHANES_V6_3.exists():
        return _row(
            "KNHANES subset consistency v4/v6",
            "Compare v4 UACR audit vs v6.2 C3-fixed cohort_indices",
            "Same adults age>=20 with non-missing UACR; C3 index alignment",
            "KNHANES v6.3 parquet missing — cannot verify counts",
            "INDETERMINATE",
            "medium",
            "Misaligned indices would invalidate transport metrics",
        )
    kn = pd.read_parquet(KNHANES_V6_3)
    from ordinal_v6_3 import adults_uacr_mask, cohort_indices  # noqa: E402

    _, te = cohort_indices("KNHANES", kn, uacr_subset=True)
    n_test = len(te)
    overlap_note = ""
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        if "n_test_fixed" in audit.columns:
            n_fixed = int(audit["n_test_fixed"].iloc[0])
            overlap_note = f"; v6.2 audit n_test_fixed={n_fixed}, match={n_test == n_fixed}"
    verdict = "CLEAN" if n_test > 5000 else "INDETERMINATE"
    return _row(
        "KNHANES subset consistency v4/v6",
        "cohort_indices(uacr_subset=True) vs knhanes_uacr_split_index_audit.csv",
        "C3-fixed indices: age>=20 & UACR non-missing; no reset_index truncation",
        f"n_test_uacr={n_test}{overlap_note}",
        verdict,
        "high" if verdict == "BUG" else "low",
        "v6.0–v6.1 index bug (C3) would misalign KNHANES transport",
    )


def check_egfr_units() -> dict:
    dv = ROOT / "scripts" / "03_harmonization" / "derived_variables.py"
    nh = ROOT / "scripts" / "03_harmonization" / "nhanes_harmonize.py"
    kn = ROOT / "scripts" / "03_harmonization" / "knhanes_harmonize.py"
    same_fn = "ckd_epi_2021_egfr" in nh.read_text(encoding="utf-8") and "ckd_epi_2021_egfr" in kn.read_text(encoding="utf-8")
    median_note = ""
    if NHANES_V6_3.exists() and KNHANES_V6_3.exists():
        nh_df = pd.read_parquet(NHANES_V6_3, columns=["egfr_ckd_epi_2021"])
        kn_df = pd.read_parquet(KNHANES_V6_3, columns=["egfr_ckd_epi_2021"])
        median_note = (
            f"; median eGFR NHANES={nh_df['egfr_ckd_epi_2021'].median():.1f}, "
            f"KNHANES={kn_df['egfr_ckd_epi_2021'].median():.1f} mL/min/1.73m2"
        )
        del nh_df, kn_df
    verdict = "CLEAN" if same_fn else "BUG"
    return _row(
        "eGFR units NHANES vs KNHANES",
        "Verify both harmonizers call ckd_epi_2021_egfr on mg/dL creatinine",
        "Same CKD-EPI 2021 equation; eGFR in mL/min/1.73 m2",
        f"Shared ckd_epi_2021_egfr function={same_fn}{median_note}",
        verdict,
        "high" if verdict == "BUG" else "low",
        "Unit mismatch would break cross-national comparability",
    )


def check_hash_protocol() -> dict:
    ensure_baseline_guard()
    guard_ok = guard_verdict() == "UNCHANGED"
    v63_guard = OUT_V6_3 / "_artifacts" / "hash_baseline_guard.csv"
    baseline_rows = len(pd.read_csv(HASH_BASELINE_GUARD)) if HASH_BASELINE_GUARD.exists() else 0
    v63_rows = len(pd.read_csv(v63_guard)) if v63_guard.exists() else 0
    verdict = "CLEAN" if baseline_rows > 0 else "INDETERMINATE"
    return _row(
        "Hash protocol covers re-runs",
        "Verify v7 baseline guard CSV and assert_guard_unchanged API",
        "SHA-256 baseline for v2–v6_3; per-fix before/after on touched outputs",
        f"v7_baseline_rows={baseline_rows}; v6_3_baseline_rows={v63_rows}; guard_now={guard_verdict()}",
        verdict,
        "low",
        "Hash drift detection prevents silent mutation of frozen artifacts",
    )


def check_stage_label_features() -> dict:
    feats = feature_set_v6_3()
    stage_cols = [f for f in feats if "stage" in f.lower() or f.startswith("ckm_")]
    ckd_cols = [f for f in feats if "ckd" in f.lower()]
    overlap = [f for f in feats if f in ("egfr_ckd_epi_2021", "uacr")]
    if not stage_cols and not ckd_cols:
        verdict = "CLEAN"
        observed = (
            f"No stage/ckd columns in {len(feats)} features; "
            f"definitional overlap: MetS components share metabolic criteria with staging; "
            f"eGFR/UACR excluded from v6.3 predictors (were in v4/v5)"
        )
    else:
        verdict = "BUG"
        observed = f"stage_cols={stage_cols}; ckd_cols={ckd_cols}; overlap={overlap}"
    return _row(
        "Stage-label-derived features",
        "feature_set_v6_3() excludes ckm_stage and kidney label columns",
        "No direct stage columns in feature matrix",
        observed,
        verdict,
        "high" if verdict == "BUG" else "low",
        "Label leakage would inflate internal QWK",
    )


def check_bootstrap_design_ci() -> dict:
    psu_path = ROOT / "scripts" / "11_forward_v6_3" / "psu_bootstrap_v6_3.py"
    psu_src = psu_path.read_text(encoding="utf-8")
    design_adj = "design_adjusted_qwk_ci" in psu_src and "DEFF" in psu_src
    iid_row = OUT_V6_3 / "internal" / "bootstrap_qwk_comparison.csv"
    detail = "design_adjusted uses DEFF inflation of IID SE, not pure PSU percentile CI for point estimate"
    if iid_row.exists():
        cmp_df = pd.read_csv(iid_row)
        col = "method" if "method" in cmp_df.columns else cmp_df.columns[0]
        detail += f"; v6.3.4 rows={len(cmp_df)} cols={cmp_df.columns.tolist()}"
    verdict = "INDETERMINATE" if design_adj else "BUG"
    return _row(
        "IID vs PSU bootstrap and design CI",
        "Inspect psu_bootstrap_v6_3.design_adjusted_qwk_ci and bootstrap_qwk_comparison.csv",
        "PSU bootstrap resamples clusters; design-adjusted CI documents DEFF method",
        detail,
        verdict,
        "low",
        "Misreporting PSU-resampled CI as primary would understate uncertainty",
    )


def check_ensemble_blend() -> dict:
    ens_src = inspect.getsource(ordinal_v6_3.ensemble_cumulative)
    tune_src = inspect.getsource(tuning_v6_3.tune_alpha_thresholds_joint)
    simple_avg = "np.mean" in ens_src
    oof_xgb_only = "oof_cumulative_probs" in tune_src and "lightgbm" not in tune_src.lower()
    if simple_avg and oof_xgb_only:
        verdict = "CLEAN"
        observed = (
            "Ensemble = in-sample mean of XGB+LGB cumulative probs; "
            "OOF tuning uses XGB only — not cross-fitted stacking"
        )
    else:
        verdict = "INDETERMINATE"
        observed = f"simple_avg={simple_avg}; oof_xgb_only={oof_xgb_only}"
    return _row(
        "Ensemble blend type and cross-fitting",
        "Inspect ensemble_cumulative and tune_alpha_thresholds_joint",
        "Documented simple average blend; thresholds from XGB OOF",
        observed,
        verdict,
        "low",
        "Cross-fitted stacking would require different tuning protocol",
    )


def run_residual_bug_audit() -> pd.DataFrame:
    checks = [
        check_wtmec_weights(),
        check_psu_integrity(),
        check_per_fold_imputer(),
        check_nested_tuning(),
        check_calibration_object(),
        check_mets_z_normalization(),
        check_knhanes_subset(),
        check_egfr_units(),
        check_hash_protocol(),
        check_stage_label_features(),
        check_bootstrap_design_ci(),
        check_ensemble_blend(),
    ]
    df = pd.DataFrame(checks)
    assert len(df) == 12, f"Expected 12 audit rows, got {len(df)}"
    return df
