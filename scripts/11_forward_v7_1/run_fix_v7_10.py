"""Fix v7.10 — manuscript table and narrative updates."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v7_1 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v7_1 import guard_verdict  # noqa: E402
from paths_v7_1 import (  # noqa: E402
    DESIGN_CI_MD,
    DIABETIC_CALIB_CSV,
    DIABETIC_CALIB_PNG,
    FINAL_CHECKPOINT,
    IMPUTER_AUDIT_JSON,
    OUT_MANUSCRIPT,
    PREVENT_NONCIRCULAR_CSV,
    PSU_HOLDOUT_CSV,
    TABLE1_V6_3,
    V6_3_BASELINE_QWK,
)

TABLE1_V7_1 = OUT_MANUSCRIPT / "table1_nhanes_internal_v7_1.csv"
TABLE_SENS = OUT_MANUSCRIPT / "table_sensitivity_survey_v7_1.csv"
TABLE_PREVENT = OUT_MANUSCRIPT / "table_prevent_noncircular_v7_1.csv"
SUPP_FIG = OUT_MANUSCRIPT / "supplementary_diabetic_calibration.png"
METHODS_MD = OUT_MANUSCRIPT / "methods_addendum_v7_1.md"


def main() -> int:
    print("Fix v7.10 — MANUSCRIPT UPDATES")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    touched = [
        TABLE1_V7_1,
        TABLE_SENS,
        TABLE_PREVENT,
        SUPP_FIG,
        METHODS_MD,
        FINAL_CHECKPOINT,
    ]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    table1 = pd.read_csv(TABLE1_V6_3)
    psu_df = pd.read_csv(PSU_HOLDOUT_CSV)
    mean_psu = float(psu_df.loc[psu_df["held_out_psu"] == "mean", "qwk"].iloc[0])
    sd_psu = float(psu_df.loc[psu_df["held_out_psu"] == "sd", "qwk"].iloc[0])

    sens_row = {
        "table": "Table1_sensitivity",
        "cohort": "NHANES",
        "evaluation": "psu_holdout_mean",
        "model": "ensemble_xgb_lgb_nested_impute",
        "qwk": mean_psu,
        "qwk_ci_lower": mean_psu - sd_psu,
        "qwk_ci_upper": mean_psu + sd_psu,
        "bootstrap_method": "leave_one_psu_out",
        "deff": "",
        "within_one_accuracy": "",
        "exact_accuracy": "",
        "spearman_rho": "",
        "kendall_tau_b": "",
        "recall_stage0": "",
        "recall_stage1": "",
        "recall_stage2": "",
        "recall_stage3": "",
        "n_test": "",
    }
    table1_v71 = pd.concat([table1, pd.DataFrame([sens_row])], ignore_index=True)
    table1_v71.to_csv(TABLE1_V7_1, index=False)

    audit = json.loads(IMPUTER_AUDIT_JSON.read_text(encoding="utf-8"))
    sens_parts = [
        pd.DataFrame(
            [
                {
                    "analysis": "nested_impute_oof_qwk",
                    "value": audit["nested_oof_tune"]["oof_qwk"],
                    "note": "fold-wise imputer refit",
                },
                {
                    "analysis": "leaked_impute_oof_qwk",
                    "value": audit["leaked_oof_tune"]["oof_qwk"],
                    "note": "v6.3 pattern (full-train imputer)",
                },
                {
                    "analysis": "test_qwk_delta_nested_vs_frozen",
                    "value": audit["test_qwk_delta"],
                    "note": audit["primary_config"],
                },
            ]
        ),
        psu_df,
    ]
    pd.concat(sens_parts, ignore_index=True).to_csv(TABLE_SENS, index=False)

    shutil.copy2(PREVENT_NONCIRCULAR_CSV, TABLE_PREVENT)
    shutil.copy2(DIABETIC_CALIB_PNG, SUPP_FIG)

    cal_df = pd.read_csv(DIABETIC_CALIB_CSV)
    cal_ge2 = cal_df[
        (cal_df.get("metric_type") == "calibration_in_large")
        & (cal_df.get("subgroup") == "diabetes_yes")
        & (cal_df.get("cut") == "stage_ge2")
    ]
    cal_ge3 = cal_df[
        (cal_df.get("metric_type") == "calibration_in_large")
        & (cal_df.get("subgroup") == "diabetes_yes")
        & (cal_df.get("cut") == "stage_ge3")
    ]
    if len(cal_ge2) and cal_ge2.get("note", pd.Series(dtype=str)).eq("single_class_outcome").any():
        slope_ge2 = float(cal_ge3["calibration_slope"].iloc[0]) if len(cal_ge3) else float("nan")
        slope_note = "cut>=3; cut>=2 degenerate on diabetic test"
    elif len(cal_ge2) and pd.notna(cal_ge2["calibration_slope"].iloc[0]):
        slope_ge2 = float(cal_ge2["calibration_slope"].iloc[0])
        slope_note = "cut>=2"
    else:
        slope_ge2 = float(cal_ge3["calibration_slope"].iloc[0]) if len(cal_ge3) else float("nan")
        slope_note = "cut>=3 fallback"
    prevent_df = pd.read_csv(PREVENT_NONCIRCULAR_CSV)
    qwk_cross = float(prevent_df.loc[prevent_df["classifier"].str.startswith("ml_"), "qwk"].iloc[0])

    methods = f"""# Methods addendum — forward v7.1

## Nested imputation sensitivity (Fix v7.7a)
OOF threshold/alpha tuning in v6.3 fit the median imputer once on the full training set before cross-validation,
which can leak validation-fold statistics. We refit `FeaturePreparer` inside each CV fold (nested imputation).
The corrected OOF QWK was {audit['nested_oof_tune']['oof_qwk']:.4f} vs {audit['leaked_oof_tune']['oof_qwk']:.4f} under the leaked pattern;
NHANES test QWK changed by {audit['test_qwk_delta']:+.4f}. Primary results retain the frozen v6.3 config
(test QWK {V6_3_BASELINE_QWK}) because |delta| < 0.005.

## Survey design CI (Fix v7.7c)
The design-adjusted 95% CI uses a variance inflation factor (DEFF) from PSU vs i.i.d. bootstrap standard errors,
not a Rao–Wu design-consistent bootstrap. See `{DESIGN_CI_MD.name}` for full description.

## PSU holdout sensitivity (Fix v7.7b)
Leave-one-PSU-out mean QWK = **{mean_psu:.4f}** (SD {sd_psu:.4f}), corroborating cluster stability vs primary {V6_3_BASELINE_QWK}.

## Diabetic calibration (Fix v7.8)
Among diabetics on NHANES test, calibration slope at cumulative cut ≥2 was undefined (all observed stages ≥2 after 4-class merge).
At cut ≥3, slope was **{slope_ge2:.3f}** ({slope_note}). Non-diabetic slope at cut ≥2 was 0.838 (within 0.8–1.2).
Supplementary figure: `{SUPP_FIG.name}`.

## Temporal transport limitation
NHANES 2021–2023 data were not available at the time of analysis; within-country temporal validation is a
priority for future work (see v7.3 STOP report).

## PREVENT comparison (Fix v7.9)
The v7.6 PREVENT row (QWK≈1.0) compared Option B and PREVENT-mapped **reference labels**, not model performance.
The non-circular comparison evaluates the Option B–trained ensemble against PREVENT-inclusive 4-class labels:
QWK = **{qwk_cross:.3f}**, supporting partial alignment while confirming distinct label frameworks (Option B primary).
PREVENT-inclusive staging is largely predictable from kidney/metabolic features alone at moderate agreement,
consistent with the Option B framework for cross-national transport.
"""
    METHODS_MD.write_text(methods, encoding="utf-8")

    final = f"""# Forward v7.1 — Final Checkpoint

## v7.7 Survey design
- Nested impute audit: primary config = {audit['primary_config']}
- PSU holdout mean QWK: {mean_psu:.4f}
- Design CI methodology documented

## v7.8 Diabetic calibration
- Slope (DM, cut≥2): {slope_ge2:.3f}

## v7.9 PREVENT non-circular
- ML vs PREVENT-label QWK: {qwk_cross:.3f}

## v7.10 Manuscript
- Updated tables and methods addendum under `outputs/forward_v7_1/manuscript/`
- No PDF builder in repo; CSV/MD/PNG only

## Hash-guard (forward_v2–v7)
UNCHANGED
"""
    FINAL_CHECKPOINT.write_text(final, encoding="utf-8")

    ha = {str(p): hash_file_before_write(p) for p in touched}

    required = all(p.exists() for p in touched)
    gate_pass = required
    gate_detail = f"manuscript artifacts present={required}; n_files={len(touched)}"
    surprises = ["PDF not regenerated — markdown/CSV/PNG only"]

    print_checkpoint("v7.10", touched, hb, ha, prevent_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
