"""Stage 2 / Stage 4 / sensitivity diagnostics for KNHANES and NHANES.

Produces (in outputs/staging_diagnostics/):

    stage2_breakdown_knhanes.csv
    stage2_breakdown_nhanes.csv
    hypertension_threshold_sensitivity_knhanes.csv
    hypertension_threshold_sensitivity_nhanes.csv
    triglyceride_threshold_sensitivity_knhanes.csv
    triglyceride_threshold_sensitivity_nhanes.csv
    stage4_breakdown_knhanes.csv  (refreshed; condition contributions to Stage 4)
    knhanes_stage4_variable_audit.md

These diagnostics do NOT modify the canonical processed datasets or the
primary CKM stage assignment in the parquet/csv outputs. They re-classify in
memory only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

from derived_variables import (  # noqa: E402
    kdigo_albuminuria_category,
    kdigo_category,
)

OUT_DIAG = ROOT / "outputs" / "staging_diagnostics"
OUT_DIAG.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Reference benchmarks
# ---------------------------------------------------------------------------

PARK_2025_KNHANES = {0: 13.4, 1: 21.0, 2: 43.4, 3: 13.6, 4: 2.8}
AGGARWAL_NHANES = {0: 13.0, 1: 21.0, 2: 53.0, 3: 5.0, 4: 8.0}


# ---------------------------------------------------------------------------
# Vectorized CKM staging used only for diagnostics (sensitivity rule swaps)
# ---------------------------------------------------------------------------

def _hypertension_flag(df: pd.DataFrame, threshold: str) -> pd.Series:
    """SBP/DBP/meds/self-report hypertension flag.

    threshold:
        "aha_ckm"     -> SBP >= 130 OR DBP >= 80 OR meds OR self-report
        "jnc7"        -> SBP >= 140 OR DBP >= 90 OR meds OR self-report
    """
    if threshold == "aha_ckm":
        bp_flag = (df["sbp_mean"] >= 130) | (df["dbp_mean"] >= 80)
    elif threshold == "jnc7":
        bp_flag = (df["sbp_mean"] >= 140) | (df["dbp_mean"] >= 90)
    else:
        raise ValueError(threshold)
    bp_flag = bp_flag.fillna(False)
    meds = df["on_antihypertensive"].fillna(0).astype(bool)
    self_report = df.get("self_reported_htn")
    if self_report is None:
        self_report = pd.Series(False, index=df.index)
    self_report = self_report.fillna(0).astype(bool)
    return bp_flag | meds | self_report


def _diabetes_flag(df: pd.DataFrame) -> pd.Series:
    hba1c_dm = (df["hba1c"] >= 6.5).fillna(False)
    fg_dm = (df["fasting_glucose"] >= 126).fillna(False)
    meds = df["on_glucose_lowering"].fillna(0).astype(bool)
    self_dm = df["has_diabetes"].fillna(0).astype(bool)
    return hba1c_dm | fg_dm | meds | self_dm


def _kdigo_for(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [kdigo_category(e, u) for e, u in zip(df["egfr_ckd_epi_2021"], df["uacr"])],
        index=df.index,
    )


def _metabolic_syndrome_flag(df: pd.DataFrame) -> pd.Series:
    """NCEP-ATP III metabolic syndrome: >=3 of 5 criteria.

    Asian-specific waist cutoffs are used for participants with is_asian == 1.
    """
    is_asian = df["is_asian"].fillna(0).astype(bool)
    sex = df["sex"]
    waist = df["waist"]
    waist_threshold = np.where(
        is_asian,
        np.where(sex == 0, 80.0, 90.0),
        np.where(sex == 0, 88.0, 102.0),
    )

    abdominal = (waist >= pd.Series(waist_threshold, index=df.index)).fillna(False)
    tg_hi = (df["triglycerides"] >= 150).fillna(False)
    hdl_low = (
        ((sex == 0) & (df["hdl"] < 50)) | ((sex == 1) & (df["hdl"] < 40))
    ).fillna(False)
    bp = (
        (df["sbp_mean"] >= 130) | (df["dbp_mean"] >= 85)
    ).fillna(False) | df["on_antihypertensive"].fillna(0).astype(bool)
    glu = (df["fasting_glucose"] >= 100).fillna(False) | df["on_glucose_lowering"].fillna(0).astype(bool)
    n_criteria = (
        abdominal.astype(int)
        + tg_hi.astype(int)
        + hdl_low.astype(int)
        + bp.astype(int)
        + glu.astype(int)
    )
    return n_criteria >= 3


def _stage4_flag(df: pd.DataFrame) -> pd.Series:
    cols = ["self_reported_mi", "self_reported_angina", "self_reported_stroke",
            "self_reported_chd", "self_reported_hf"]
    flag = pd.Series(False, index=df.index)
    for c in cols:
        if c in df.columns:
            flag = flag | df[c].fillna(0).astype(bool)
    return flag


def _stage3_flag(df: pd.DataFrame, kdigo: pd.Series) -> pd.Series:
    prevent_hi = (df["prevent_10yr_total_cvd"] >= 20).fillna(False)
    very_high = kdigo == "very high"
    a3 = pd.Series(
        [kdigo_albuminuria_category(u) == "A3" for u in df["uacr"]],
        index=df.index,
    )
    return prevent_hi | very_high | a3


def restage(df: pd.DataFrame, *, hypertension_threshold: str = "aha_ckm",
            tg_threshold: float = 135.0) -> pd.Series:
    """Re-derive CKM stage with configurable Stage 2 thresholds."""
    is_asian = df["is_asian"].fillna(0).astype(bool)
    sex = df["sex"]
    bmi = df["bmi"]
    waist = df["waist"]

    bmi_th = np.where(is_asian, 23.0, 25.0)
    waist_th = np.where(
        is_asian,
        np.where(sex == 0, 80.0, 90.0),
        np.where(sex == 0, 88.0, 102.0),
    )
    excess_adiposity = (
        (bmi >= pd.Series(bmi_th, index=df.index)).fillna(False)
        | (waist >= pd.Series(waist_th, index=df.index)).fillna(False)
    )
    prediabetes = (
        ((df["hba1c"].between(5.7, 6.4))).fillna(False)
        | ((df["fasting_glucose"].between(100, 125))).fillna(False)
    )

    kdigo = _kdigo_for(df)
    stage4 = _stage4_flag(df)
    stage3 = _stage3_flag(df, kdigo) & ~stage4

    htn = _hypertension_flag(df, hypertension_threshold)
    dm = _diabetes_flag(df)
    hypertg = (df["triglycerides"] >= tg_threshold).fillna(False)
    mod_high_ckd = kdigo.isin(["moderate", "high"])
    stage2 = (htn | dm | hypertg | mod_high_ckd) & ~stage3 & ~stage4

    stage1 = (excess_adiposity | prediabetes) & ~stage2 & ~stage3 & ~stage4
    stage = pd.Series(0, index=df.index, dtype="Int64")
    stage[stage1] = 1
    stage[stage2] = 2
    stage[stage3] = 3
    stage[stage4] = 4
    return stage


# ---------------------------------------------------------------------------
# Stage 2 breakdown (item 1a)
# ---------------------------------------------------------------------------

def stage2_breakdown(df: pd.DataFrame, dataset_label: str) -> pd.DataFrame:
    kdigo = _kdigo_for(df)
    stage4 = _stage4_flag(df)
    stage3 = _stage3_flag(df, kdigo) & ~stage4

    htn = _hypertension_flag(df, "aha_ckm")
    dm = _diabetes_flag(df)
    hypertg = (df["triglycerides"] >= 135).fillna(False)
    mod_high_ckd = kdigo.isin(["moderate", "high"])
    msyn = _metabolic_syndrome_flag(df)

    in_stage2 = df["ckm_stage"] == 2
    denom = int(in_stage2.sum())
    rows = [
        ("hypertension_AHA_CKM_SBP130_DBP80_or_meds", htn),
        ("hypertriglyceridemia_TG_ge_135", hypertg),
        ("metabolic_syndrome_NCEP_ATP_III", msyn),
        ("diabetes_HbA1c_FG_meds_or_self", dm),
        ("moderate_or_high_KDIGO_CKD", mod_high_ckd),
    ]
    out = []
    for label, flag in rows:
        n = int((in_stage2 & flag).sum())
        out.append(
            {
                "dataset": dataset_label,
                "stage2_criterion": label,
                "n_with_criterion_among_stage2": n,
                "pct_of_stage2": round(100.0 * n / denom, 2) if denom else np.nan,
                "denominator_stage2_n": denom,
            }
        )
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Sensitivity reclassifications (items 1b, 1c)
# ---------------------------------------------------------------------------

def threshold_sensitivity(df: pd.DataFrame, *, dataset_label: str, kind: str,
                          benchmark: dict) -> pd.DataFrame:
    rules: list[tuple[str, dict]]
    if kind == "hypertension":
        rules = [
            ("primary_AHA_CKM_SBP130_DBP80", dict(hypertension_threshold="aha_ckm")),
            ("sensitivity_JNC7_SBP140_DBP90", dict(hypertension_threshold="jnc7")),
        ]
    elif kind == "triglyceride":
        rules = [
            ("primary_AHA_CKM_TG_ge_135", dict(tg_threshold=135.0)),
            ("sensitivity_NCEP_TG_ge_150", dict(tg_threshold=150.0)),
        ]
    else:
        raise ValueError(kind)

    n = len(df)
    rows = []
    for rule_name, kwargs in rules:
        stages = restage(df, **kwargs)
        counts = stages.value_counts(dropna=False).to_dict()
        for stage in range(5):
            c = int(counts.get(stage, 0))
            pct = round(100.0 * c / n, 2) if n else np.nan
            rows.append(
                {
                    "dataset": dataset_label,
                    "rule": rule_name,
                    "stage": stage,
                    "n": c,
                    "pct": pct,
                    "benchmark_pct": benchmark[stage],
                    "delta_pp_vs_benchmark": round(pct - benchmark[stage], 2),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stage 4 condition breakdown (item 2a)
# ---------------------------------------------------------------------------

def stage4_breakdown(df: pd.DataFrame, dataset_label: str) -> pd.DataFrame:
    stage4 = df[df["ckm_stage"] == 4]
    denom = len(stage4)
    mapping = {
        "self_reported_mi": "MI",
        "self_reported_angina": "angina",
        "self_reported_stroke": "stroke",
        "self_reported_chd": "CHD",
        "self_reported_hf": "heart_failure",
    }
    rows = []
    for col, label in mapping.items():
        if col not in stage4.columns:
            n = 0
            available = False
        else:
            n = int((stage4[col] == 1).sum())
            available = True
        rows.append(
            {
                "dataset": dataset_label,
                "condition": label,
                "source_column": col,
                "n_yes_among_stage4": n,
                "pct_of_stage4": round(100.0 * n / denom, 2) if denom else np.nan,
                "denominator_stage4_n": denom,
                "available_in_dataset": available,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Variable audit (item 2b)
# ---------------------------------------------------------------------------

KNHANES_STAGE4_AUDIT = """# KNHANES VIII Stage 4 variable audit

This document records the exact KNHANES VIII variable identifiers, original
Korean labels (as captured from the SPSS metadata of HN19/HN20/HN21_all.sav),
and the response codes used to map a "yes" Stage 4 condition.

| Harmonized column | KNHANES variable | Korean label (verbatim from SPSS metadata) | English working translation | Yes code (mapped to 1) | No code (mapped to 0) | Codes mapped to NaN |
| --- | --- | --- | --- | --- | --- | --- |
| `self_reported_mi` | `DI5_dg` | 심근경색증 의사진단 여부 | "Have you ever been diagnosed by a doctor with myocardial infarction?" | `1` (yes, doctor-diagnosed) | `0` (no) | `8` inapplicable / `9` unknown / blank |
| `self_reported_angina` | `DI6_dg` | 협심증 의사진단 여부 | "Have you ever been diagnosed by a doctor with angina pectoris?" | `1` (yes, doctor-diagnosed) | `0` (no) | `8` inapplicable / `9` unknown / blank |
| `self_reported_stroke` | `DI3_dg` | 뇌졸중 의사진단 여부 | "Have you ever been diagnosed by a doctor with stroke (cerebrovascular accident)?" | `1` (yes, doctor-diagnosed) | `0` (no) | `8` inapplicable / `9` unknown / blank |
| `self_reported_chd` | (none) | -- | KNHANES VIII has no separate self-reported coronary heart disease item; `DI4_dg` is an MI/angina composite that we did not import. | -- | -- | -- |
| `self_reported_hf` | (none) | -- | KNHANES VIII has no self-reported heart-failure diagnosis item. | -- | -- | -- |

## Interpretation

All three available KNHANES Stage 4 items use the "physician-diagnosed"
gateway (`의사진단 여부`), which is the conservative wording. They do not
ask about chest pain symptoms in general, so the Stage 4 over-count
relative to Park et al. 2025 (5.0% vs 2.8%) is unlikely to be driven by
question wording.

Plausible alternative explanations to discuss with the Korean co-investigator:

1. Park et al. may operationalize Stage 4 using validated event ascertainment
   (e.g., NHIS hospitalization or claims data linkage) rather than KNHANES
   self-report, which is known to overestimate prevalence.
2. Park et al. may restrict Stage 4 to MI + stroke only and treat angina as
   Stage 3-equivalent, which would shift roughly one-third of our Stage 4 cases
   down.
3. The 9-code ("unknown") response is mapped to NaN here; Park et al. may
   treat 9 as "no", which would reduce the Stage 4 denominator slightly.

No primary-implementation change is made pending investigator guidance.
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _attach_self_report_htn_nhanes(nhanes: pd.DataFrame) -> pd.DataFrame:
    """Pull BPQ020 (self-reported HTN diagnosis) into the processed NHANES frame.

    Reads raw P_BPQ to recover BPQ020, then maps to a 0/1 self-report flag.
    """
    import pyreadstat
    bpq, _ = pyreadstat.read_xport(str(ROOT / "data" / "raw" / "nhanes" / "P_BPQ.XPT"))
    bpq = bpq[["SEQN", "BPQ020"]].copy()
    bpq["self_reported_htn"] = (bpq["BPQ020"] == 1).astype("float64")
    bpq.loc[~bpq["BPQ020"].isin([1, 2]), "self_reported_htn"] = np.nan
    return nhanes.merge(bpq[["SEQN", "self_reported_htn"]], on="SEQN", how="left")


def _attach_self_report_htn_knhanes(knhanes: pd.DataFrame) -> pd.DataFrame:
    import pyreadstat
    frames = []
    for path in (
        ROOT / "data" / "raw" / "knhanes" / "HN19_all.sav",
        ROOT / "data" / "raw" / "knhanes" / "HN20_all.sav",
        ROOT / "data" / "raw" / "knhanes" / "HN21_all.sav",
    ):
        df, _ = pyreadstat.read_sav(str(path), usecols=["ID", "DI1_dg"])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["self_reported_htn"] = pd.to_numeric(raw["DI1_dg"], errors="coerce").map(
        {1: 1.0, 0: 0.0}
    )
    return knhanes.merge(raw[["ID", "self_reported_htn"]], on="ID", how="left")


def main() -> int:
    knhanes = pd.read_parquet(ROOT / "data" / "processed" / "knhanes_processed.parquet")
    nhanes = pd.read_parquet(ROOT / "data" / "processed" / "nhanes_processed.parquet")
    knhanes = _attach_self_report_htn_knhanes(knhanes)
    nhanes = _attach_self_report_htn_nhanes(nhanes)

    # Item 1a
    stage2_breakdown(knhanes, "KNHANES_2019_2021").to_csv(
        OUT_DIAG / "stage2_breakdown_knhanes.csv", index=False
    )
    stage2_breakdown(nhanes, "NHANES_2017_2020").to_csv(
        OUT_DIAG / "stage2_breakdown_nhanes.csv", index=False
    )

    # Item 1b
    threshold_sensitivity(
        knhanes, dataset_label="KNHANES_2019_2021",
        kind="hypertension", benchmark=PARK_2025_KNHANES,
    ).to_csv(OUT_DIAG / "hypertension_threshold_sensitivity_knhanes.csv", index=False)
    threshold_sensitivity(
        nhanes, dataset_label="NHANES_2017_2020",
        kind="hypertension", benchmark=AGGARWAL_NHANES,
    ).to_csv(OUT_DIAG / "hypertension_threshold_sensitivity_nhanes.csv", index=False)

    # Item 1c
    threshold_sensitivity(
        knhanes, dataset_label="KNHANES_2019_2021",
        kind="triglyceride", benchmark=PARK_2025_KNHANES,
    ).to_csv(OUT_DIAG / "triglyceride_threshold_sensitivity_knhanes.csv", index=False)
    threshold_sensitivity(
        nhanes, dataset_label="NHANES_2017_2020",
        kind="triglyceride", benchmark=AGGARWAL_NHANES,
    ).to_csv(OUT_DIAG / "triglyceride_threshold_sensitivity_nhanes.csv", index=False)

    # Item 2a
    stage4_breakdown(knhanes, "KNHANES_2019_2021").to_csv(
        OUT_DIAG / "stage4_breakdown_knhanes.csv", index=False
    )

    # Item 2b
    (OUT_DIAG / "knhanes_stage4_variable_audit.md").write_text(
        KNHANES_STAGE4_AUDIT, encoding="utf-8"
    )

    # Console preview
    print("Stage 2 breakdown KNHANES:")
    print(stage2_breakdown(knhanes, "KNHANES_2019_2021").to_string(index=False))
    print("\nStage 2 breakdown NHANES:")
    print(stage2_breakdown(nhanes, "NHANES_2017_2020").to_string(index=False))
    print("\nHypertension threshold sensitivity KNHANES:")
    print(threshold_sensitivity(
        knhanes, dataset_label="KNHANES_2019_2021",
        kind="hypertension", benchmark=PARK_2025_KNHANES,
    ).to_string(index=False))
    print("\nHypertension threshold sensitivity NHANES:")
    print(threshold_sensitivity(
        nhanes, dataset_label="NHANES_2017_2020",
        kind="hypertension", benchmark=AGGARWAL_NHANES,
    ).to_string(index=False))
    print("\nTriglyceride threshold sensitivity KNHANES:")
    print(threshold_sensitivity(
        knhanes, dataset_label="KNHANES_2019_2021",
        kind="triglyceride", benchmark=PARK_2025_KNHANES,
    ).to_string(index=False))
    print("\nTriglyceride threshold sensitivity NHANES:")
    print(threshold_sensitivity(
        nhanes, dataset_label="NHANES_2017_2020",
        kind="triglyceride", benchmark=AGGARWAL_NHANES,
    ).to_string(index=False))
    print("\nStage 4 breakdown KNHANES:")
    print(stage4_breakdown(knhanes, "KNHANES_2019_2021").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
