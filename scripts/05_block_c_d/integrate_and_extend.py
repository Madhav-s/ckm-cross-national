"""Block C+D integration and extension utilities.

This script performs the combined Block C/D additive work approved after
Block A:

- A-int 1: attach the `analytic_sample_no_cancer` indicator to both processed
  datasets and update the data dictionary.
- A-int 2: rewrite the Stage 4 limitation in `manuscript/limitations.md`.
- A-int 3: append the creatinine traceability paragraph and a dictionary
  row.
- A-int 4: add the PREVENT validation paragraph to
  `manuscript/methods_notes.md`.
- C1: pull uric acid + MCV + MCH + MCHC from the wide reservoirs, apply
  range checks (logging only, no coercion), re-emit processed parquets and
  CSVs, refresh the locked Set B intersection.

CKM staging logic is intentionally untouched. The eligibility filters and
`ckm_stage` column carry through unchanged.

Run:
    python scripts/05_block_c_d/integrate_and_extend.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUT_MISS = ROOT / "outputs" / "missingness_reports"
OUT_CODEBOOK = ROOT / "outputs" / "codebook_comparison"
OUT_VERIFY = ROOT / "outputs" / "verification_audit"
DATA_DICTIONARY = ROOT / "data_dictionary.csv"
MANUSCRIPT = ROOT / "manuscript"
LIMITATIONS = MANUSCRIPT / "limitations.md"
METHODS_NOTES = MANUSCRIPT / "methods_notes.md"

PREVENT_ACCESS_DATE = "2026-05-21"


# ----------------------------------------------------------------------
# A-integration
# ----------------------------------------------------------------------

def add_analytic_sample_no_cancer() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach `analytic_sample_no_cancer` to both processed datasets.

    True when `cancer_history` is False or missing, False when True.
    """
    nhanes = pd.read_parquet(PROCESSED / "nhanes_processed.parquet")
    knhanes = pd.read_parquet(PROCESSED / "knhanes_processed.parquet")

    for df in (nhanes, knhanes):
        if "cancer_history" not in df.columns:
            raise RuntimeError(
                "cancer_history column missing; Block A must run first."
            )

    def _flag(series: pd.Series) -> pd.Series:
        return (~series.fillna(False).astype(bool)).astype(bool)

    nhanes = nhanes.drop(columns=["analytic_sample_no_cancer"], errors="ignore")
    knhanes = knhanes.drop(columns=["analytic_sample_no_cancer"], errors="ignore")
    nhanes["analytic_sample_no_cancer"] = _flag(nhanes["cancer_history"])
    knhanes["analytic_sample_no_cancer"] = _flag(knhanes["cancer_history"])

    n_n = int(nhanes["analytic_sample_no_cancer"].sum())
    k_n = int(knhanes["analytic_sample_no_cancer"].sum())
    print(
        "A-int 1: analytic_sample_no_cancer attached"
        f" (NHANES True={n_n}/{len(nhanes)}, KNHANES True={k_n}/{len(knhanes)})"
    )
    return nhanes, knhanes


STAGE4_LIMITATION_OLD_HEADER = "### KNHANES Stage 4 conservative bias"
STAGE4_LIMITATION_NEW = (
    "### Stage 4 self-reported CVD validity asymmetry\n"
    "\n"
    "Stage 4 in both datasets is defined by self-reported physician-diagnosed\n"
    "myocardial infarction, angina, or stroke. Self-reported CVD is known to\n"
    "under-ascertain true clinical disease versus medical records or claims\n"
    "data, and the magnitude of under-ascertainment differs between US and\n"
    "Korean populations (literature reviewed in A5). KNHANES self-reported MI\n"
    "and angina specifically may have lower sensitivity than NHANES analogues\n"
    "due to differences in healthcare access patterns and diagnostic\n"
    "communication norms. We therefore do not interpret cross-national Stage 4\n"
    "prevalence differences as biological; they are confounded by differential\n"
    "reporting validity. The paper's cross-national comparison framework is\n"
    "positioned on the overall CKM staging structure (Stages 0-2 prevalences,\n"
    "transition patterns, feature importance) rather than on Stage 4\n"
    "differences. A sensitivity analysis using a stricter Stage 4 definition\n"
    "(diagnosis plus active cardiovascular medication) was completed in Phase 6\n"
    "(Block 5; `outputs/phase6/stage4_definition_sensitivity.csv`) and may partially\n"
    "address reporting validity differences.\n"
)


def rewrite_stage4_limitation() -> None:
    """Replace the Stage 4 conservative-bias entry with stronger language."""
    text = LIMITATIONS.read_text(encoding="utf-8")
    if STAGE4_LIMITATION_OLD_HEADER not in text:
        if "### Stage 4 self-reported CVD validity asymmetry" in text:
            print("A-int 2: Stage 4 limitation already rewritten; no change.")
            return
        raise RuntimeError(
            "Cannot find existing Stage 4 limitation header to replace."
        )

    sections = text.split("### ")
    new_sections: list[str] = []
    for i, sec in enumerate(sections):
        if i == 0:
            new_sections.append(sec)
            continue
        header_line = sec.splitlines()[0]
        if header_line.strip() == "KNHANES Stage 4 conservative bias":
            new_sections.append(STAGE4_LIMITATION_NEW[4:])
        else:
            new_sections.append(sec)
    new_text = "### ".join(new_sections)
    LIMITATIONS.write_text(new_text, encoding="utf-8")
    print("A-int 2: Stage 4 limitation rewritten with stronger language.")


CREATININE_TRACEABILITY_SECTION = (
    "\n### KNHANES creatinine traceability pending KDCA confirmation\n"
    "\n"
    "KNHANES VIII creatinine measurement method was IDMS-traceability uncertain\n"
    "at the time of analysis (verified A2). Modern Korean clinical laboratories\n"
    "almost universally use IDMS-traceable enzymatic methods, and confirmation\n"
    "from KDCA is being sought through the Korean co-investigator. If\n"
    "traceability is not confirmed, the multi-equation eGFR sensitivity\n"
    "analysis (CKD-EPI 2021 primary, CKD-EPI 2009 and MDRD as sensitivity per\n"
    "Phase 7) will provide robustness check; agreement across equations would\n"
    "mitigate the traceability concern.\n"
)


def append_creatinine_traceability() -> None:
    text = LIMITATIONS.read_text(encoding="utf-8")
    if "KNHANES creatinine traceability pending KDCA confirmation" in text:
        print("A-int 3: creatinine traceability paragraph already present.")
        return
    if not text.endswith("\n"):
        text += "\n"
    text += CREATININE_TRACEABILITY_SECTION
    LIMITATIONS.write_text(text, encoding="utf-8")
    print("A-int 3: creatinine traceability paragraph appended.")


METHODS_NOTES_HEADER = (
    "# Methods notes\n"
    "\n"
    "Supplementary methods documentation captured during data engineering.\n"
)

PREVENT_METHODS_PARAGRAPH = (
    "\n## PREVENT implementation cross-validation\n"
    "\n"
    f"PREVENT implementation was independently validated against the AHA online\n"
    f"calculator (professional.heart.org/quality-improvement/prevent-calculator,\n"
    f"accessed {PREVENT_ACCESS_DATE}) across six patient profiles spanning sex x\n"
    "age x risk stratum. Maximum absolute difference: 0.05 percentage points.\n"
    "The Preventr R package and Khan et al. supplement worked examples were\n"
    "attempted as additional validation references but yielded inconclusive\n"
    "comparisons due to Rscript unavailability and incomplete worked-example\n"
    "coverage in the supplement.\n"
)


def write_methods_notes() -> None:
    if METHODS_NOTES.exists():
        text = METHODS_NOTES.read_text(encoding="utf-8")
    else:
        text = METHODS_NOTES_HEADER
    if "PREVENT implementation cross-validation" in text:
        print("A-int 4: PREVENT methods paragraph already present.")
        return
    if not text.endswith("\n"):
        text += "\n"
    text += PREVENT_METHODS_PARAGRAPH
    METHODS_NOTES.write_text(text, encoding="utf-8")
    print("A-int 4: PREVENT methods note written/appended.")


# ----------------------------------------------------------------------
# C1: pull uric acid + RBC indices
# ----------------------------------------------------------------------

NHANES_C1_MAP = {
    # User-supplied prompt mapping was:
    #   HE_MCH  + LBXMC
    #   HE_MCHC + LBXMCHSI
    # NHANES P_CBC labels reverse this:
    #   LBXMC     -> "Mean Cell Hgb Conc. (g/dL)"   (i.e. MCHC)
    #   LBXMCHSI  -> "Mean cell hemoglobin (pg)"    (i.e. MCH)
    # We map by biological semantics (so cross-national column values share
    # units and clinical meaning) and call this out in proposed_corrections.md
    # and PROTOCOL_QUESTIONS.md.
    "LBXSUA": "uric_acid",
    "LBXMCVSI": "mcv",
    "LBXMCHSI": "mch",
    "LBXMC": "mchc",
}

KNHANES_C1_MAP = {
    "HE_Uacid": "uric_acid",
    "HE_MCV": "mcv",
    "HE_MCH": "mch",
    "HE_MCHC": "mchc",
}

C1_RANGE_CHECKS = {
    "uric_acid": (1.0, 15.0),
    "mcv": (70.0, 110.0),
    "mch": (22.0, 34.0),
    "mchc": (30.0, 37.0),
}


def _range_violation_rows(
    dataset: str,
    id_col: str,
    df: pd.DataFrame,
    cols: dict[str, tuple[float, float]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for col, (lo, hi) in cols.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        bad = df.loc[vals.notna() & ((vals < lo) | (vals > hi)), [id_col, col]]
        for pid, val in zip(bad[id_col], bad[col]):
            rows.append(
                {
                    "dataset": dataset,
                    id_col: pid,
                    "variable": col,
                    "value": val,
                    "min": lo,
                    "max": hi,
                }
            )
    return rows


def _append_range_violations(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    header_id = "SEQN" if "SEQN" in rows[0] else "ID"
    df_new = pd.DataFrame(rows)
    expected_cols = ["dataset", header_id, "variable", "value", "min", "max"]
    df_new = df_new[expected_cols]
    if path.exists():
        # Existing file uses SEQN as the id column; replace with header_id if
        # different. We keep the existing rows untouched if id col matches.
        existing = pd.read_csv(path)
        if header_id in existing.columns:
            combined = pd.concat([existing, df_new], ignore_index=True)
        else:
            # Different id column convention; rename our id column to match.
            existing_id = next(
                c for c in existing.columns if c in ("SEQN", "ID")
            )
            df_new = df_new.rename(columns={header_id: existing_id})
            combined = pd.concat([existing, df_new], ignore_index=True)
        combined.to_csv(path, index=False)
    else:
        df_new.to_csv(path, index=False)


def extend_with_c1(
    nhanes: pd.DataFrame, knhanes: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nhanes_wide = pd.read_parquet(INTERIM / "nhanes_wide.parquet")
    knhanes_wide = pd.read_parquet(INTERIM / "knhanes_wide.parquet")

    n_extra = nhanes_wide[["SEQN"] + list(NHANES_C1_MAP.keys())].rename(
        columns=NHANES_C1_MAP
    )
    n_extra["SEQN"] = pd.to_numeric(n_extra["SEQN"], errors="coerce").astype(
        "Int64"
    )
    nhanes["SEQN"] = nhanes["SEQN"].astype("Int64")
    nhanes = nhanes.drop(columns=list(NHANES_C1_MAP.values()), errors="ignore")
    nhanes = nhanes.merge(n_extra, on="SEQN", how="left")

    k_extra_cols = ["ID", "year"] + list(KNHANES_C1_MAP.keys())
    k_extra = knhanes_wide[k_extra_cols].rename(columns=KNHANES_C1_MAP)
    k_extra["ID"] = k_extra["ID"].astype("string")
    k_extra["survey_year"] = pd.to_numeric(k_extra["year"], errors="coerce").astype(
        "Int64"
    )
    k_extra = k_extra.drop(columns=["year"])
    knhanes["ID"] = knhanes["ID"].astype("string")
    knhanes["survey_year"] = pd.to_numeric(
        knhanes["survey_year"], errors="coerce"
    ).astype("Int64")
    knhanes = knhanes.drop(
        columns=list(KNHANES_C1_MAP.values()), errors="ignore"
    )
    knhanes = knhanes.merge(
        k_extra, on=["ID", "survey_year"], how="left"
    )

    # Range checks: log violations, do not coerce.
    n_rows = _range_violation_rows("NHANES_2017_2020", "SEQN", nhanes, C1_RANGE_CHECKS)
    k_rows = _range_violation_rows("KNHANES_VIII", "ID", knhanes, C1_RANGE_CHECKS)
    _append_range_violations(OUT_MISS / "nhanes_range_violations.csv", n_rows)
    _append_range_violations(OUT_MISS / "knhanes_range_violations.csv", k_rows)

    print(
        "C1: NHANES uric_acid/mcv/mch/mchc range violations="
        f"{len(n_rows)}; KNHANES range violations={len(k_rows)}"
    )
    for label, df in (("NHANES", nhanes), ("KNHANES", knhanes)):
        for h_name in C1_RANGE_CHECKS:
            n_obs = int(df[h_name].notna().sum())
            print(f"  {label} {h_name}: n_non_missing={n_obs}/{len(df)}")
    return nhanes, knhanes


# ----------------------------------------------------------------------
# Data dictionary updates
# ----------------------------------------------------------------------

DD_NEW_ROWS = [
    {
        "variable": "analytic_sample_no_cancer",
        "set": "audit",
        "nhanes_source": "derived from cancer_history",
        "knhanes_source": "derived from cancer_history",
        "unit": "boolean",
        "recode_rule": "True if cancer_history is False or missing; False if True.",
        "notes": (
            "analytic_sample_no_cancer is a Boolean indicator for a sensitivity "
            "sub-sample that excludes participants with any history of cancer. The "
            "primary analysis uses the full analytic sample regardless of cancer "
            "status, matching the approach of major published CKM analyses including "
            "Aggarwal et al."
        ),
    },
    {
        "variable": "uric_acid",
        "set": "B",
        "nhanes_source": "LBXSUA",
        "knhanes_source": "HE_Uacid",
        "unit": "mg/dL",
        "recode_rule": "",
        "notes": (
            "Serum uric acid. Range check 1-15 mg/dL; out-of-range values are logged "
            "to range_violations and preserved (not coerced)."
        ),
    },
    {
        "variable": "mcv",
        "set": "B",
        "nhanes_source": "LBXMCVSI",
        "knhanes_source": "HE_MCV",
        "unit": "fL",
        "recode_rule": "",
        "notes": (
            "Mean corpuscular volume. Range check 70-110 fL; out-of-range values are "
            "logged and preserved."
        ),
    },
    {
        "variable": "mch",
        "set": "B",
        "nhanes_source": "LBXMCHSI",
        "knhanes_source": "HE_MCH",
        "unit": "pg",
        "recode_rule": "",
        "notes": (
            "Mean cell hemoglobin (pg). NHANES P_CBC labels LBXMCHSI as MCH (pg) and "
            "LBXMC as MCHC (g/dL); the user prompt mapping (HE_MCH + LBXMC, "
            "HE_MCHC + LBXMCHSI) was reversed against NHANES labels and was inverted "
            "here so cross-national values share units. Range check 22-34 pg."
        ),
    },
    {
        "variable": "mchc",
        "set": "B",
        "nhanes_source": "LBXMC",
        "knhanes_source": "HE_MCHC",
        "unit": "g/dL",
        "recode_rule": "",
        "notes": (
            "Mean cell hemoglobin concentration (g/dL). See `mch` note: NHANES "
            "LBXMC is the MCHC value, not MCH. Range check 30-37 g/dL."
        ),
    },
    {
        "variable": "knhanes_creatinine_traceability",
        "set": "audit",
        "nhanes_source": "(NA)",
        "knhanes_source": "documentation flag",
        "unit": "",
        "recode_rule": "",
        "notes": (
            "KNHANES creatinine traceability status = pending KDCA confirmation. See "
            "manuscript/limitations.md `KNHANES creatinine traceability pending KDCA "
            "confirmation` and outputs/verification_audit/triglyceride_assay_comparison.md."
        ),
    },
]


def update_data_dictionary() -> None:
    dd = pd.read_csv(DATA_DICTIONARY)
    dd_cols = list(dd.columns)
    keep = dd[~dd["variable"].isin([r["variable"] for r in DD_NEW_ROWS])].copy()
    extra = pd.DataFrame(DD_NEW_ROWS, columns=dd_cols)
    out = pd.concat([keep, extra], ignore_index=True)
    out.to_csv(DATA_DICTIONARY, index=False)
    print(f"Data dictionary updated: now {len(out)} rows.")


# ----------------------------------------------------------------------
# Set B intersection final
# ----------------------------------------------------------------------

SET_B_INTERSECTION_NEW = [
    {
        "feature": "uric_acid",
        "available_in_both": True,
        "nhanes_source": "LBXSUA",
        "knhanes_source": "HE_Uacid",
        "notes": "Serum uric acid (mg/dL); added in Block C1.",
    },
    {
        "feature": "mcv",
        "available_in_both": True,
        "nhanes_source": "LBXMCVSI",
        "knhanes_source": "HE_MCV",
        "notes": "Mean corpuscular volume (fL); added in Block C1.",
    },
    {
        "feature": "mch",
        "available_in_both": True,
        "nhanes_source": "LBXMCHSI",
        "knhanes_source": "HE_MCH",
        "notes": (
            "Mean cell hemoglobin (pg); added in Block C1. NHANES LBXMCHSI is the "
            "pg value (not LBXMC); see data dictionary."
        ),
    },
    {
        "feature": "mchc",
        "available_in_both": True,
        "nhanes_source": "LBXMC",
        "knhanes_source": "HE_MCHC",
        "notes": (
            "Mean cell hemoglobin concentration (g/dL); added in Block C1. NHANES "
            "LBXMC carries the g/dL value (not LBXMCHSI)."
        ),
    },
]


def update_set_b_intersection() -> None:
    path = OUT_CODEBOOK / "set_b_intersection_final.csv"
    df = pd.read_csv(path)
    df = df[~df["feature"].isin([r["feature"] for r in SET_B_INTERSECTION_NEW])]
    df["available_in_both"] = df["available_in_both"].astype(str)
    new_rows = pd.DataFrame(SET_B_INTERSECTION_NEW)
    new_rows["available_in_both"] = new_rows["available_in_both"].astype(str)
    # Preserve original column order
    cols = list(df.columns)
    new_rows = new_rows[cols]
    available = df[df["available_in_both"].isin(["True", "TRUE", "true"])]
    unavailable = df[~df["available_in_both"].isin(["True", "TRUE", "true"])]
    out = pd.concat([available, new_rows, unavailable], ignore_index=True)
    out.to_csv(path, index=False)
    in_both = int(out["available_in_both"].isin(["True", "TRUE", "true"]).sum())
    print(
        f"Set B intersection rewritten: {len(out)} candidates total; "
        f"{in_both} available_in_both. Locked Set B count = {in_both}."
    )


# ----------------------------------------------------------------------
# Proposed corrections + PROTOCOL_QUESTIONS update for LBXMC/LBXMCHSI flip
# ----------------------------------------------------------------------

PROPOSED_CORRECTIONS_ADDENDUM = (
    "\n## Block C1 finding: NHANES LBXMC vs LBXMCHSI labels reversed in user prompt\n"
    "\n"
    "- Prompt mapping was `HE_MCH + LBXMC, HE_MCHC + LBXMCHSI`.\n"
    "- NHANES P_CBC labels say: `LBXMC` = Mean Cell Hgb Conc. (g/dL, i.e. MCHC) and `LBXMCHSI` = Mean cell hemoglobin (pg, i.e. MCH).\n"
    "- Empirical ranges confirm the label semantics (LBXMC 25.2-38.4 g/dL; LBXMCHSI 10.2-39.8 pg).\n"
    "- The C1 implementation reverses the user mapping so that `mch` carries pg values (`LBXMCHSI` + `HE_MCH`) and `mchc` carries g/dL values (`LBXMC` + `HE_MCHC`) on both datasets.\n"
    "- No staging is affected because MCH/MCHC are Set B only.\n"
)


def append_proposed_corrections() -> None:
    path = OUT_VERIFY / "proposed_corrections.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if "Block C1 finding: NHANES LBXMC vs LBXMCHSI labels reversed in user prompt" in text:
        print("proposed_corrections.md already documents LBXMC/LBXMCHSI flip.")
        return
    if not text.endswith("\n"):
        text += "\n"
    text += PROPOSED_CORRECTIONS_ADDENDUM
    path.write_text(text, encoding="utf-8")
    print("proposed_corrections.md updated with LBXMC/LBXMCHSI clarification.")


PROTOCOL_QUESTION_LBXMC_ROW = (
    "| Block C1 NHANES MCH/MCHC mapping | NHANES P_CBC labels indicate "
    "`LBXMC` = Mean Cell Hgb Conc. (g/dL, MCHC) and `LBXMCHSI` = Mean cell "
    "hemoglobin (pg, MCH). The original prompt mapping reversed these. C1 "
    "harmonized the columns by biological semantics so cross-national `mch` "
    "is in pg and `mchc` is in g/dL; staging is unaffected. | "
    "scripts/05_block_c_d/integrate_and_extend.py | resolved by inversion |"
)


def append_protocol_question() -> None:
    path = ROOT / "outputs" / "PROTOCOL_QUESTIONS.md"
    text = path.read_text(encoding="utf-8")
    if "Block C1 NHANES MCH/MCHC mapping" in text:
        return
    if not text.endswith("\n"):
        text += "\n"
    text += PROTOCOL_QUESTION_LBXMC_ROW + "\n"
    path.write_text(text, encoding="utf-8")
    print("PROTOCOL_QUESTIONS.md updated with LBXMC/LBXMCHSI note.")


# ----------------------------------------------------------------------
# Persist processed datasets
# ----------------------------------------------------------------------

def write_processed(nhanes: pd.DataFrame, knhanes: pd.DataFrame) -> None:
    nhanes.to_parquet(PROCESSED / "nhanes_processed.parquet", index=False)
    nhanes.to_csv(PROCESSED / "nhanes_processed.csv", index=False)
    knhanes.to_parquet(PROCESSED / "knhanes_processed.parquet", index=False)
    knhanes.to_csv(PROCESSED / "knhanes_processed.csv", index=False)
    print(
        f"Processed re-emitted: NHANES {nhanes.shape}, KNHANES {knhanes.shape}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    nhanes, knhanes = add_analytic_sample_no_cancer()
    rewrite_stage4_limitation()
    append_creatinine_traceability()
    write_methods_notes()

    nhanes, knhanes = extend_with_c1(nhanes, knhanes)
    write_processed(nhanes, knhanes)

    update_data_dictionary()
    update_set_b_intersection()
    append_proposed_corrections()
    append_protocol_question()


if __name__ == "__main__":
    main()
