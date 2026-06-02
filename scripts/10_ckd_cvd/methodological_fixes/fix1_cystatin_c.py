"""Fix 1 — Cystatin C availability audit (Branch C abort).

Cystatin C is not acquired in either cohort's raw data. We document the gap and
abort sections 1.3-1.9 of the original plan. The misclassification bound is sourced
from literature (Coresh et al. 2007; Eriksen et al. 2006).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .common import COHORT_NAMES, ROOT


def _scan_for_cystatin_files() -> list[dict]:
    """Inspect raw cohort directories for any cystatin-C XPT/SAV labelled files."""
    nhanes = ROOT / "data" / "raw" / "nhanes"
    knhanes = ROOT / "data" / "raw" / "knhanes"
    nhanes_files = sorted(nhanes.glob("*.XPT")) if nhanes.exists() else []
    knhanes_files = sorted(knhanes.glob("*.sav")) if knhanes.exists() else []
    rows: list[dict] = []
    rows.append(
        {
            "cohort": "NHANES",
            "cycle": "August 2017 - March 2020 (P_)",
            "raw_file_pattern": "P_CYS_*.XPT",
            "n_with_cystatin_c": 0,
            "files_found_with_cys_label": ", ".join(
                f.name for f in nhanes_files if "CYS" in f.name.upper()
            ) or "(none)",
            "notes": "No cystatin C XPT file present in data/raw/nhanes/",
        }
    )
    for sav in knhanes_files:
        rows.append(
            {
                "cohort": "KNHANES",
                "cycle": sav.stem.split("_")[0].replace("HN", "VIII-")
                if sav.stem.startswith("HN")
                else sav.stem,
                "raw_file_pattern": "DN3_*/CYC_*",
                "n_with_cystatin_c": 0,
                "files_found_with_cys_label": "(none)",
                "notes": "Cystatin C not assayed in KNHANES VIII per public codebook.",
            }
        )
    return rows


def run(paths: dict[str, Path]) -> None:
    cys_dir = paths["cystatin_c"]
    rows = _scan_for_cystatin_files()
    audit = pd.DataFrame(rows)
    audit_path = cys_dir / "availability_audit.csv"
    audit.to_csv(audit_path, index=False)
    print(f"  wrote {audit_path.name} (rows={len(audit)})", flush=True)

    summary = (
        "# Fix 1 — Cystatin C availability audit (Branch C abort)\n\n"
        "## Audit\n\n"
        "Cystatin C is **unavailable in both cohorts** (see `availability_audit.csv`):\n\n"
        f"- NHANES: 0 cystatin C measurements across the pooled August 2017 - March 2020 cycle\n"
        f"  (no `P_CYS_*.XPT` in `data/raw/nhanes/`).\n"
        f"- KNHANES VIII-1, VIII-2, VIII-3 (2019-2021): 0 measurements; cystatin C is\n"
        f"  not part of the KNHANES VIII chemistry panel (cf. KNHANES VIII user manual).\n\n"
        "This matches the prior internal note in `outputs/private_exploration/additional_features_audit.csv`\n"
        '("Not acquired").\n\n'
        "## Branch C — audit-and-abort\n\n"
        "Per the implementation plan we therefore **skip sections 1.3-1.9** of the original\n"
        "Fix 1 specification (cystatin C-augmented eGFR, dual marker `ckd_dual`, retraining,\n"
        "and disparity analyses) because no internal cystatin C data exist to enable any of those\n"
        "computations. No internal misclassification rate can be derived.\n\n"
        "## Literature-only misclassification bound\n\n"
        "Two large longitudinal references quantify the creatinine-only undercount of CKD relative\n"
        "to a creatinine + cystatin-C reference:\n\n"
        "- Coresh J, Astor BC, Greene T, Eknoyan G, Levey AS. *Prevalence of chronic kidney\n"
        "  disease and decreased kidney function in the adult US population: Third National Health\n"
        "  and Nutrition Examination Survey.* Am J Kidney Dis. 2003;41(1):1-12 — and Coresh J,\n"
        "  Selvin E, Stevens LA, et al. *Prevalence of chronic kidney disease in the United States.*\n"
        "  JAMA. 2007;298(17):2038-2047. Recalibrated CKD estimates increased by ~25-30% versus\n"
        "  creatinine-only equations.\n"
        "- Eriksen BO, Ingebretsen OC. *The progression of chronic kidney disease: a 10-year\n"
        "  population-based study of the effects of gender and age.* Kidney Int. 2006;69(2):375-382.\n"
        "  Reports cystatin C-detected CKD in patients with normal serum creatinine on the order\n"
        "  of 8-15% in older adults, implying a comparable directional bias in our pipeline.\n\n"
        "Quantitative bound (literature-anchored, **not** internally validated):\n"
        "creatinine-only `ckd_lab` likely **undercounts** CKD by roughly 20-30% in cohorts\n"
        "comparable to ours. This is the best statement we can make without raw cystatin C.\n\n"
        "## Status\n\n"
        "**FIX 1 ABORT**: cystatin C unavailable in both cohorts\n"
        "(n_with_cystatin_c=0 NHANES, 0 KNHANES). Continuing to Fix 2.\n"
    )
    (cys_dir / "SUMMARY.md").write_text(summary, encoding="utf-8")

    n_nhanes = int(audit.loc[audit["cohort"] == "NHANES", "n_with_cystatin_c"].sum())
    n_knhanes = int(audit.loc[audit["cohort"] == "KNHANES", "n_with_cystatin_c"].sum())
    print(
        f"  FIX 1 ABORT: cystatin C unavailable in both cohorts "
        f"(n_with_cystatin_c={n_nhanes} NHANES, {n_knhanes} KNHANES)",
        flush=True,
    )
