"""Fix v6.2.2 — CRITICAL CHECK: C1 (get_outcome_y fillna) vs ordinal pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v3"))

from checkpoint_v6_2 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_2 import guard_verdict  # noqa: E402
from ordinal_v6_2 import LABEL_4, cohort_indices, load_analytic  # noqa: E402
from paths_v6_2 import OUT_AUDIT  # noqa: E402
from split_io import load_v2_split  # noqa: E402

PREP_DATA = Path(__file__).resolve().parents[1] / "10_ckd_cvd" / "prep_data.py"
LABEL_AUDIT_CSV = OUT_AUDIT / "ordinal_label_missingness.csv"
C1_VERDICT_MD = OUT_AUDIT / "C1_ordinal_applicability.md"

FORWARD_ROOTS = [
    "11_forward_v2",
    "11_forward_v3",
    "11_forward_v4",
    "11_forward_v5",
    "11_forward_v6",
    "11_forward_v6_1",
    "11_forward_v6_2",
]


def _scan_forward_for_get_outcome_y() -> list[str]:
    hits: list[str] = []
    scripts = Path(__file__).resolve().parents[1]
    self_name = Path(__file__).name
    for root in FORWARD_ROOTS:
        base = scripts / root
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if path.name == self_name:
                continue
            text = path.read_text(encoding="utf-8")
            if "get_outcome_y(" in text or "from prep_data import" in text or "import prep_data" in text:
                hits.append(str(path))
    return hits


def _label_missingness_audit() -> pd.DataFrame:
    rows = []
    for cohort in ("NHANES", "KNHANES"):
        df = load_analytic(cohort)
        if cohort == "NHANES":
            tr, te = cohort_indices(cohort, df)
            splits = [("train", tr), ("test", te)]
        else:
            tr_full, _ = load_v2_split(cohort)
            _, te_uacr = cohort_indices(cohort, df, uacr_subset=True)
            splits = [("train_full", tr_full), ("test_uacr", te_uacr)]
        for split_name, idx in splits:
            y = df.iloc[idx][LABEL_4]
            rows.append(
                {
                    "cohort": cohort,
                    "split": split_name,
                    "n": len(idx),
                    "n_missing_label": int(y.isna().sum()),
                    "n_valid_label": int(y.notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    print("Fix v6.2.2 — CRITICAL CHECK: C1 applicability to ordinal pipeline")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")
    print(f"prep_data.py SHA-256 (read-only): {file_sha256(PREP_DATA)}")

    forward_hits = _scan_forward_for_get_outcome_y()
    audit_df = _label_missingness_audit()

    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    touched = [LABEL_AUDIT_CSV, C1_VERDICT_MD]
    hb = {str(p): hash_file_before_write(p) for p in touched}
    audit_df.to_csv(LABEL_AUDIT_CSV, index=False)

    c1_applicable = audit_df["n_missing_label"].sum() > 0 or len(forward_hits) > 0
    verdict = (
        "NOT APPLICABLE to ordinal pipeline"
        if not c1_applicable
        else "APPLICABLE — missing labels or get_outcome_y usage found"
    )

    md_lines = [
        "# C1 audit — ordinal pipeline applicability (Fix v6.2.2)",
        "",
        "## Source of C1",
        "",
        f"- File: `scripts/10_ckd_cvd/prep_data.py`",
        f"- SHA-256: `{file_sha256(PREP_DATA)}`",
        "- Issue: `get_outcome_y()` fills missing binary outcomes with `0` (false negatives in CKD/CVD stack).",
        "",
        "## Forward pipeline scan",
        "",
    ]
    if forward_hits:
        md_lines.append("`get_outcome_y` references found:")
        for h in forward_hits:
            md_lines.append(f"- `{h}`")
    else:
        md_lines.append(
            "**No references** to `get_outcome_y` or `prep_data` under "
            "`scripts/11_forward_v2` … `scripts/11_forward_v6_2`."
        )
    md_lines.extend(
        [
            "",
            "## Ordinal label completeness (`ckm_stage_4class`)",
            "",
            "```",
            audit_df.to_string(index=False),
            "```",
            "",
            "## Verdict",
            "",
            f"**{verdict}**",
            "",
        ]
    )
    if not c1_applicable:
        md_lines.extend(
            [
                "The ordinal forward stack assigns labels via `build_v6_frame()` / Option B, "
                "restricting to rows with non-missing `ckm_stage_orig`. "
                "All NHANES train/test and KNHANES transport test rows have observed "
                f"`{LABEL_4}` (zero NaN). C1 affects only the CKD/CVD auxiliary stack.",
                "",
                "**Manuscript note:** Do not conflate CKD/CVD binary outcome metrics (subject to C1) "
                "with ordinal CKM staging metrics.",
            ]
        )
    C1_VERDICT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    ha = {str(p): hash_file_before_write(p) for p in touched}

    print("\nLabel missingness audit:")
    print(audit_df.to_string(index=False))
    print(f"\nForward scripts calling get_outcome_y: {forward_hits or '(none)'}")
    print(f"\nVerdict: {verdict}")

    gate_pass = not c1_applicable
    gate_detail = verdict
    surprises = []
    if gate_pass:
        surprises.append("All audited splits have 0 missing ckm_stage_4class labels.")

    summary = audit_df.copy()
    summary["c1_applicable"] = c1_applicable
    print_checkpoint("v6.2.2", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
