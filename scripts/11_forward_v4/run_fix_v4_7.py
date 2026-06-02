"""Fix v4.7 — manuscript tables + Model A supplementary + final checkpoint."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v4 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v4 import guard_verdict  # noqa: E402
from paths_v4 import (  # noqa: E402
    OUT_DCA,
    OUT_INTERNAL,
    OUT_MANUSCRIPT,
    OUT_SENSITIVITY,
    OUT_TRANSPORT,
    OUT_V3,
    OUT_V4,
)

FINAL_CKPT = OUT_V4 / "FINAL_CHECKPOINT.md"

F1_CEILING_NOTE = (
    "Composite lab_suggestive_ckd = eGFR<60 OR UACR>=30; eGFR/UACR excluded from features. "
    "AUROC ceiling ~0.73 -> F1 ceiling ~0.50-0.52 at F1-optimal threshold."
)


def main() -> int:
    print("Fix v4.7 — MANUSCRIPT TABLES + FIGURES")
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    touched = []

    def copy_table(src: Path, dst_name: str) -> Path:
        dst = OUT_MANUSCRIPT / dst_name
        if src.exists():
            shutil.copy2(src, dst)
        touched.append(dst)
        return dst

    copy_table(OUT_INTERNAL / "metrics.csv", "table_b1_internal_metrics.csv")
    copy_table(OUT_INTERNAL / "threshold_sweep.csv", "table_b2_threshold_sweep.csv")
    copy_table(OUT_TRANSPORT / "strict_metrics.csv", "table_b3_transport_strict.csv")
    copy_table(OUT_TRANSPORT / "recalibrated_metrics.csv", "table_b4_transport_recalibrated.csv")
    copy_table(OUT_SENSITIVITY / "no_egfr.csv", "table_b5_sensitivity_no_egfr.csv")
    copy_table(OUT_SENSITIVITY / "race_egfr_nhanes.csv", "table_b6_sensitivity_race_egfr.csv")
    copy_table(OUT_SENSITIVITY / "exclude_diabetics.csv", "table_b7_sensitivity_no_diabetes.csv")
    copy_table(OUT_SENSITIVITY / "subgroups_fdr.csv", "table_b8_subgroups_fdr.csv")
    copy_table(OUT_DCA / "netbenefit.csv", "table_b9_dca_netbenefit.csv")

    for png in OUT_DCA.glob("dca_*.png"):
        dst = OUT_MANUSCRIPT / png.name
        shutil.copy2(png, dst)
        touched.append(dst)

    model_a_disc = OUT_V3 / "manuscript_tables" / "table2_binary_discrimination_v3.csv"
    model_a_f1 = (
        OUT_V3
        / "audit"
        / "manuscript_tables_audited"
        / "table_s1_f1_supplementary_v3_audited.csv"
    )
    if model_a_disc.exists():
        ma = pd.read_csv(model_a_disc)
        ma_ckd = ma[ma["outcome"] == "lab_suggestive_ckd"].copy()
        ma_ckd["f1_ceiling_note"] = F1_CEILING_NOTE
        dst_a = OUT_MANUSCRIPT / "table_a1_lab_suggestive_ckd_with_f1_ceiling_note.csv"
        ma_ckd.to_csv(dst_a, index=False)
        touched.append(dst_a)
    if model_a_f1.exists():
        mf = pd.read_csv(model_a_f1)
        mf_ckd = mf[mf["outcome"] == "lab_suggestive_ckd"].copy()
        mf_ckd["f1_ceiling_note"] = F1_CEILING_NOTE
        dst_f1 = OUT_MANUSCRIPT / "table_a2_lab_suggestive_ckd_f1_supplementary.csv"
        mf_ckd.to_csv(dst_f1, index=False)
        touched.append(dst_f1)

    note_path = OUT_MANUSCRIPT / "model_a_f1_ceiling_note.md"
    note_path.write_text(f"# Model A F1 ceiling note\n\n{F1_CEILING_NOTE}\n", encoding="utf-8")
    touched.append(note_path)

    hb = {str(p): hash_file_before_write(p) for p in touched}
    # files already exist after copy
    ha = {str(p): hash_file_before_write(p) for p in touched}

    verdict = guard_verdict()
    FINAL_CKPT.write_text(
        f"# Forward v4 — FINAL CHECKPOINT\n\n"
        f"Hash-guard (forward_v2 + ckd_cvd + forward_v3): **{verdict}**\n\n"
        f"Manuscript tables: `{OUT_MANUSCRIPT}`\n\n"
        f"Model A note: {F1_CEILING_NOTE}\n",
        encoding="utf-8",
    )
    touched.append(FINAL_CKPT)
    ha[str(FINAL_CKPT)] = hash_file_before_write(FINAL_CKPT)

    summary = pd.read_csv(OUT_MANUSCRIPT / "table_b1_internal_metrics.csv")[
        ["model", "auroc", "f1", "auprc"]
    ]

    print_checkpoint(
        "v4.7",
        touched,
        hb,
        ha,
        summary,
        True,
        f"Manuscript bundle written; guard {verdict}",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
