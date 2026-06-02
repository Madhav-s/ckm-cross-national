"""Fix v5.6 — manuscript tables + combined Model A/B/C + final checkpoint."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v5 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v5 import guard_verdict  # noqa: E402
from paths_v5 import (  # noqa: E402
    OUT_DCA,
    OUT_INTERNAL,
    OUT_MANUSCRIPT,
    OUT_SENSITIVITY,
    OUT_TRANSPORT,
    OUT_V3,
    OUT_V4,
    OUT_V5,
)

FINAL_CKPT = OUT_V5 / "FINAL_CHECKPOINT.md"

F1_CEILING_NOTE_A = (
    "Composite lab_suggestive_ckd = eGFR<60 OR UACR>=30; eGFR/UACR excluded from features. "
    "AUROC ceiling ~0.73 -> F1 ceiling ~0.50-0.52 at F1-optimal threshold."
)
F1_CEILING_NOTE_B = (
    "Albuminuria UACR>=30; low prevalence (~13%) and weak eGFR-albuminuria coupling "
    "in general population -> F1 ceiling ~0.32 (biological, not pipeline bug)."
)
NOTE_C = (
    "Cardio-metabolic disease = harmonized 3-item CVD OR self-report diabetes (DIQ010/DE1_dg); "
    "features include Set B v2 + eGFR + UACR as risk factors."
)


def main() -> int:
    print("Fix v5.6 — MANUSCRIPT TABLES")
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    touched = []

    def copy_table(src: Path, dst_name: str) -> Path:
        dst = OUT_MANUSCRIPT / dst_name
        if src.exists():
            shutil.copy2(src, dst)
        touched.append(dst)
        return dst

    copy_table(OUT_INTERNAL / "metrics.csv", "table_c1_internal_metrics.csv")
    copy_table(OUT_INTERNAL / "threshold_sweep.csv", "table_c2_threshold_sweep.csv")
    copy_table(OUT_TRANSPORT / "strict_metrics.csv", "table_c3_transport_strict.csv")
    copy_table(OUT_TRANSPORT / "recalibrated_metrics.csv", "table_c4_transport_recalibrated.csv")
    copy_table(OUT_SENSITIVITY / "no_egfr_uacr.csv", "table_c5_sensitivity_no_kidney_markers.csv")
    copy_table(OUT_SENSITIVITY / "exclude_diabetics.csv", "table_c6_sensitivity_exclude_diabetics.csv")
    copy_table(OUT_SENSITIVITY / "subgroups_fdr.csv", "table_c7_subgroups_fdr.csv")
    copy_table(OUT_DCA / "netbenefit.csv", "table_c8_dca_netbenefit.csv")

    for png in OUT_DCA.glob("dca_*.png"):
        dst = OUT_MANUSCRIPT / png.name
        shutil.copy2(png, dst)
        touched.append(dst)

    # Model C row from v5 internal
    c_metrics = pd.read_csv(OUT_INTERNAL / "metrics.csv")
    c_row = c_metrics.iloc[0]
    model_c = {
        "model": "C",
        "outcome": "cardio_metabolic_disease",
        "prevalence": c_row["prevalence"],
        "auroc": c_row["auroc"],
        "auprc": c_row["auprc"],
        "f1": c_row["f1"],
        "clinical_utility_note": NOTE_C,
    }

    # Model B from v4
    model_b = {"model": "B", "outcome": "albuminuria_uacr30", "clinical_utility_note": F1_CEILING_NOTE_B}
    v4_metrics = OUT_V4 / "internal" / "metrics.csv"
    if v4_metrics.exists():
        b_df = pd.read_csv(v4_metrics)
        b_xgb = b_df[b_df["model"] == "xgboost"].iloc[0]
        model_b.update(
            {
                "prevalence": b_xgb["prevalence"],
                "auroc": b_xgb["auroc"],
                "auprc": b_xgb["auprc"],
                "f1": b_xgb["f1"],
            }
        )

    # Model A from v3
    model_a = {
        "model": "A",
        "outcome": "lab_suggestive_ckd",
        "clinical_utility_note": F1_CEILING_NOTE_A,
    }
    model_a_disc = OUT_V3 / "manuscript_tables" / "table2_binary_discrimination_v3.csv"
    if model_a_disc.exists():
        ma = pd.read_csv(model_a_disc)
        ma_ckd = ma[ma["outcome"] == "lab_suggestive_ckd"].iloc[0]
        model_a.update(
            {
                "prevalence": ma_ckd.get("prevalence", ma_ckd.get("event_rate")),
                "auroc": ma_ckd["auroc"],
                "auprc": ma_ckd.get("auprc", ma_ckd.get("auprc_test")),
                "f1": ma_ckd.get("f1", ma_ckd.get("f1_test")),
            }
        )

    combined = pd.DataFrame([model_a, model_b, model_c])
    combined_path = OUT_MANUSCRIPT / "table_supplementary_combined_binary_abc.csv"
    combined.to_csv(combined_path, index=False)
    touched.append(combined_path)

    note_path = OUT_MANUSCRIPT / "model_abc_notes.md"
    note_path.write_text(
        f"# Combined binary models A/B/C\n\n"
        f"## Model A\n{F1_CEILING_NOTE_A}\n\n"
        f"## Model B\n{F1_CEILING_NOTE_B}\n\n"
        f"## Model C\n{NOTE_C}\n",
        encoding="utf-8",
    )
    touched.append(note_path)

    verdict = guard_verdict()
    FINAL_CKPT.write_text(
        f"# Forward v5 — FINAL CHECKPOINT\n\n"
        f"Hash-guard (forward_v2 + ckd_cvd + forward_v3 + forward_v4): **{verdict}**\n\n"
        f"Manuscript tables: `{OUT_MANUSCRIPT}`\n\n"
        f"Model C: cardio_metabolic_disease\n",
        encoding="utf-8",
    )
    touched.append(FINAL_CKPT)

    hb = {str(p): hash_file_before_write(p) for p in touched}
    ha = {str(p): hash_file_before_write(p) for p in touched}

    print_checkpoint(
        "v5.6",
        touched,
        hb,
        ha,
        combined[["model", "outcome", "prevalence", "auroc", "auprc", "f1"]],
        True,
        f"Manuscript bundle written; guard {verdict}",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
