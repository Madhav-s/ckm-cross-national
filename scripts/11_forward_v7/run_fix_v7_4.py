"""Fix v7.4 — DCA reframing (binary + ordinal, 5–25%)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v7 import hash_file_before_write, print_checkpoint  # noqa: E402
from dca_v7 import dca_summary_table, run_binary_dca, run_ordinal_dca  # noqa: E402
from hash_guard_v7 import guard_verdict  # noqa: E402
from paths_v7 import OUT_DCA  # noqa: E402

NETBENEFIT_CSV = OUT_DCA / "netbenefit_combined.csv"
SUMMARY_CSV = OUT_DCA / "dca_summary_table.csv"


def main() -> int:
    print("Fix v7.4 — DCA REFRAMING")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_DCA.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DCA / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    touched = [NETBENEFIT_CSV, SUMMARY_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    parts = [
        run_binary_dca("NHANES", uacr_subset=False),
        run_binary_dca("KNHANES", uacr_subset=True),
    ]
    nb_df = pd.concat(parts, ignore_index=True)
    ord_df, fig_paths = run_ordinal_dca()
    nb_df = pd.concat([nb_df, ord_df], ignore_index=True)
    nb_df.to_csv(NETBENEFIT_CSV, index=False)

    summary_df = dca_summary_table(nb_df)
    summary_df.to_csv(SUMMARY_CSV, index=False)

    touched = [NETBENEFIT_CSV, SUMMARY_CSV] + fig_paths
    ha = {str(p): hash_file_before_write(p) for p in touched}

    has_binary = (nb_df["model_type"] == "binary_cardio_metabolic").any()
    has_ordinal = (nb_df["model_type"] == "ordinal_dichotomized").any()
    has_nhanes = (nb_df["cohort"] == "NHANES").any()
    has_knhanes = (nb_df["cohort"] == "KNHANES").any()
    gate_pass = has_binary and has_ordinal and has_nhanes and has_knhanes
    gate_detail = (
        f"rows={len(nb_df)}; binary={has_binary}; ordinal={has_ordinal}; "
        f"NHANES={has_nhanes}; KNHANES={has_knhanes}; figures={len(fig_paths)}"
    )
    surprises = [f"Threshold grid 5–25% step 0.01; {len(fig_paths)} ordinal DCA figures"]

    print("\nDCA summary (head):")
    print(summary_df.head(12).to_string(index=False))

    print_checkpoint("v7.4", touched, hb, ha, summary_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
