"""NHANES Phase 4 internal validation.

Run:
    python scripts/06_phase4/run_nhanes.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

from phase4_runner import DatasetConfig, run_phase4  # noqa: E402

NHANES_CONFIG = DatasetConfig(
    name="NHANES",
    parquet="nhanes_processed.parquet",
    id_col="SEQN",
    weight_col="WTMECPRP",
    split_seed_key="nhanes_split_seed",
    output_prefix="nhanes",
    mi_dataset_label="NHANES_2017_2020",
    report_filename="NHANES_PHASE4_REPORT.md",
    is_study_anchor=True,
)


def main() -> None:
    run_phase4(NHANES_CONFIG)


if __name__ == "__main__":
    main()
