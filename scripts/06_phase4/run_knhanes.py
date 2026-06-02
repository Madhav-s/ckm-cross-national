"""KNHANES Phase 4 internal validation.

Run:
    python scripts/06_phase4/run_knhanes.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))

from phase4_runner import DatasetConfig, run_phase4  # noqa: E402

KNHANES_CONFIG = DatasetConfig(
    name="KNHANES",
    parquet="knhanes_processed.parquet",
    id_col="ID",
    weight_col="wt_itvex_3yr",
    split_seed_key="knhanes_split_seed",
    output_prefix="knhanes",
    mi_dataset_label="KNHANES_VIII_2019_2021",
    report_filename="KNHANES_PHASE4_REPORT.md",
    is_study_anchor=False,
)


def main() -> None:
    run_phase4(KNHANES_CONFIG)


if __name__ == "__main__":
    main()
