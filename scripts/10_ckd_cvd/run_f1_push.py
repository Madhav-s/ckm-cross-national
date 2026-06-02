"""Orchestrator: F1-push experiment (three new strategies only).

Run:
    python scripts/10_ckd_cvd/run_f1_push.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from f1_push.cascaded import run_cascaded  # noqa: E402
from f1_push.constants import N_BOOT, OUT_ROOT, SEED  # noqa: E402
from f1_push.integrity import (  # noqa: E402
    assert_primary_unchanged,
    check_primary_hash_snapshot,
    ensure_dirs,
    seed_everything,
)
from f1_push.load_data import load_cohorts  # noqa: E402
from f1_push.stacked import run_stacked  # noqa: E402
from f1_push.summary import build_comparison, write_summary  # noqa: E402
from f1_push.utility_threshold import run_utility_threshold  # noqa: E402


def main() -> None:
    seed_everything(SEED)
    paths = ensure_dirs()
    snap = check_primary_hash_snapshot(paths["artifacts"])

    print(f"=== F1-push experiment (B={N_BOOT}, seed={SEED}) ===", flush=True)
    print(f"Outputs: {OUT_ROOT}", flush=True)

    cohorts = load_cohorts()

    print("=== Strategy 1: cascaded LR + XGB ===", flush=True)
    cascaded = run_cascaded(cohorts)

    print("=== Strategy 2: utility-optimal thresholds ===", flush=True)
    utility = run_utility_threshold(cohorts)

    print("=== Strategy 3: stacked ensemble ===", flush=True)
    stacked = run_stacked(cohorts)

    print("=== Comparison + SUMMARY ===", flush=True)
    comparison = build_comparison(cascaded, utility, stacked)
    write_summary(comparison)

    assert_primary_unchanged(paths["artifacts"], snap)
    print("=== F1-push complete ===", flush=True)


if __name__ == "__main__":
    main()
