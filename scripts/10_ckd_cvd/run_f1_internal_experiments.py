"""Orchestrator: F1 internal experiments (NHANES CKD-lab only).

Run:
    python scripts/10_ckd_cvd/run_f1_internal_experiments.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))

from f1_internal_experiments.compare_all import compare_all  # noqa: E402
from f1_internal_experiments.constants import OUT_ROOT, SEED  # noqa: E402
from f1_internal_experiments.exp1_cluster_sampling import run_exp1  # noqa: E402
from f1_internal_experiments.exp2_smote_nc import run_exp2  # noqa: E402
from f1_internal_experiments.exp3_test_set_reduction import run_exp3  # noqa: E402
from f1_internal_experiments.exp4_cost_sensitive import run_exp4  # noqa: E402
from f1_internal_experiments.exp5_balanced_rf import run_exp5  # noqa: E402
from f1_internal_experiments.integrity import (  # noqa: E402
    assert_primary_unchanged,
    check_primary_hash_snapshot,
    ensure_dirs,
    seed_everything,
)
from f1_internal_experiments.load_data import load_nhanes_ckd_lab  # noqa: E402


def main() -> None:
    seed_everything(SEED)
    paths = ensure_dirs()
    snap = check_primary_hash_snapshot(paths["artifacts"])

    print(f"=== F1 internal experiments (seed={SEED}) ===", flush=True)
    print(f"Outputs: {OUT_ROOT}", flush=True)

    bundle = load_nhanes_ckd_lab()

    print("=== Experiment 1: cluster PSU sampling ===", flush=True)
    exp1 = run_exp1(bundle)

    print("=== Experiment 2: SMOTE-NC ===", flush=True)
    exp2 = run_exp2(bundle)

    print("=== Experiment 3: test-set TN reduction ===", flush=True)
    exp3 = run_exp3()

    print("=== Experiment 4: cost-sensitive LR ===", flush=True)
    exp4 = run_exp4(bundle)

    print("=== Experiment 5: Balanced Random Forest ===", flush=True)
    exp5 = run_exp5(bundle)

    print("=== Combined summary ===", flush=True)
    compare_all(exp1, exp2, exp3, exp4, exp5, bundle)

    assert_primary_unchanged(paths["artifacts"], snap)
    print("=== F1 internal experiments complete ===", flush=True)


if __name__ == "__main__":
    main()
