"""Orchestrator for CKD/CVD extension phases B–G.

Run:
    python scripts/10_ckd_cvd/run_all.py
    python scripts/10_ckd_cvd/run_all.py --from evaluation
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "10_ckd_cvd"

STEPS = [
    ("descriptive", "run_phase_b_descriptive.py"),
    ("models", "run_ckd_cvd_models.py"),
    ("evaluation", "run_ckd_cvd_evaluation.py"),
    ("transport", "run_ckd_cvd_transport.py"),
    ("comparative", "run_comparative_stage4.py"),
    ("dca", "run_ckd_cvd_dca.py"),
    ("summary", "run_logreg_summary.py"),
    ("report", "run_ckd_cvd_report.py"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--from",
        dest="start",
        choices=[s[0] for s in STEPS],
        default="descriptive",
        help="Start at this phase (skip earlier steps)",
    )
    args = ap.parse_args()
    start_idx = next(i for i, (name, _) in enumerate(STEPS) if name == args.start)

    for name, script in STEPS[start_idx:]:
        path = SCRIPTS / script
        print(f"\n=== {name} ===", flush=True)
        rc = subprocess.call([sys.executable, str(path)], cwd=str(ROOT))
        if rc != 0:
            raise SystemExit(f"Failed at phase {name} (exit {rc})")

    print("\nAll CKD/CVD phases complete.", flush=True)


if __name__ == "__main__":
    main()
