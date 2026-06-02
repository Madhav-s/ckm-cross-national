"""Orchestrate manuscript CI production and table/figure generation.

Run:
    python scripts/10_ckd_cvd/run_manuscript_production.py
    python scripts/10_ckd_cvd/run_manuscript_production.py --step 1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "10_ckd_cvd"


def _run(script: str, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SCRIPTS / script)] + (extra or [])
    print(f">>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--step",
        choices=["1", "2", "3", "4", "5", "6", "all"],
        default="all",
        help="1=naive_weighted CIs, 2=tables, 3=figures, 4=key findings, 5=all post-CI, 6=alias all",
    )
    args = ap.parse_args()
    step = "all" if args.step == "6" else args.step

    if step in ("1", "all"):
        _run("run_naive_weighted_bootstrap.py")

    if step in ("2", "all", "5"):
        _run("run_manuscript_tables.py")

    if step in ("3", "all", "5"):
        _run("run_manuscript_figures.py")

    if step in ("4", "all", "5"):
        _run("run_manuscript_key_findings.py")

    print("Manuscript production complete.", flush=True)


if __name__ == "__main__":
    main()
