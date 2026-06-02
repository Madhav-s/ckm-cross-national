"""Orchestrate forward v3 pipeline (Fixes 0-4, 6; Fix 5 skipped)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]


def run(name: str) -> None:
    path = SCRIPTS / name
    print(f"\n=== {name} ===")
    subprocess.run([sys.executable, str(path)], check=True, cwd=str(ROOT))


def main() -> int:
    steps = [
        "run_fix0_reproduce.py",
        "run_native_vs_harmonized.py",
        "run_ordinal_comparison_v3.py",
        "run_fix3_missingness.py",
        "run_fix4_sensitivity.py",
        "run_fix6_final.py",
    ]
    for step in steps:
        run(step)
    print("\nForward v3 pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
