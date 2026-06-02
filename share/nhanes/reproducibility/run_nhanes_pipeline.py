"""Convenience driver: download NHANES then harmonize.

Run this from the unpacked share bundle root after creating the conda env:

    python run_nhanes_pipeline.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(*args: str) -> None:
    print(f"\n>>> {' '.join(args)}")
    result = subprocess.run(args, cwd=HERE)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> int:
    _run(sys.executable, str(HERE / "scripts" / "01_nhanes_acquisition" / "download_nhanes.py"))
    _run(sys.executable, str(HERE / "scripts" / "03_harmonization" / "nhanes_harmonize.py"))
    print("\nDone. Processed outputs are in data/processed/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
