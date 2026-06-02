"""Orchestrate forward v2 pipeline end-to-end."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent


def run(name: str) -> None:
    path = SCRIPTS / name
    print(f"\n=== {name} ===")
    subprocess.run([sys.executable, str(path)], check=True, cwd=str(ROOT))


def main() -> int:
    run("freeze_baseline.py")
    run("verify_codebook.py")
    run("enrich_processed.py")
    run("run_splits.py")
    run("run_leakage_audit.py")

    # Lock Set B v2
    sys.path.insert(0, str(SCRIPTS))
    from data_io import load_cohort  # noqa: E402
    from prep_features import lock_set_b_v2  # noqa: E402

    lock_set_b_v2(load_cohort("NHANES"), load_cohort("KNHANES"))

    run("run_ordinal_models.py")
    run("run_binary_secondary.py")
    run("run_transport_v2.py")
    run("run_calibration_v2.py")
    run("run_dca_v2.py")
    run("run_psu_bootstrap.py")
    run("run_manuscript_tables_v2.py")

    ndi = ROOT / "scripts" / "12_ndi_mortality"
    for name in ("merge_mortality.py", "run_cox_cvd_mortality.py", "run_causal_ras.py"):
        print(f"\n=== 12_ndi_mortality/{name} ===")
        subprocess.run([sys.executable, str(ndi / name)], check=False, cwd=str(ROOT))

    print("\nForward v2 pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
