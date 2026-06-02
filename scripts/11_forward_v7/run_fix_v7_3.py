"""Fix v7.3 — NHANES 2021–2023 temporal transport (audit-first)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v7 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v7 import guard_verdict  # noqa: E402
from paths_v7 import OUT_TEMPORAL  # noqa: E402
from temporal_audit_v7 import audit_temporal_availability, temporal_data_available  # noqa: E402

AUDIT_CSV = OUT_TEMPORAL / "variable_availability_audit.csv"
STOP_REPORT = OUT_TEMPORAL / "STOP_REPORT.md"


def main() -> int:
    print("Fix v7.3 — NHANES 2021–2023 TEMPORAL TRANSPORT")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    OUT_TEMPORAL.mkdir(parents=True, exist_ok=True)
    touched = [AUDIT_CSV, STOP_REPORT]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    audit_df, missing_files, missing_vars = audit_temporal_availability()
    audit_df.to_csv(AUDIT_CSV, index=False)

    data_ok = temporal_data_available()
    surprises = []

    if not data_ok:
        stop_text = (
            "# Temporal Transport STOP\n\n"
            "NHANES 2021–2023 cycle raw XPT files not found under `data/raw/nhanes/`.\n\n"
            "## Missing components\n\n"
            + "\n".join(f"- {m}" for m in missing_files[:30])
            + "\n\n## Missing / unverified variables\n\n"
            + "\n".join(f"- {v}" for v in missing_vars)
            + "\n\n## Required for temporal transport\n\n"
            "- L_/N_ cycle XPT files mirroring P_ manifest in `nhanes_files.py`\n"
            "- Phlebotomy weight (`WTPH2YR`) for fasting subsample prevalence\n"
            "- Harmonization path for 2021–2023 (not implemented until data present)\n"
        )
        STOP_REPORT.write_text(stop_text, encoding="utf-8")
        gate_pass = False
        gate_detail = "STOP — 2021–2023 NHANES raw data unavailable; harmonization not run"
        surprises.append("Expected STOP: repo contains P-cycle (2017–Mar 2020) only")
    else:
        STOP_REPORT.write_text("# Data present — temporal harmonization not yet wired in v7.3\n", encoding="utf-8")
        gate_pass = False
        gate_detail = "Temporal XPTs detected but harmonization module not implemented in v7.3 minimal scope"
        surprises.append("Raw files found; implement harmonize_nhanes_2021_2023.py in follow-up")

    ha = {str(p): hash_file_before_write(p) for p in touched}

    print("\nVariable availability audit:")
    print(audit_df.to_string(index=False))

    print_checkpoint("v7.3", touched, hb, ha, audit_df, gate_pass, gate_detail, surprises)
    return 0 if data_ok and gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
