"""Fix v6.3.0 — ECG subclinical CVD data audit and extraction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_3 import file_sha256, hash_file_before_write, print_checkpoint  # noqa: E402
from ecg_audit_v6_3 import run_ecg_availability_audit  # noqa: E402
from hash_guard_v6_3 import ensure_baseline_guard, guard_verdict  # noqa: E402
from paths_v6_3 import (  # noqa: E402
    CODEBOOK_INVENTORY,
    ECG_GATE_MIN_ABNORMAL,
    ECG_GATE_MIN_VALID,
    NHANES_FILES_PY,
    NHANES_MANIFEST,
    NHANES_V6_2,
    OUT_AUDIT,
)

ECG_AVAIL_CSV = OUT_AUDIT / "ecg_availability.csv"
ECG_META_JSON = OUT_AUDIT / "ecg_audit_metadata.json"
ECG_KN_EC_PREFIX_CSV = OUT_AUDIT / "knhanes_ec_prefix_variables.csv"


def main() -> int:
    print("Fix v6.3.0 — ECG SUBLINICAL CVD DATA AUDIT & EXTRACTION")
    ensure_baseline_guard()
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    sources = [
        NHANES_FILES_PY,
        NHANES_MANIFEST,
        NHANES_V6_2,
        CODEBOOK_INVENTORY,
    ]
    print("\nSource files consulted (SHA-256, read-only):")
    for path in sources:
        print(f"  {file_sha256(path)}  {path}")

    OUT_AUDIT.mkdir(parents=True, exist_ok=True)
    audit_df, meta, surprises = run_ecg_availability_audit()

    from ecg_audit_v6_3 import _knhanes_ec_prefix_audit  # noqa: E402

    kn_ec = _knhanes_ec_prefix_audit()

    touched = [ECG_AVAIL_CSV, ECG_META_JSON, ECG_KN_EC_PREFIX_CSV]
    hb = {str(p): hash_file_before_write(p) for p in touched}

    audit_df.to_csv(ECG_AVAIL_CSV, index=False)
    ECG_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    kn_ec.to_csv(ECG_KN_EC_PREFIX_CSV, index=False)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    gate_pass = bool(meta["nhanes_gate_ok"])
    gate_detail = (
        f"NHANES valid ECG >= {ECG_GATE_MIN_VALID} and abnormal >= {ECG_GATE_MIN_ABNORMAL}: "
        f"valid={int(audit_df.loc[audit_df['cohort']=='NHANES','n_valid_ecg'].iloc[0])}, "
        f"abnormal={int(audit_df.loc[audit_df['cohort']=='NHANES','n_ecg_abnormal'].iloc[0])}"
    )
    if meta["skip_ecg_label_augmentation"]:
        surprises.append(
            "ECG label augmentation SKIPPED for v6.3.1+ — proceed with kidney-only Option B labels."
        )

    print("\nECG availability audit:")
    print(audit_df.to_string(index=False))

    print_checkpoint("v6.3.0", touched, hb, ha, audit_df, gate_pass, gate_detail, surprises)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
