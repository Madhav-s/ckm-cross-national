"""ECG subclinical CVD data audit for Fix v6.3.0.

NHANES 2017–March 2020 pre-pandemic cycle: no ECG examination component was
released (CDC examination data page lists audiometry, BP, BMX, DXA, LUX, oral
health only). Local raw acquisition manifest contains 22 P_*.XPT files with no
ECG/ECX file. KNHANES VIII public files use the EC_ prefix for *employment*
socioeconomic variables (Korean: 종사상지위), not electrocardiography.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyreadstat

from paths_v6_3 import (
    CODEBOOK_INVENTORY,
    DATA_RAW_KNHANES,
    DATA_RAW_NHANES,
    ECG_GATE_MIN_ABNORMAL,
    ECG_GATE_MIN_VALID,
    KNHANES_V6_2,
    NHANES_FILES_PY,
    NHANES_MANIFEST,
    NHANES_V6_2,
    UACR_COL,
)

# Candidate NHANES ECG file names (not present locally; documented for audit)
NHANES_ECG_CANDIDATES = ("P_ECX", "P_ECG", "ECX_J", "ECG_J")

# Minnesota-code component groups requested in v6.3 spec (for documentation)
MINNESOTA_COMPONENTS = (
    "pathologic_q_waves_mc_1_1_1_2",
    "lvh_voltage_mc_3_1_3_3",
    "st_t_abnormalities_mc_4_1_4_2_5_1_5_2",
    "bundle_branch_blocks_mc_7_1_7_2_7_4",
)


def _list_local_nhanes_xpt() -> list[str]:
    if not DATA_RAW_NHANES.exists():
        return []
    return sorted(p.name for p in DATA_RAW_NHANES.glob("*.XPT"))


def _manifest_files() -> list[str]:
    if not NHANES_MANIFEST.exists():
        return []
    out = []
    for line in NHANES_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                out.append(parts[1])
    return out


def _knhanes_ec_prefix_audit() -> pd.DataFrame:
    rows = []
    for sav in sorted(DATA_RAW_KNHANES.glob("*_all.sav")):
        meta = pyreadstat.read_sav(str(sav), metadataonly=True)[1]
        ec_cols = [c for c in meta.column_names if c.startswith("EC_")]
        for col in ec_cols:
            label = meta.column_names_to_labels.get(col, "")
            rows.append(
                {
                    "file": sav.name,
                    "variable": col,
                    "label_ko": label,
                    "is_ecg_related": False,
                    "note": "EC_ prefix = employment/socioeconomic in KNHANES VIII, not ECG",
                }
            )
    return pd.DataFrame(rows)


def _processed_ecg_columns(path: Path) -> list[str]:
    if not path.exists():
        return []
    cols = pd.read_parquet(path).columns
    keys = ("ecg", "ecx", "minnesota", "lvh", "qrs", "bundle_branch")
    return [c for c in cols if any(k in c.lower() for k in keys)]


def run_ecg_availability_audit() -> tuple[pd.DataFrame, dict, list[str]]:
    """Return availability table, metadata dict, and surprise strings."""
    surprises: list[str] = []

    local_xpt = _list_local_nhanes_xpt()
    manifest = _manifest_files()
    ecg_in_manifest = [f for f in manifest if any(k in f.upper() for k in ("ECG", "ECX"))]
    nhanes_ecg_cols = _processed_ecg_columns(NHANES_V6_2)
    knhanes_ecg_cols = _processed_ecg_columns(KNHANES_V6_2)

    kn_ec = _knhanes_ec_prefix_audit()
    if len(kn_ec):
        surprises.append(
            f"KNHANES EC_* variables ({len(kn_ec)} across SAV files) are employment codes, "
            "not electrocardiography — cannot harmonize Minnesota codes."
        )

    if not ecg_in_manifest and not any(
        any(c in x.upper() for c in ("ECG", "ECX")) for x in local_xpt
    ):
        surprises.append(
            "NHANES 2017–March 2020: no ECG/ECX .XPT in local manifest or raw directory; "
            "CDC pre-pandemic examination data release includes no ECG component."
        )

    nhanes = pd.read_parquet(NHANES_V6_2) if NHANES_V6_2.exists() else pd.DataFrame()
    knhanes = pd.read_parquet(KNHANES_V6_2) if KNHANES_V6_2.exists() else pd.DataFrame()

    n_nhanes = int(len(nhanes))
    n_knhanes = int(len(knhanes))
    n_kn_uacr = int(((knhanes["age"] >= 20) & knhanes[UACR_COL].notna()).sum()) if len(knhanes) else 0

    rows = [
        {
            "cohort": "NHANES",
            "n_total": n_nhanes,
            "n_valid_ecg": 0,
            "n_ecg_abnormal": 0,
            "prevalence_abnormal": 0.0,
            "ecg_available": False,
            "source": "none — ECG not collected/released for 2017–Mar 2020 pre-pandemic cycle",
        },
        {
            "cohort": "KNHANES",
            "n_total": n_kn_uacr,
            "n_valid_ecg": 0,
            "n_ecg_abnormal": 0,
            "prevalence_abnormal": 0.0,
            "ecg_available": False,
            "source": "none — no ECG variables in VIII public SAV files; EC_* = employment",
        },
    ]
    audit_df = pd.DataFrame(rows)

    nhanes_gate_ok = (
        int(audit_df.loc[audit_df["cohort"] == "NHANES", "n_valid_ecg"].iloc[0]) >= ECG_GATE_MIN_VALID
        and int(audit_df.loc[audit_df["cohort"] == "NHANES", "n_ecg_abnormal"].iloc[0])
        >= ECG_GATE_MIN_ABNORMAL
    )

    meta = {
        "nhanes_local_xpt_count": len(local_xpt),
        "nhanes_ecg_candidates_present": [],
        "nhanes_manifest_ecg_files": ecg_in_manifest,
        "nhanes_processed_ecg_columns": nhanes_ecg_cols,
        "knhanes_processed_ecg_columns": knhanes_ecg_cols,
        "knhanes_ec_prefix_variable_count": len(kn_ec),
        "minnesota_components_sought": list(MINNESOTA_COMPONENTS),
        "nhanes_gate_ok": nhanes_gate_ok,
        "skip_ecg_label_augmentation": not nhanes_gate_ok,
    }
    return audit_df, meta, surprises
