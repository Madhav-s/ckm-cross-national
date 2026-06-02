"""NHANES 2021–2023 temporal transport variable audit."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "11_forward_v7"))

from paths_v7 import DATA_RAW_NHANES, NHANES_FILES_PY, SET_B_V2  # noqa: E402

# Cycle prefixes that indicate 2021–2023 (August 2021–August 2023) NHANES
TEMPORAL_PREFIXES = ("L_", "N_", "2021", "2022", "2023")
PHLEB_WEIGHT_VARS = ("WTPH2YR", "WTPH4YR", "WTPHRYR")
EXTRA_REQUIRED = ["WTPH2YR"]


def _load_nhanes_files_manifest() -> dict[str, list[str]]:
    spec = importlib.util.spec_from_file_location("nhanes_files", NHANES_FILES_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.NHANES_FILES


def audit_temporal_availability() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return audit dataframe, missing files list, missing variables list."""
    manifest = _load_nhanes_files_manifest()
    set_b = pd.read_csv(SET_B_V2)["feature"].tolist() if SET_B_V2.exists() else []

    raw_files: list[str] = []
    if DATA_RAW_NHANES.exists():
        raw_files = [p.name for p in DATA_RAW_NHANES.iterdir() if p.suffix.lower() == ".xpt"]

    temporal_files = [
        f for f in raw_files if any(p in f.upper() for p in ("L_", "N_")) or any(y in f for y in ("2021", "2022", "2023"))
    ]

    rows = []
    missing_files = []
    missing_vars: list[str] = []

    for xpt_name, vars_needed in manifest.items():
        temporal_candidates = [
            xpt_name.replace("P_", "L_") + ".XPT",
            xpt_name.replace("P_", "N_") + ".XPT",
        ]
        found = [c for c in temporal_candidates if c in raw_files or c.replace(".XPT", ".xpt") in raw_files]
        present = len(temporal_files) > 0 and len(found) > 0
        if not present:
            missing_files.append(xpt_name)
        rows.append(
            {
                "xpt_component": xpt_name,
                "temporal_file_found": present,
                "candidate_files": ";".join(found) if found else "",
                "n_variables_required": len(vars_needed),
                "status": "present" if present else "missing",
            }
        )

    for w in EXTRA_REQUIRED:
        rows.append(
            {
                "xpt_component": "PHLEBOTOMY_WEIGHT",
                "temporal_file_found": False,
                "candidate_files": "",
                "n_variables_required": 1,
                "status": "missing" if not temporal_files else "unknown_until_harmonized",
            }
        )
        if not temporal_files:
            missing_vars.append(w)

    audit_df = pd.DataFrame(rows)
    if not temporal_files:
        missing_files = list(manifest.keys()) + ["temporal_cycle_xpts"]
    return audit_df, missing_files, missing_vars


def temporal_data_available() -> bool:
    if not DATA_RAW_NHANES.exists():
        return False
    raw = [p.name for p in DATA_RAW_NHANES.iterdir() if p.suffix.lower() == ".xpt"]
    return any(f.upper().startswith(("L_", "N_")) for f in raw)
