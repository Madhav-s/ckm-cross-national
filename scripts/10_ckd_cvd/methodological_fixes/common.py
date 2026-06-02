"""Shared scaffolding for the methodological_fixes pass.

Provides:
- ROOT / FIXES_ROOT paths
- seed_everything(SEED=42)
- ensure_dirs() with all subpackage subdirs
- check_primary_hash_snapshot / assert_primary_unchanged guardrail
- load_cohorts() returning a dict with df, outcomes, train_idx, test_idx, sw_test, sw_train, design columns
- get_primary_lr_predictions(cohort, outcome) loading from outputs/ckd_cvd/predictions/
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FIXES_ROOT = ROOT / "outputs" / "ckd_cvd" / "methodological_fixes"

sys.path.insert(0, str(ROOT / "scripts" / "06_phase4"))
sys.path.insert(0, str(ROOT / "scripts" / "08_phase6"))
sys.path.insert(0, str(ROOT / "scripts" / "10_ckd_cvd"))
sys.path.insert(0, str(ROOT / "scripts" / "03_harmonization"))

SEED = 42
N_BOOT = 2000
OUTCOMES = ["ckd_lab", "cvd", "stage4_ckm"]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_dirs() -> dict[str, Path]:
    paths = {
        "root": FIXES_ROOT,
        "cystatin_c": FIXES_ROOT / "cystatin_c",
        "knhanes_self_report": FIXES_ROOT / "knhanes_self_report",
        "knhanes_sr_predictions": FIXES_ROOT / "knhanes_self_report" / "predictions",
        "calibration": FIXES_ROOT / "calibration",
        "calibration_preds": FIXES_ROOT / "calibration" / "predictions_calibrated",
        "calibration_plots": FIXES_ROOT / "calibration" / "calibration_plots",
        "psu_bootstrap": FIXES_ROOT / "psu_bootstrap",
        "cvd_subtypes": FIXES_ROOT / "cvd_subtypes",
        "subgroups": FIXES_ROOT / "subgroups",
        "tables": FIXES_ROOT / "tables",
        "figures": FIXES_ROOT / "figures",
        "artifacts": FIXES_ROOT / "_artifacts",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def write_readme() -> None:
    text = (
        "# Methodological Fixes Pass\n\n"
        "Sensitivity / fixes pass on top of the CKD/CVD pipeline. **Not** pre-registered;\n"
        "**does not** alter pre-registered primary outcomes or any file outside this directory.\n\n"
        "Layout:\n"
        "- `cystatin_c/` — Fix 1: cystatin C availability audit (Branch C abort)\n"
        "- `knhanes_self_report/` — Fix 2: cross-national self-report CKD (Branch A)\n"
        "- `calibration/` — Fix 3: isotonic / Platt recalibration\n"
        "- `psu_bootstrap/` — Fix 4: PSU-level bootstrap sensitivity\n"
        "- `cvd_subtypes/` — Fix 5: CVD subtype-stratified prediction\n"
        "- `subgroups/` — Fix 6: expanded subgroup reporting with global FDR\n"
        "- `tables/` — S-FIX-1 … S-FIX-10 supplementary tables\n"
        "- `figures/` — F-FIX-1 … F-FIX-6 supplementary figures\n"
        "- `_artifacts/` — hash snapshots and integrity audit\n"
    )
    (FIXES_ROOT / "README.md").write_text(text, encoding="utf-8")


def _iter_primary_files() -> list[Path]:
    primary_root = ROOT / "outputs" / "ckd_cvd"
    files = []
    for p in sorted(primary_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(primary_root)
        # exclude the methodological_fixes subtree and supplementary_ml (already isolated)
        first = rel.parts[0] if rel.parts else ""
        if first in {"methodological_fixes", "supplementary_ml"}:
            continue
        files.append(p)
    return files


def check_primary_hash_snapshot(paths: dict[str, Path]) -> Path:
    rows = []
    for p in _iter_primary_files():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(
            {
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "sha256": h,
                "size": p.stat().st_size,
            }
        )
    snap = paths["artifacts"] / "primary_hash_snapshot_before.csv"
    pd.DataFrame(rows).to_csv(snap, index=False)
    return snap


def assert_primary_unchanged(paths: dict[str, Path], snapshot_path: Path) -> None:
    before = pd.read_csv(snapshot_path)
    before_map = {r["path"]: r["sha256"] for _, r in before.iterrows()}
    after_rows = []
    for p in _iter_primary_files():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        after_rows.append({"path": rel, "sha256": h, "size": p.stat().st_size})
    after_df = pd.DataFrame(after_rows)
    after_df.to_csv(paths["artifacts"] / "primary_hash_snapshot_after.csv", index=False)

    after_map = {r["path"]: r["sha256"] for _, r in after_df.iterrows()}
    diffs: list[dict[str, Any]] = []
    for path, h_before in before_map.items():
        h_after = after_map.get(path)
        if h_after is None:
            diffs.append({"path": path, "status": "deleted"})
        elif h_after != h_before:
            diffs.append({"path": path, "status": "modified"})
    for path in after_map.keys() - before_map.keys():
        diffs.append({"path": path, "status": "added"})

    diff_path = paths["artifacts"] / "primary_diff.csv"
    pd.DataFrame(diffs).to_csv(diff_path, index=False)
    if diffs:
        raise RuntimeError(
            f"Primary outputs changed during methodological_fixes pass. "
            f"See {diff_path} ({len(diffs)} differing entries)."
        )
    print("[integrity] All primary outputs unchanged.", flush=True)


def load_cohorts() -> dict[str, dict[str, Any]]:
    """Load both cohorts with shared scaffolding: df, outcomes, split, weights, design cols."""
    from outcome_definitions import construct_outcomes
    from phase4_runner import _weights, load_primary_split_indices
    from run_knhanes import KNHANES_CONFIG
    from run_nhanes import NHANES_CONFIG
    from design_bootstrap import DESIGN_MAP

    configs = {"nhanes": NHANES_CONFIG, "knhanes": KNHANES_CONFIG}
    out: dict[str, dict[str, Any]] = {}
    for prefix, cfg in configs.items():
        df = pd.read_parquet(ROOT / "data" / "processed" / cfg.parquet)
        outcomes = construct_outcomes(df, cohort=cfg.name)
        train_idx, test_idx = load_primary_split_indices(cfg, df)
        sw_test = _weights(cfg, df, test_idx, weighted=True)
        sw_train = _weights(cfg, df, train_idx, weighted=True)
        design = DESIGN_MAP[prefix]
        out[prefix] = {
            "cfg": cfg,
            "df": df,
            "outcomes": outcomes,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "sw_test": sw_test,
            "sw_train": sw_train,
            "stratum": df.iloc[test_idx][design.stratum_col].to_numpy(),
            "psu": df.iloc[test_idx][design.psu_col].astype(str).to_numpy(),
        }
    return out


def primary_predictions_path(cohort: str, outcome: str) -> Path:
    return ROOT / "outputs" / "ckd_cvd" / "predictions" / f"{cohort}_{outcome}_logistic_regression.csv"


def load_primary_lr_predictions(cohort: str, outcome: str) -> pd.DataFrame:
    return pd.read_csv(primary_predictions_path(cohort, outcome))


def load_hp_params(cohort: str, model: str = "logistic_regression", *, weighted: bool = False) -> dict[str, Any]:
    """Load the saved hyperparameter selections used by primary LR.

    Reads outputs/phase4_internal/<cohort>_hyperparameter_selections.csv which has columns
    [dataset, model, registry, weight_spec, best_params_json]. Returns sensible default
    {"C": 1.0} if absent.
    """
    import json

    hp_path = ROOT / "outputs" / "phase4_internal" / f"{cohort}_hyperparameter_selections.csv"
    if not hp_path.exists():
        return {"C": 1.0}
    hp = pd.read_csv(hp_path)
    target_ws = "weighted" if weighted else "unweighted"
    sub = hp[(hp["model"] == model) & (hp["weight_spec"] == target_ws)]
    if sub.empty:
        return {"C": 1.0}
    try:
        return json.loads(sub.iloc[0]["best_params_json"])
    except (KeyError, json.JSONDecodeError):
        return {"C": 1.0}


COHORT_NAMES = {"nhanes": "NHANES", "knhanes": "KNHANES"}
