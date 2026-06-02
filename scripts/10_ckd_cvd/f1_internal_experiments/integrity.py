"""Hash snapshot guardrail — primary outputs must not change."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from f1_internal_experiments.constants import EXCLUDED_PRIMARY_SUBDIRS, OUT_ROOT, ROOT


def _iter_primary_files() -> list[Path]:
    primary_root = ROOT / "outputs" / "ckd_cvd"
    files: list[Path] = []
    for p in sorted(primary_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(primary_root)
        if rel.parts and rel.parts[0] in EXCLUDED_PRIMARY_SUBDIRS:
            continue
        files.append(p)
    return files


def ensure_dirs() -> dict[str, Path]:
    paths = {
        "root": OUT_ROOT,
        "artifacts": OUT_ROOT / "_artifacts",
        "exp1": OUT_ROOT / "exp1_cluster_sampling",
        "exp2": OUT_ROOT / "exp2_smote_nc",
        "exp3": OUT_ROOT / "exp3_test_set_reduction",
        "exp4": OUT_ROOT / "exp4_cost_sensitive",
        "exp5": OUT_ROOT / "exp5_balanced_rf",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def seed_everything(seed: int) -> None:
    import random

    import numpy as np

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


def check_primary_hash_snapshot(artifacts_dir: Path) -> Path:
    rows: list[dict[str, Any]] = []
    for p in _iter_primary_files():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(
            {
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "sha256": h,
                "size": p.stat().st_size,
            }
        )
    snap = artifacts_dir / "primary_hash_snapshot_before.csv"
    pd.DataFrame(rows).to_csv(snap, index=False)
    return snap


def assert_primary_unchanged(artifacts_dir: Path, snapshot_path: Path) -> None:
    before = pd.read_csv(snapshot_path)
    before_map = {r["path"]: r["sha256"] for _, r in before.iterrows()}
    after_rows: list[dict[str, Any]] = []
    for p in _iter_primary_files():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        after_rows.append({"path": rel, "sha256": h, "size": p.stat().st_size})
    after_df = pd.DataFrame(after_rows)
    after_df.to_csv(artifacts_dir / "primary_hash_snapshot_after.csv", index=False)

    diffs: list[dict[str, str]] = []
    after_map = {r["path"]: r["sha256"] for _, r in after_df.iterrows()}
    for path, h_before in before_map.items():
        h_after = after_map.get(path)
        if h_after is None:
            diffs.append({"path": path, "status": "deleted"})
        elif h_after != h_before:
            diffs.append({"path": path, "status": "modified"})
    for path in after_map.keys() - before_map.keys():
        diffs.append({"path": path, "status": "added"})

    diff_path = artifacts_dir / "primary_diff.csv"
    pd.DataFrame(diffs).to_csv(diff_path, index=False)
    if diffs:
        raise RuntimeError(
            f"Primary outputs changed during f1_internal_experiments. "
            f"See {diff_path} ({len(diffs)} entries)."
        )
    print("[integrity] All primary outputs unchanged.", flush=True)
