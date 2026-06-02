"""67/33 stratified splits on ckm_stage for forward v2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_cohort  # noqa: E402
from paths import OUT_SPLITS, ROOT as PROOT


def _load_seeds() -> dict:
    with (PROOT / "seeds.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)["forward_v2"]


def make_split(y: pd.Series, seed: int, test_size: float = 1.0 / 3.0) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    idx = np.arange(len(y))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(idx, y.astype(int)))
    return train_idx, test_idx


def main() -> int:
    seeds = _load_seeds()
    OUT_SPLITS.mkdir(parents=True, exist_ok=True)
    for cohort, seed_key in (("NHANES", "nhanes_ordinal_split_seed"), ("KNHANES", "knhanes_ordinal_split_seed")):
        df = load_cohort(cohort)
        y = df["ckm_stage"].dropna()
        valid = df.index[df["ckm_stage"].notna()]
        sub = df.loc[valid]
        train_idx, test_idx = make_split(sub["ckm_stage"], seeds[seed_key])
        out = pd.DataFrame(
            {
                "index": sub.index.to_numpy(),
                "split": ["train"] * len(train_idx) + ["test"] * len(test_idx),
            }
        )
        order = np.concatenate([train_idx, test_idx])
        out = pd.DataFrame({"row_idx": order, "split": ["train"] * len(train_idx) + ["test"] * len(test_idx)})
        path = OUT_SPLITS / f"split_indices_{cohort.lower()}_ordinal.csv"
        full = sub.reset_index(drop=True)
        split_col = np.array(["train"] * len(full))
        split_col[test_idx] = "test"
        pd.DataFrame({"split": split_col}).to_csv(path, index=False)
        np.savez(
            OUT_SPLITS / f"split_{cohort.lower()}_ordinal.npz",
            train_idx=train_idx,
            test_idx=test_idx,
        )
        print(f"{cohort}: train={len(train_idx)} test={len(test_idx)} stage dist test={sub.iloc[test_idx]['ckm_stage'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
