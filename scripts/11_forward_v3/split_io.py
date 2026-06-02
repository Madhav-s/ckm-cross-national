"""Load frozen v2 ordinal splits."""

from __future__ import annotations

import numpy as np

from paths import V2_SPLITS


def load_v2_split(cohort: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(V2_SPLITS / f"split_{cohort.lower()}_ordinal.npz")
    return z["train_idx"], z["test_idx"]
