"""Locked seeds for forward_v5 (v3 verified + cal holdout = bootstrap_seed)."""

from __future__ import annotations

import json

from paths_v5 import VERIFIED_SEEDS


def load_seeds_v5() -> dict:
    with VERIFIED_SEEDS.open(encoding="utf-8") as fh:
        seeds = json.load(fh)
    # v5 spec: KNHANES recalibration holdout uses bootstrap_seed (20260532)
    seeds["knhanes_cal_holdout_seed"] = seeds["bootstrap_seed"]
    return seeds
