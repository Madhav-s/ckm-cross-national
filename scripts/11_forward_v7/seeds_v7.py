"""Locked seeds for forward_v7 (v3 verified + cal holdout aliases)."""

from __future__ import annotations

import json

from paths_v7 import DIABETIC_CAL_SEED_OFFSET, VERIFIED_SEEDS


def load_seeds_v7() -> dict:
    with VERIFIED_SEEDS.open(encoding="utf-8") as fh:
        seeds = json.load(fh)
    seeds["knhanes_cal_holdout_seed"] = seeds["bootstrap_seed"]
    seeds["diabetic_cal_seed"] = seeds["bootstrap_seed"] + DIABETIC_CAL_SEED_OFFSET
    return seeds
