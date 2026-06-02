"""Locked seeds for forward_v6 (v3 verified + cal holdout = bootstrap_seed)."""

from __future__ import annotations

import json

from paths_v6 import VERIFIED_SEEDS


def load_seeds_v6() -> dict:
    with VERIFIED_SEEDS.open(encoding="utf-8") as fh:
        seeds = json.load(fh)
    seeds["knhanes_cal_holdout_seed"] = seeds["bootstrap_seed"]
    return seeds
