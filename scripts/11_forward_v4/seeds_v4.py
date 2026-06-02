"""Locked seeds for forward_v4 (v3.4-comparable + v4-only cal holdout)."""

from __future__ import annotations

import json

from paths_v4 import ROOT, VERIFIED_SEEDS

# v4-only; does not modify seeds.yaml
KNHANES_CAL_HOLDOUT_SEED = 20260534


def load_seeds_v4() -> dict:
    with VERIFIED_SEEDS.open(encoding="utf-8") as fh:
        seeds = json.load(fh)
    seeds["knhanes_cal_holdout_seed"] = KNHANES_CAL_HOLDOUT_SEED
    return seeds
