"""D6 - assemble the final joint data dictionary.

Loads the current `data_dictionary.csv`, sorts by `set` then `variable`
(stable order within each set), and writes the result to
`data/processed/joint_data_dictionary.csv`.

The output preserves the user-requested column order:
    variable, set, nhanes_source, knhanes_source, unit, recode_rule, notes

A short manifest is printed at the end summarizing counts per set.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DICTIONARY = ROOT / "data_dictionary.csv"
OUT = ROOT / "data" / "processed" / "joint_data_dictionary.csv"


SET_ORDER = ["id", "survey_design", "A", "B", "audit"]


def main() -> None:
    dd = pd.read_csv(DATA_DICTIONARY)
    expected_cols = [
        "variable",
        "set",
        "nhanes_source",
        "knhanes_source",
        "unit",
        "recode_rule",
        "notes",
    ]
    missing_cols = [c for c in expected_cols if c not in dd.columns]
    if missing_cols:
        raise RuntimeError(f"data_dictionary.csv missing columns: {missing_cols}")
    dd = dd[expected_cols].copy()

    # Stable sort with custom set order
    dd["__set_rank"] = dd["set"].apply(
        lambda s: SET_ORDER.index(s) if s in SET_ORDER else len(SET_ORDER)
    )
    dd = dd.sort_values(["__set_rank", "variable"], kind="mergesort")
    dd = dd.drop(columns=["__set_rank"])
    dd.to_csv(OUT, index=False)

    print(f"D6: joint data dictionary written to {OUT.relative_to(ROOT)}")
    by_set = dd["set"].value_counts().reindex(SET_ORDER).fillna(0).astype(int)
    print("D6: counts per set:")
    for s, n in by_set.items():
        print(f"  {s}: {n}")
    print(f"D6: total rows = {len(dd)}")


if __name__ == "__main__":
    main()
