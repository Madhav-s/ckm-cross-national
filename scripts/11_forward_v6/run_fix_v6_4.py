"""Fix v6.4 — read-only 5-class vs 4-class comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6 import hash_file_before_write, print_checkpoint  # noqa: E402
from paths_v6 import OUT_SENSITIVITY, OUT_V3, OUT_V6  # noqa: E402
COMPARE_CSV = OUT_SENSITIVITY / "class_compare.csv"


def _read_v3_5class() -> list[dict]:
    rows = []
    internal = pd.read_csv(OUT_V3 / "fix_v3_4" / "metrics_vs_v3_3.csv")
    boot = pd.read_csv(OUT_V3 / "audit" / "bootstrap_ci.csv")
    transport = pd.read_csv(OUT_V3 / "audit" / "manuscript_tables_audited" / "table4_transport_v3_audited.csv")

    for _, r in internal.iterrows():
        cohort = r["cohort"]
        b = boot[(boot["cohort"] == cohort) & (boot["metric"] == "qwk") & (boot["evaluation"] == "internal")]
        rows.append(
            {
                "label_scheme": "5class",
                "cohort": cohort,
                "evaluation": "internal",
                "variant": "strict",
                "qwk": r["qwk"],
                "qwk_ci_lower": b["ci_lower"].iloc[0] if len(b) else None,
                "qwk_ci_upper": b["ci_upper"].iloc[0] if len(b) else None,
                "within_one_accuracy": r["within_one_accuracy"],
                "spearman_rho": r["spearman_rho"],
                "source": "forward_v3/fix_v3_4/metrics_vs_v3_3.csv",
            }
        )

    for _, r in transport.iterrows():
        if r["variant"] != "strict":
            continue
        rows.append(
            {
                "label_scheme": "5class",
                "cohort": r["target"],
                "evaluation": "transport",
                "variant": r["variant"],
                "qwk": r["qwk"],
                "qwk_ci_lower": None,
                "qwk_ci_upper": None,
                "within_one_accuracy": r["within_one_accuracy"],
                "spearman_rho": r["spearman_rho"],
                "source": "forward_v3/audit/table4_transport_v3_audited.csv",
            }
        )
    return rows


def _read_v6_4class() -> list[dict]:
    rows = []
    internal = pd.read_csv(OUT_V6 / "internal" / "baseline_metrics.csv")
    strict = pd.read_csv(OUT_V6 / "transport" / "strict_metrics.csv")
    recal = pd.read_csv(OUT_V6 / "transport" / "recalibrated_metrics.csv")

    for _, r in internal.iterrows():
        rows.append(
            {
                "label_scheme": "4class",
                "cohort": r["cohort"],
                "evaluation": r["evaluation"],
                "variant": r.get("recalibration", "none"),
                "qwk": r["qwk"],
                "qwk_ci_lower": r.get("qwk_ci_lower"),
                "qwk_ci_upper": r.get("qwk_ci_upper"),
                "within_one_accuracy": r["within_one_accuracy"],
                "spearman_rho": r["spearman_rho"],
                "source": "forward_v6/internal/baseline_metrics.csv",
            }
        )
    for df, src in ((strict, "strict_metrics.csv"), (recal, "recalibrated_metrics.csv")):
        for _, r in df.iterrows():
            rows.append(
                {
                    "label_scheme": "4class",
                    "cohort": r["cohort"],
                    "evaluation": r["evaluation"],
                    "variant": r.get("recalibration", "none"),
                    "qwk": r["qwk"],
                    "qwk_ci_lower": r.get("qwk_ci_lower"),
                    "qwk_ci_upper": r.get("qwk_ci_upper"),
                    "within_one_accuracy": r["within_one_accuracy"],
                    "spearman_rho": r["spearman_rho"],
                    "source": f"forward_v6/transport/{src}",
                }
            )
    return rows


def main() -> int:
    print("Fix v6.4 — SENSITIVITY: 5-class vs 4-class (read-only)")
    OUT_SENSITIVITY.mkdir(parents=True, exist_ok=True)

    rows = _read_v3_5class() + _read_v6_4class()
    df = pd.DataFrame(rows)

    touched = [COMPARE_CSV]
    hb = {str(COMPARE_CSV): hash_file_before_write(COMPARE_CSV)}
    df.to_csv(COMPARE_CSV, index=False)
    ha = {str(COMPARE_CSV): hash_file_before_write(COMPARE_CSV)}

    summary = df[["label_scheme", "cohort", "evaluation", "qwk", "within_one_accuracy"]]

    print_checkpoint(
        "v6.4",
        touched,
        hb,
        ha,
        summary,
        True,
        "Side-by-side 5-class (v3 frozen) vs 4-class (v6) — no retraining",
        [],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
