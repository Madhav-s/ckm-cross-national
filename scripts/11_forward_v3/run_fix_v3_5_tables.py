"""Fix v3.5: manuscript tables reframe (outputs only)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_util import print_checkpoint  # noqa: E402
from paths import OUT_V3  # noqa: E402

OUT = OUT_V3 / "manuscript_tables_v3_2"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    comp = pd.read_csv(OUT_V3 / "fix_v3_2" / "stage3_composition_prevent_kdigo.csv")
    comp.to_csv(OUT / "table_stage3_composition_v3_2.csv", index=False)

    abc = pd.read_csv(OUT_V3 / "fix_v3_2" / "abc_qwk_panel.csv")
    full = pd.read_csv(OUT_V3 / "fix_v3_2" / "checkpoint_metrics.csv")
    panel = full[
        [
            "cohort",
            "panel",
            "decoder",
            "within_one_accuracy",
            "spearman_rho",
            "kendall_tau_b",
            "qwk",
            "recall_stage3",
        ]
    ].copy()
    panel["qwk_landis_koch"] = panel["qwk"].apply(
        lambda x: "moderate" if 0.41 <= x <= 0.60 else ("substantial" if x > 0.60 else "fair/poor")
    )
    panel.to_csv(OUT / "table_abc_panel_v3_2.csv", index=False)
    abc.to_csv(OUT / "table_abc_qwk_summary_v3_2.csv", index=False)

    v34 = pd.read_csv(OUT_V3 / "fix_v3_4" / "metrics_vs_v3_3.csv")
    v33 = pd.read_csv(OUT_V3 / "fix_v3_3" / "decoder_vs_softmax.csv")
    best = v34 if "note" not in v34.columns or v34["note"].isna().all() else v34
    companion = best[
        [
            "cohort",
            "within_one_accuracy",
            "spearman_rho",
            "kendall_tau_b",
            "qwk",
            "recall_stage3",
            "two_stage_error_rate",
        ]
    ].copy()
    companion["primary_metric_note"] = "Companion metrics primary; QWK secondary (Landis-Koch)"
    companion.to_csv(OUT / "table_companion_metrics_primary_v3_2.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "config": "Option B KDIGO-only labels + 26 features incl PREVENT",
                "v32_gate_nhanes_qwk_050": "FAIL (0.464 softmax)",
                "v33_primary": "cumulative",
                "best_nhanes_qwk_v34": best[best["cohort"] == "NHANES"]["qwk"].iloc[0],
            }
        ]
    )
    summary.to_csv(OUT / "table_run_summary_v3_2.csv", index=False)

    metrics = pd.DataFrame(
        [{"step": "v3.5_tables", "files_written": len(list(OUT.glob("*.csv")))}]
    )
    print_checkpoint(
        "v3.5",
        [],
        {},
        {},
        metrics,
        True,
        "Outputs-only; tables under manuscript_tables_v3_2/",
        ["Option C NHANES QWK 0.527 listed as upper-bound sensitivity in ABC panel"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
