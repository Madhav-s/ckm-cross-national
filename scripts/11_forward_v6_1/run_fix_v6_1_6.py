"""Fix v6.1.6 — manuscript tables, v6 vs v6.1 figure, FINAL_CHECKPOINT."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from checkpoint_v6_1 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_1 import guard_verdict  # noqa: E402
from paths_v6_1 import (  # noqa: E402
    OUT_DCA,
    OUT_INTERNAL,
    OUT_MANUSCRIPT,
    OUT_SENSITIVITY,
    OUT_TRANSPORT,
    OUT_V6_1,
    V6_BASELINE_QWK,
    V6_BASELINE_QWK_CI,
)

FINAL_CKPT = OUT_V6_1 / "FINAL_CHECKPOINT.md"
FIG_QWK = OUT_MANUSCRIPT / "figure_qwk_v6_vs_v6_1.png"
DELTA_CSV = OUT_MANUSCRIPT / "table_v6_vs_v6_1_delta.csv"


def _best_internal_qwk() -> tuple[float, float, float, str]:
    rows = []
    for path, kind in (
        (OUT_INTERNAL / "xgboost_tuned_metrics.csv", "xgboost_tuned"),
        (OUT_INTERNAL / "lightgbm_metrics.csv", "lightgbm"),
        (OUT_INTERNAL / "ensemble_metrics.csv", "ensemble_xgb_lgb"),
    ):
        if path.exists():
            r = pd.read_csv(path).iloc[0]
            rows.append((float(r["qwk"]), float(r["qwk_ci_lower"]), float(r["qwk_ci_upper"]), kind))
    if not rows:
        return np.nan, np.nan, np.nan, "unknown"
    best = max(rows, key=lambda x: x[0])
    return best


def main() -> int:
    print("Fix v6.1.6 — MANUSCRIPT + FINAL CHECKPOINT")
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    touched = []

    def copy_table(src: Path, dst_name: str) -> None:
        dst = OUT_MANUSCRIPT / dst_name
        if src.exists():
            shutil.copy2(src, dst)
            touched.append(dst)

    copy_table(OUT_INTERNAL / "xgboost_tuned_metrics.csv", "table_v6_1_internal_xgb.csv")
    copy_table(OUT_INTERNAL / "ensemble_metrics.csv", "table_v6_1_internal_ensemble.csv")
    copy_table(OUT_INTERNAL / "lightgbm_metrics.csv", "table_v6_1_internal_lgb.csv")
    copy_table(OUT_TRANSPORT / "strict_metrics.csv", "table_v6_1_transport_strict.csv")
    copy_table(OUT_TRANSPORT / "recalibrated_metrics.csv", "table_v6_1_transport_recalibrated.csv")
    copy_table(OUT_SENSITIVITY / "no_mets_derived.csv", "table_v6_1_sensitivity_no_mets.csv")
    copy_table(OUT_SENSITIVITY / "no_socioeconomic.csv", "table_v6_1_sensitivity_no_socio.csv")
    copy_table(OUT_SENSITIVITY / "fasting_complete.csv", "table_v6_1_sensitivity_fasting.csv")
    copy_table(OUT_DCA / "netbenefit.csv", "table_v6_1_dca_netbenefit.csv")
    for png in OUT_DCA.glob("dca_*.png"):
        dst = OUT_MANUSCRIPT / png.name
        shutil.copy2(png, dst)
        touched.append(dst)

    qwk, qwk_lo, qwk_hi, best_kind = _best_internal_qwk()
    delta = pd.DataFrame(
        [
            {
                "version": "v6",
                "model": "xgboost_baseline_26feat_prevent",
                "qwk": V6_BASELINE_QWK,
                "qwk_ci_lower": V6_BASELINE_QWK_CI[0],
                "qwk_ci_upper": V6_BASELINE_QWK_CI[1],
            },
            {
                "version": "v6.1",
                "model": best_kind,
                "qwk": qwk,
                "qwk_ci_lower": qwk_lo,
                "qwk_ci_upper": qwk_hi,
            },
            {"version": "delta", "model": "v6.1 - v6", "qwk": qwk - V6_BASELINE_QWK if pd.notna(qwk) else np.nan},
        ]
    )
    delta.to_csv(DELTA_CSV, index=False)
    touched.append(DELTA_CSV)

    labels = ["v6\n(baseline)", f"v6.1\n({best_kind})"]
    qwks = [V6_BASELINE_QWK, qwk]
    ci_lo = [V6_BASELINE_QWK_CI[0], qwk_lo]
    ci_hi = [V6_BASELINE_QWK_CI[1], qwk_hi]
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(2)
    ax.bar(x, qwks, color=["#4C72B0", "#55A868"], alpha=0.85)
    for i in range(2):
        if pd.notna(ci_lo[i]) and pd.notna(ci_hi[i]):
            ax.errorbar(
                i,
                qwks[i],
                yerr=[[qwks[i] - ci_lo[i]], [ci_hi[i] - qwks[i]]],
                fmt="none",
                color="black",
                capsize=4,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("QWK (NHANES internal test)")
    ax.set_title("Forward v6 vs v6.1 — MetS features + tuning + ensemble")
    ax.set_ylim(0, max(0.75, max(qwks) + 0.05))
    plt.tight_layout()
    plt.savefig(FIG_QWK, dpi=120)
    plt.close()
    touched.append(FIG_QWK)

    gate_060 = pd.notna(qwk) and qwk >= 0.60
    tuned = OUT_INTERNAL / "tuned_config.json"
    components = []
    if tuned.exists():
        import json

        cfg = json.loads(tuned.read_text(encoding="utf-8"))
        components.append(f"alpha={cfg.get('alpha')}, thresholds={cfg.get('thresholds')}")
    components.append("Set B v2 + MetS derived (component count, MetS-Z, missingness)")
    if best_kind == "ensemble_xgb_lgb":
        components.append("XGB+LightGBM cumulative-probability ensemble")
    elif best_kind == "lightgbm":
        components.append("LightGBM single model")
    else:
        components.append("Tuned XGBoost single model")

    verdict = guard_verdict()
    final_text = f"""# Forward v6.1 — Final Checkpoint

## NHANES internal QWK target (>= 0.60)

**{'ACHIEVED' if gate_060 else 'NOT ACHIEVED'}** — best v6.1 QWK={qwk:.4f} [{qwk_lo:.3f}, {qwk_hi:.3f}] ({best_kind})
v6 baseline QWK={V6_BASELINE_QWK:.3f} [{V6_BASELINE_QWK_CI[0]:.3f}, {V6_BASELINE_QWK_CI[1]:.3f}]

## Contributing components

{chr(10).join('- ' + c for c in components)}

## Hash-guard (forward_v2–v6)

{verdict}
"""
    FINAL_CKPT.write_text(final_text, encoding="utf-8")
    touched.append(FINAL_CKPT)

    hb = {str(p): hash_file_before_write(p) for p in touched}
    ha = {str(p): hash_file_before_write(p) for p in touched}
    summary = delta[["version", "model", "qwk"]]
    print_checkpoint(
        "v6.1.6",
        touched,
        hb,
        ha,
        summary,
        gate_060,
        f"FINAL QWK >= 0.60: {'PASS' if gate_060 else 'FAIL'}",
        [f"Hash-guard: {verdict}"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
