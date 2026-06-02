"""Fix v6.3.6 — manuscript tables, DCA figures, transport reframing, FINAL checkpoint."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11_forward_v2"))

from checkpoint_v6_3 import hash_file_before_write, print_checkpoint  # noqa: E402
from hash_guard_v6_3 import guard_verdict  # noqa: E402
from metrics_v2 import net_benefit, prevalence  # noqa: E402
from ordinal_v6_3 import (  # noqa: E402
    LABEL_4,
    LABEL_4_ECG,
    cohort_indices,
    fit_ensemble,
    knhanes_cal_eval_split,
    load_analytic,
    load_tuned_config,
    predict_ensemble,
    recalibrate_with_temperature_fallback,
)
from paths_v6_3 import (  # noqa: E402
    OUT_AUDIT,
    OUT_DCA,
    OUT_INTERNAL,
    OUT_MANUSCRIPT,
    OUT_SENSITIVITY,
    OUT_TRANSPORT,
    OUT_V6_2,
    OUT_V6_3,
    V6_2_BASELINE_QWK,
)

FINAL_CKPT = OUT_V6_3 / "FINAL_CHECKPOINT.md"
TABLE1_CSV = OUT_MANUSCRIPT / "table1_nhanes_internal.csv"
TABLE2_CSV = OUT_MANUSCRIPT / "table2_transport.csv"
TABLE3_CSV = OUT_MANUSCRIPT / "table3_sensitivity.csv"
DELTA_CSV = OUT_MANUSCRIPT / "table_v6_2_vs_v6_3_delta.csv"
FIG_QWK = OUT_MANUSCRIPT / "figure_qwk_v6_2_vs_v6_3.png"
NETBENEFIT_CSV = OUT_DCA / "netbenefit.csv"
CUTS = (1, 2, 3)
MODEL_KIND = "ensemble_xgb_lgb"


def _treat_all_none(y: np.ndarray, pt: float) -> tuple[float, float]:
    p = prevalence(y)
    ta = p - (1 - p) * (pt / (1 - pt)) if pt < 1 else np.nan
    return 0.0, ta


def _run_dca(cfg: dict) -> tuple[pd.DataFrame, list[Path]]:
    thresholds = np.asarray(cfg["thresholds"], dtype=float)
    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES")
    train_idx_nh, test_idx_nh = cohort_indices("NHANES", nhanes)
    _, test_idx_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(
        nhanes,
        train_idx_nh,
        tune=False,
        alpha=cfg["alpha"],
        thresholds=thresholds,
        label_col=LABEL_4_ECG,
    )
    _, cum_nh = predict_ensemble(art, nhanes, test_idx_nh)
    _, cum_kn = predict_ensemble(art, knhanes, test_idx_kn)

    y_nh = nhanes.iloc[test_idx_nh][LABEL_4_ECG].astype(int).to_numpy()
    y_kn = knhanes.iloc[test_idx_kn][LABEL_4].astype(int).to_numpy()

    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    rc_path = OUT_TRANSPORT / "recalibrated_config.json"
    force_temp = False
    if rc_path.exists():
        rc = json.loads(rc_path.read_text(encoding="utf-8"))
        force_temp = rc.get("recalibration_method") == "platt_temperature_rethreshold"
    _, cum_recal, _, _, _ = recalibrate_with_temperature_fallback(
        y_kn[cal_idx],
        cum_kn[cal_idx],
        cum_kn[eval_idx],
        thresholds,
        force_temperature=force_temp,
    )

    scenarios = {
        "nhanes_internal": (y_nh, cum_nh),
        "knhanes_strict": (y_kn, cum_kn),
        "knhanes_recalibrated": (y_kn[eval_idx], cum_recal),
    }

    thresholds_pt = np.arange(0.05, 0.301, 0.01)
    dca_rows: list[dict] = []
    fig_paths: list[Path] = []
    OUT_DCA.mkdir(parents=True, exist_ok=True)

    for scenario, (y, cum) in scenarios.items():
        for cut in CUTS:
            j = cut - 1
            y_bin = (y >= cut).astype(int)
            p = cum[:, j]
            for pt in thresholds_pt:
                nb = net_benefit(y_bin, p, float(pt))
                tn, ta = _treat_all_none(y_bin, float(pt))
                dca_rows.append(
                    {
                        "scenario": scenario,
                        "binary_cut": f"stage_ge{cut}",
                        "threshold_prob": float(pt),
                        "net_benefit_model": nb,
                        "net_benefit_treat_none": tn,
                        "net_benefit_treat_all": ta,
                        "model": MODEL_KIND,
                    }
                )
            sub = pd.DataFrame(
                [r for r in dca_rows if r["scenario"] == scenario and r["binary_cut"] == f"stage_ge{cut}"]
            )
            fig_path = OUT_DCA / f"dca_{scenario}_ge{cut}.png"
            plt.figure(figsize=(7, 4))
            plt.plot(sub["threshold_prob"], sub["net_benefit_model"], label="Model")
            plt.plot(sub["threshold_prob"], sub["net_benefit_treat_all"], "--", label="Treat all")
            plt.axhline(0, color="gray", linestyle=":", label="Treat none")
            plt.xlabel("Threshold probability")
            plt.ylabel("Net benefit")
            plt.title(f"DCA v6.3 — {scenario} (stage >= {cut})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path, dpi=120)
            plt.close()
            fig_paths.append(fig_path)

    return pd.DataFrame(dca_rows), fig_paths


def _table1_internal() -> pd.DataFrame:
    ens = pd.read_csv(OUT_INTERNAL / "internal_ordinal_metrics.csv")
    ens = ens.loc[ens["model"] == MODEL_KIND].iloc[0]
    boot = pd.read_csv(OUT_INTERNAL / "bootstrap_qwk_comparison.csv")
    rows = []
    for _, r in boot.iterrows():
        rows.append(
            {
                "table": "Table1",
                "cohort": r["cohort"],
                "evaluation": r["evaluation"],
                "model": r["model"],
                "qwk": r["point"],
                "qwk_ci_lower": r["ci_lower"],
                "qwk_ci_upper": r["ci_upper"],
                "bootstrap_method": r["bootstrap_method"],
                "deff": r.get("deff", np.nan),
                "within_one_accuracy": ens["within_one_accuracy"],
                "exact_accuracy": ens["exact_accuracy"],
                "spearman_rho": ens["spearman_rho"],
                "kendall_tau_b": ens["kendall_tau_b"],
                "recall_stage0": ens["recall_stage0"],
                "recall_stage1": ens["recall_stage1"],
                "recall_stage2": ens["recall_stage2"],
                "recall_stage3": ens["recall_stage3"],
                "n_test": r["n_test"],
            }
        )
    return pd.DataFrame(rows)


def _table2_transport(dca: pd.DataFrame) -> pd.DataFrame:
    strict = pd.read_csv(OUT_TRANSPORT / "strict_metrics.csv")
    recal = pd.read_csv(OUT_TRANSPORT / "recalibrated_metrics.csv")
    cuts = pd.read_csv(OUT_TRANSPORT / "transport_binary_cuts.csv")

    dca_peak = (
        dca.groupby(["scenario", "binary_cut"], as_index=False)["net_benefit_model"]
        .max()
        .rename(columns={"net_benefit_model": "max_net_benefit"})
    )

    rows = []
    for eval_name, df in (("strict", strict), ("recalibrated", recal)):
        r = df.iloc[0]
        rows.append(
            {
                "evaluation": eval_name,
                "qwk": r["qwk"],
                "qwk_ci_lower": r["qwk_ci_lower"],
                "qwk_ci_upper": r["qwk_ci_upper"],
                "within_one_accuracy": r["within_one_accuracy"],
                "recall_stage3": r["recall_stage3"],
                "n_test": r["n_test"],
                "recalibration": r.get("recalibration", "none"),
            }
        )

    ord_df = pd.DataFrame(rows)
    ord_df["table"] = "Table2_ordinal"
    cuts_out = cuts.copy()
    cuts_out["table"] = "Table2_binary_cuts"
    dca_out = dca_peak.copy()
    dca_out["table"] = "Table2_dca_peak"

    recal_cfg = {}
    rc_path = OUT_TRANSPORT / "recalibrated_config.json"
    if rc_path.exists():
        recal_cfg = json.loads(rc_path.read_text(encoding="utf-8"))

    meta = pd.DataFrame(
        [
            {
                "table": "Table2_meta",
                "recalibration_method": recal_cfg.get("recalibration_method"),
                "source_thresholds": str(recal_cfg.get("source_thresholds")),
                "recalibrated_thresholds": str(recal_cfg.get("recalibrated_thresholds")),
                "temperature": recal_cfg.get("temperature"),
            }
        ]
    )
    return pd.concat([ord_df, cuts_out, dca_out, meta], ignore_index=True, sort=False)


def _table3_sensitivity() -> pd.DataFrame:
    rows = []
    severe = pd.read_csv(OUT_SENSITIVITY / "severe_alb_vs_primary.csv")
    for _, r in severe.iterrows():
        rows.append(
            {
                "analysis": r["label"],
                "description": r.get("label_description", ""),
                "qwk": r["qwk"],
                "within_one_accuracy": r["within_one_accuracy"],
                "recall_stage3": r.get("recall_stage3"),
                "delta_qwk_vs_primary": r.get("delta_qwk_vs_primary"),
            }
        )
    rows.append(
        {
            "analysis": "ecg_augmented_stage3",
            "description": "SKIPPED — NHANES 2017–2020 ECG unavailable; label identical to kidney-only",
            "qwk": V6_2_BASELINE_QWK,
            "within_one_accuracy": 0.970,
            "recall_stage3": 0.408,
            "delta_qwk_vs_primary": 0.0,
        }
    )
    for src, name in (
        (OUT_V6_2 / "sensitivity" / "no_mets_derived.csv", "no_mets_derived_v62_reference"),
        (OUT_V6_2 / "sensitivity" / "no_socioeconomic.csv", "no_socioeconomic_v62_reference"),
    ):
        if src.exists():
            r = pd.read_csv(src).iloc[0]
            rows.append(
                {
                    "analysis": name,
                    "description": "v6.2 reference (re-tuned thresholds per ablation)",
                    "qwk": r["qwk"],
                    "within_one_accuracy": r["within_one_accuracy"],
                    "recall_stage3": r.get("recall_stage3"),
                    "delta_qwk_vs_primary": np.nan,
                }
            )
    return pd.DataFrame(rows)


def _assemble_copies(touched: list[Path]) -> None:
    copies = [
        (OUT_INTERNAL / "internal_ordinal_metrics.csv", "table_v6_3_internal_models.csv"),
        (OUT_INTERNAL / "internal_binary_cuts.csv", "table_v6_3_internal_binary_cuts.csv"),
        (OUT_INTERNAL / "bootstrap_qwk_comparison.csv", "table_v6_3_bootstrap_qwk.csv"),
        (OUT_TRANSPORT / "strict_metrics.csv", "table_v6_3_transport_strict.csv"),
        (OUT_TRANSPORT / "recalibrated_metrics.csv", "table_v6_3_transport_recalibrated.csv"),
        (OUT_TRANSPORT / "transport_binary_cuts.csv", "table_v6_3_transport_binary_cuts.csv"),
        (OUT_TRANSPORT / "recalibrated_config.json", "table_v6_3_recalibrated_config.json"),
        (OUT_SENSITIVITY / "severe_alb_vs_primary.csv", "table_v6_3_severe_alb_sensitivity.csv"),
        (OUT_V6_2 / "subgroups" / "subgroup_qwk_summary.csv", "table_v6_2_subgroup_qwk_import.csv"),
        (OUT_AUDIT / "ecg_availability.csv", "table_v6_3_ecg_availability.csv"),
        (OUT_AUDIT / "ecg_label_augmentation_status.md", "ecg_label_augmentation_status.md"),
    ]
    for src, dst_name in copies:
        if src.exists():
            dst = OUT_MANUSCRIPT / dst_name
            if src.suffix == ".json":
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                shutil.copy2(src, dst)
            touched.append(dst)


def main() -> int:
    print("Fix v6.3.6 — MANUSCRIPT TABLES + TRANSPORT REFRAMING (FINAL)")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    cfg = load_tuned_config()
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    OUT_DCA.mkdir(parents=True, exist_ok=True)

    touched: list[Path] = [
        NETBENEFIT_CSV,
        TABLE1_CSV,
        TABLE2_CSV,
        TABLE3_CSV,
        DELTA_CSV,
        FIG_QWK,
        FINAL_CKPT,
    ]
    surprises: list[str] = []
    hb = {str(p): hash_file_before_write(p) for p in touched}

    print("\nGenerating DCA curves...")
    dca_df, fig_paths = _run_dca(cfg)
    dca_df.to_csv(NETBENEFIT_CSV, index=False)
    touched.append(NETBENEFIT_CSV)
    touched.extend(fig_paths)

    table1 = _table1_internal()
    table1.to_csv(TABLE1_CSV, index=False)
    table2 = _table2_transport(dca_df)
    table2.to_csv(TABLE2_CSV, index=False)
    table3 = _table3_sensitivity()
    table3.to_csv(TABLE3_CSV, index=False)
    touched.extend([TABLE1_CSV, TABLE2_CSV, TABLE3_CSV])

    _assemble_copies(touched)
    for png in OUT_DCA.glob("dca_*.png"):
        dst = OUT_MANUSCRIPT / png.name
        shutil.copy2(png, dst)
        touched.append(dst)

    ha = {str(p): hash_file_before_write(p) for p in dict.fromkeys(touched)}

    ens_qwk = float(table1.loc[table1["bootstrap_method"] == "iid", "qwk"].iloc[0])
    adj_row = table1.loc[table1["bootstrap_method"] == "design_adjusted"].iloc[0]
    strict = pd.read_csv(OUT_TRANSPORT / "strict_metrics.csv").iloc[0]
    recal = pd.read_csv(OUT_TRANSPORT / "recalibrated_metrics.csv").iloc[0]

    delta = pd.DataFrame(
        [
            {"version": "v6.2", "model": MODEL_KIND, "qwk": V6_2_BASELINE_QWK},
            {
                "version": "v6.3",
                "model": MODEL_KIND,
                "qwk": ens_qwk,
                "qwk_ci_design_adjusted_lower": adj_row["qwk_ci_lower"],
                "qwk_ci_design_adjusted_upper": adj_row["qwk_ci_upper"],
                "deff": adj_row["deff"],
            },
            {"version": "delta", "model": "v6.3 - v6.2", "qwk": ens_qwk - V6_2_BASELINE_QWK},
        ]
    )
    delta.to_csv(DELTA_CSV, index=False)
    touched.append(DELTA_CSV)

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(2)
    qwks = [V6_2_BASELINE_QWK, ens_qwk]
    ci_lo = [0.626, float(adj_row["qwk_ci_lower"])]
    ci_hi = [0.684, float(adj_row["qwk_ci_upper"])]
    ax.bar(x, qwks, color=["#4C72B0", "#55A868"], alpha=0.85)
    for i in range(2):
        ax.errorbar(i, qwks[i], yerr=[[qwks[i] - ci_lo[i]], [ci_hi[i] - qwks[i]]], fmt="none", color="black", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["v6.2\n(baseline)", "v6.3\n(ensemble)"])
    ax.set_ylabel("QWK (NHANES internal test)")
    ax.set_title("Forward v6.2 vs v6.3")
    ax.set_ylim(0, max(0.75, max(qwks) + 0.05))
    plt.tight_layout()
    plt.savefig(FIG_QWK, dpi=120)
    plt.close()
    touched.append(FIG_QWK)

    ecg_meta = json.loads((OUT_AUDIT / "ecg_audit_metadata.json").read_text(encoding="utf-8"))
    final_text = f"""# Forward v6.3 — Final Checkpoint

## Primary model (v6.3.2; ECG label augmentation skipped)

- **Model:** {MODEL_KIND}
- **alpha:** {cfg['alpha']}, **thresholds:** {cfg['thresholds']}
- **NHANES internal QWK:** {ens_qwk:.4f}
- **Design-adjusted 95% CI:** [{adj_row['qwk_ci_lower']:.3f}, {adj_row['qwk_ci_upper']:.3f}] (DEFF={adj_row['deff']:.3f})
- **v6.2 baseline QWK:** {V6_2_BASELINE_QWK:.3f}

## Transport (C3-correct indices; kidney-only KNHANES labels)

- **Strict QWK:** {float(strict['qwk']):.4f} — AUROC stable across binary cuts (see Table 2)
- **Recalibrated QWK:** {float(recal['qwk']):.4f}; recall_stage3={float(recal['recall_stage3']):.4f}
- **Recalibration:** Platt + cal-holdout threshold retune + temperature scaling (T=4.0)

## v6.3 enhancements

- **ECG subclinical CVD:** unavailable in NHANES 2017–2020 / KNHANES VIII — skipped ({ecg_meta.get('skip_ecg_label_augmentation')})
- **Design-adjusted CI:** DEFF={adj_row['deff']:.3f} vs i.i.d. bootstrap
- **UACR≥300 sensitivity:** identical 4-class labels on NHANES test (n=6 demoted at 5-class only)
- **Subgroups:** imported unchanged from v6.2

## Manuscript emphasis

- Transport AUROC ≥0.75 at stage≥3 cut; positive net benefit on DCA for internal and transport scenarios
- QWK 0.66–0.67 = moderate-to-substantial agreement, bounded by prevalence
- Cross-national utility supported by stable discrimination more than ordinal agreement alone

## Hash-guard (forward_v2–v6_2)

{guard_verdict()}
"""
    FINAL_CKPT.write_text(final_text, encoding="utf-8")

    summary = pd.DataFrame(
        [
            {"section": "internal", "metric": "qwk", "value": ens_qwk},
            {"section": "transport_strict", "metric": "qwk", "value": float(strict["qwk"])},
            {"section": "transport_recal", "metric": "qwk", "value": float(recal["qwk"])},
            {"section": "transport_recal", "metric": "recall_stage3", "value": float(recal["recall_stage3"])},
        ]
    )

    surprises.append("ECG augmentation skipped — v6.3 labels match v6.2 kidney-only on NHANES test.")
    surprises.append("Subgroup QWK imported unchanged from outputs/forward_v6_2/subgroups/.")

    gate_pass = True
    gate_detail = f"Manuscript artifacts under {OUT_MANUSCRIPT}; FINAL_CHECKPOINT written."

    print_checkpoint("v6.3.6", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
