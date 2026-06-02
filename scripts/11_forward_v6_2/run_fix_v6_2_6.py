"""Fix v6.2.6 — regenerate transport, sensitivity (M22), DCA, and manuscript tables."""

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

from checkpoint_v6_2 import hash_file_before_write, print_checkpoint  # noqa: E402
from feature_set_v6_2 import (  # noqa: E402
    feature_set_v6_2,
    sensitivity_no_mets_derived,
    sensitivity_no_socioeconomic,
)
from hash_guard_v6_2 import guard_verdict  # noqa: E402
from metrics_v2 import net_benefit, prevalence  # noqa: E402
from ordinal_v6_2 import (  # noqa: E402
    cohort_indices,
    eval_ordinal_row,
    fit_ensemble,
    fit_tuned_xgb,
    knhanes_cal_eval_split,
    load_analytic,
    load_tuned_config,
    predict_cumulative,
    predict_ensemble,
    recalibrate_cumulative_platt,
)
from paths_v6_2 import (  # noqa: E402
    LABEL_4,
    OUT_DCA,
    OUT_INTERNAL,
    OUT_MANUSCRIPT,
    OUT_SENSITIVITY,
    OUT_TRANSPORT,
    OUT_V6_2,
    V6_1_BASELINE_QWK,
)

STRICT_CSV = OUT_TRANSPORT / "strict_metrics.csv"
RECAL_CSV = OUT_TRANSPORT / "recalibrated_metrics.csv"
NO_METS_CSV = OUT_SENSITIVITY / "no_mets_derived.csv"
NO_SOCIO_CSV = OUT_SENSITIVITY / "no_socioeconomic.csv"
FASTING_CSV = OUT_SENSITIVITY / "fasting_complete.csv"
NETBENEFIT_CSV = OUT_DCA / "netbenefit.csv"
FINAL_CKPT = OUT_V6_2 / "FINAL_CHECKPOINT.md"
FIG_QWK = OUT_MANUSCRIPT / "figure_qwk_v6_1_vs_v6_2.png"
DELTA_CSV = OUT_MANUSCRIPT / "table_v6_1_vs_v6_2_delta.csv"
PRIMARY_CSV = OUT_MANUSCRIPT / "table_v6_2_internal_primary.csv"
CUTS = (1, 2, 3)
MODEL_KIND = "ensemble_xgb_lgb"


def _eval_ablation(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    features: list[str],
    label: str,
) -> dict:
    """M22: re-tune alpha + thresholds per ablation on NHANES train OOF."""
    art = fit_tuned_xgb(df, train_idx, features=features, tune=True)
    pred, cum, _ = predict_cumulative(art, df, test_idx)
    y_te = df.iloc[test_idx][LABEL_4].astype(int).to_numpy()
    row = eval_ordinal_row(
        y_te,
        pred,
        cum,
        cohort="NHANES",
        evaluation="internal",
        model_kind=f"sensitivity_{label}",
    )
    row["ablation"] = label
    row["alpha"] = art["alpha"]
    row["thresholds"] = str(art["thresholds"].tolist())
    row["oof_qwk"] = art["oof_qwk"]
    row["n_features"] = len(features)
    return row


def _run_transport(cfg: dict) -> tuple[dict, dict]:
    thresholds = np.asarray(cfg["thresholds"], dtype=float)
    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES")
    train_idx_nh, _ = cohort_indices("NHANES", nhanes)
    _, te_fix = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(nhanes, train_idx_nh, tune=False, alpha=cfg["alpha"], thresholds=thresholds)
    pred_strict, cum_strict = predict_ensemble(art, knhanes, te_fix)
    y_te = knhanes.iloc[te_fix][LABEL_4].astype(int).to_numpy()

    strict_row = eval_ordinal_row(
        y_te,
        pred_strict,
        cum_strict,
        cohort="KNHANES",
        evaluation="transport_strict",
        model_kind=MODEL_KIND,
    )

    cal_idx, eval_idx = knhanes_cal_eval_split(y_te)
    pred_cal, cum_cal = recalibrate_cumulative_platt(
        y_te[cal_idx], cum_strict[cal_idx], cum_strict[eval_idx], thresholds
    )
    recal_row = eval_ordinal_row(
        y_te[eval_idx],
        pred_cal,
        cum_cal,
        cohort="KNHANES",
        evaluation="transport_recalibrated",
        model_kind=MODEL_KIND,
        recalibration="platt",
    )
    return strict_row, recal_row


def _treat_all_none(y: np.ndarray, pt: float) -> tuple[float, float]:
    p = prevalence(y)
    ta = p - (1 - p) * (pt / (1 - pt)) if pt < 1 else np.nan
    return 0.0, ta


def _run_dca(cfg: dict) -> tuple[pd.DataFrame, list[Path]]:
    thresholds = np.asarray(cfg["thresholds"], dtype=float)
    nhanes = load_analytic("NHANES")
    knhanes = load_analytic("KNHANES", uacr_subset=True)
    train_idx_nh, test_idx_nh = cohort_indices("NHANES", nhanes)
    _, test_idx_kn = cohort_indices("KNHANES", knhanes, uacr_subset=True)

    art = fit_ensemble(nhanes, train_idx_nh, tune=False, alpha=cfg["alpha"], thresholds=thresholds)
    _, cum_nh = predict_ensemble(art, nhanes, test_idx_nh)
    _, cum_kn = predict_ensemble(art, knhanes, test_idx_kn)

    y_nh = nhanes.iloc[test_idx_nh][LABEL_4].astype(int).to_numpy()
    y_kn = knhanes.iloc[test_idx_kn][LABEL_4].astype(int).to_numpy()
    scenarios = {
        "nhanes_internal": (y_nh, cum_nh),
        "knhanes_strict": (y_kn, cum_kn),
    }
    cal_idx, eval_idx = knhanes_cal_eval_split(y_kn)
    _, cum_cal = recalibrate_cumulative_platt(y_kn[cal_idx], cum_kn[cal_idx], cum_kn[eval_idx], thresholds)
    scenarios["knhanes_recalibrated"] = (y_kn[eval_idx], cum_cal)

    thresholds_pt = np.arange(0.05, 0.301, 0.01)
    dca_rows: list[dict] = []
    fig_paths: list[Path] = []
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
            sub = pd.DataFrame([r for r in dca_rows if r["scenario"] == scenario and r["binary_cut"] == f"stage_ge{cut}"])
            fig_path = OUT_DCA / f"dca_{scenario}_ge{cut}.png"
            plt.figure(figsize=(7, 4))
            plt.plot(sub["threshold_prob"], sub["net_benefit_model"], label="Model")
            plt.plot(sub["threshold_prob"], sub["net_benefit_treat_all"], "--", label="Treat all")
            plt.axhline(0, color="gray", linestyle=":", label="Treat none")
            plt.xlabel("Threshold probability")
            plt.ylabel("Net benefit")
            plt.title(f"DCA v6.2 — {scenario} (stage >= {cut})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig_path, dpi=120)
            plt.close()
            fig_paths.append(fig_path)

    return pd.DataFrame(dca_rows), fig_paths


def _primary_internal_table() -> pd.DataFrame:
    tuned = pd.read_csv(OUT_INTERNAL / "tuned_metrics.csv")
    ens = tuned.loc[tuned["model"] == MODEL_KIND].iloc[0]
    boot = pd.read_csv(OUT_INTERNAL / "bootstrap_qwk_comparison.csv")
    rows = []
    for _, r in boot.iterrows():
        rows.append(
            {
                "cohort": r["cohort"],
                "evaluation": r["evaluation"],
                "model": r["model"],
                "qwk": r["point"],
                "qwk_ci_lower": r["ci_lower"],
                "qwk_ci_upper": r["ci_upper"],
                "bootstrap_method": r["bootstrap_method"],
                "alpha": ens["alpha"],
                "thresholds": ens["thresholds"],
                "within_one_accuracy": ens["within_one_accuracy"],
                "exact_accuracy": ens["exact_accuracy"],
                "n_test": r["n_test"],
            }
        )
    return pd.DataFrame(rows)


def _assemble_manuscript(cfg: dict, touched: list[Path]) -> None:
    OUT_MANUSCRIPT.mkdir(parents=True, exist_ok=True)

    primary = _primary_internal_table()
    primary.to_csv(PRIMARY_CSV, index=False)
    touched.append(PRIMARY_CSV)

    copies = [
        (OUT_INTERNAL / "tuned_metrics.csv", "table_v6_2_internal_models.csv"),
        (OUT_TRANSPORT / "strict_metrics.csv", "table_v6_2_transport_strict.csv"),
        (OUT_TRANSPORT / "recalibrated_metrics.csv", "table_v6_2_transport_recalibrated.csv"),
        (OUT_SENSITIVITY / "no_mets_derived.csv", "table_v6_2_sensitivity_no_mets.csv"),
        (OUT_SENSITIVITY / "no_socioeconomic.csv", "table_v6_2_sensitivity_no_socio.csv"),
        (OUT_SENSITIVITY / "fasting_complete.csv", "table_v6_2_sensitivity_fasting.csv"),
        (OUT_DCA / "netbenefit.csv", "table_v6_2_dca_netbenefit.csv"),
        (OUT_V6_2 / "subgroups" / "subgroup_qwk_summary.csv", "table_v6_2_subgroup_qwk.csv"),
        (OUT_V6_2 / "subgroups" / "subgroup_metrics.csv", "table_v6_2_subgroup_metrics.csv"),
        (OUT_INTERNAL / "bootstrap_qwk_comparison.csv", "table_v6_2_bootstrap_qwk.csv"),
    ]
    for src, dst_name in copies:
        if src.exists():
            dst = OUT_MANUSCRIPT / dst_name
            shutil.copy2(src, dst)
            touched.append(dst)

    for png in OUT_DCA.glob("dca_*.png"):
        dst = OUT_MANUSCRIPT / png.name
        shutil.copy2(png, dst)
        touched.append(dst)

    ens_qwk = float(primary.loc[primary["bootstrap_method"] == "iid", "qwk"].iloc[0])
    ens_lo = float(primary.loc[primary["bootstrap_method"] == "iid", "qwk_ci_lower"].iloc[0])
    ens_hi = float(primary.loc[primary["bootstrap_method"] == "iid", "qwk_ci_upper"].iloc[0])
    psu_lo = float(primary.loc[primary["bootstrap_method"] == "psu", "qwk_ci_lower"].iloc[0])
    psu_hi = float(primary.loc[primary["bootstrap_method"] == "psu", "qwk_ci_upper"].iloc[0])

    v61_ci = (0.616, 0.676)
    delta = pd.DataFrame(
        [
            {
                "version": "v6.1",
                "model": "ensemble_xgb_lgb",
                "qwk": V6_1_BASELINE_QWK,
                "qwk_ci_lower": v61_ci[0],
                "qwk_ci_upper": v61_ci[1],
            },
            {
                "version": "v6.2",
                "model": MODEL_KIND,
                "qwk": ens_qwk,
                "qwk_ci_lower_iid": ens_lo,
                "qwk_ci_upper_iid": ens_hi,
                "qwk_ci_lower_psu": psu_lo,
                "qwk_ci_upper_psu": psu_hi,
                "alpha": cfg["alpha"],
                "thresholds": str(cfg["thresholds"]),
            },
            {"version": "delta", "model": "v6.2 - v6.1", "qwk": ens_qwk - V6_1_BASELINE_QWK},
        ]
    )
    delta.to_csv(DELTA_CSV, index=False)
    touched.append(DELTA_CSV)

    labels = ["v6.1\n(baseline)", "v6.2\n(ensemble)"]
    qwks = [V6_1_BASELINE_QWK, ens_qwk]
    ci_lo = [v61_ci[0], ens_lo]
    ci_hi = [v61_ci[1], ens_hi]
    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(2)
    ax.bar(x, qwks, color=["#4C72B0", "#55A868"], alpha=0.85)
    for i in range(2):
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
    ax.set_title("Forward v6.1 vs v6.2 — C2 fix + re-tuning")
    ax.set_ylim(0, max(0.75, max(qwks) + 0.05))
    plt.tight_layout()
    plt.savefig(FIG_QWK, dpi=120)
    plt.close()
    touched.append(FIG_QWK)

    strict = pd.read_csv(STRICT_CSV)
    recal = pd.read_csv(RECAL_CSV)
    final_text = f"""# Forward v6.2 — Final Checkpoint

## Primary model (v6.2.0 config; ES v6.2.3 did not beat baseline)

- **Model:** {MODEL_KIND}
- **alpha:** {cfg['alpha']}, **thresholds:** {cfg['thresholds']}
- **NHANES internal QWK:** {ens_qwk:.4f} [i.i.d. {ens_lo:.3f}, {ens_hi:.3f}; PSU {psu_lo:.3f}, {psu_hi:.3f}]
- **v6.1 baseline QWK:** {V6_1_BASELINE_QWK:.3f} [0.616, 0.676]
- **Delta QWK:** {ens_qwk - V6_1_BASELINE_QWK:+.4f}

## Transport (C3-correct indices)

- **Strict QWK:** {float(strict['qwk'].iloc[0]):.4f} [{float(strict['qwk_ci_lower'].iloc[0]):.3f}, {float(strict['qwk_ci_upper'].iloc[0]):.3f}]
- **Platt recalibrated QWK:** {float(recal['qwk'].iloc[0]):.4f} [{float(recal['qwk_ci_lower'].iloc[0]):.3f}, {float(recal['qwk_ci_upper'].iloc[0]):.3f}]

## Bug fixes applied

- **C2:** MetS glucose component uses SR-DM when fasting glucose missing
- **C3:** KNHANES UACR transport uses valid-mask on full frame (no reset_index)
- **C1:** Not applicable to ordinal pipeline (documented in audit/)

## Hash-guard (forward_v2–v6_1)

{guard_verdict()}
"""
    FINAL_CKPT.write_text(final_text, encoding="utf-8")
    touched.append(FINAL_CKPT)


def main() -> int:
    print("Fix v6.2.6 — REGENERATE TRANSPORT + MANUSCRIPT TABLES")
    print(f"Hash-guard (pre-fix): {guard_verdict()}")

    cfg = load_tuned_config()
    print(f"Primary config: alpha={cfg['alpha']}, thresholds={cfg['thresholds']}")

    OUT_SENSITIVITY.mkdir(parents=True, exist_ok=True)
    OUT_DCA.mkdir(parents=True, exist_ok=True)
    OUT_TRANSPORT.mkdir(parents=True, exist_ok=True)

    touched: list[Path] = []
    surprises: list[str] = []

    # Transport (strict + Platt recalibrated, C3-correct indices)
    strict_row, recal_row = _run_transport(cfg)
    touched.extend([STRICT_CSV, RECAL_CSV])
    hb = {str(p): hash_file_before_write(p) for p in touched}
    pd.DataFrame([strict_row]).to_csv(STRICT_CSV, index=False)
    pd.DataFrame([recal_row]).to_csv(RECAL_CSV, index=False)

    # Sensitivity ablations with per-ablation OOF threshold tuning (M22)
    df = load_analytic("NHANES")
    train_idx, test_idx = cohort_indices("NHANES", df)
    sens_rows = [
        _eval_ablation(df, train_idx, test_idx, sensitivity_no_mets_derived(), "no_mets_derived"),
        _eval_ablation(df, train_idx, test_idx, sensitivity_no_socioeconomic(), "no_socioeconomic"),
    ]

    fasting_mask = df["mets_fasting_missing"] != 1
    df_fc = df.loc[fasting_mask].reset_index(drop=True)
    old_to_new = {int(old): new for new, old in enumerate(df.index[fasting_mask])}
    tr_fc = np.array([old_to_new[i] for i in train_idx if fasting_mask.iloc[i]], dtype=int)
    te_fc = np.array([old_to_new[i] for i in test_idx if fasting_mask.iloc[i]], dtype=int)
    if len(te_fc) >= 50 and len(tr_fc) >= 100:
        sens_rows.append(
            _eval_ablation(df_fc, tr_fc, te_fc, feature_set_v6_2(), "fasting_complete")
        )
    else:
        surprises.append("fasting_complete ablation skipped — insufficient N after filter")

    sens_df = pd.DataFrame(sens_rows)
    touched.extend([NO_METS_CSV, NO_SOCIO_CSV, FASTING_CSV])
    for label, path in (
        ("no_mets_derived", NO_METS_CSV),
        ("no_socioeconomic", NO_SOCIO_CSV),
        ("fasting_complete", FASTING_CSV),
    ):
        sub = sens_df[sens_df["ablation"] == label]
        if len(sub):
            sub.to_csv(path, index=False)
        elif label == "fasting_complete":
            pd.DataFrame([{"ablation": label, "note": "insufficient N after filter"}]).to_csv(path, index=False)

    primary_thr = str(cfg["thresholds"])
    for _, r in sens_df.iterrows():
        if r["thresholds"] != primary_thr:
            surprises.append(f"{r['ablation']}: re-tuned thresholds={r['thresholds']} (primary={primary_thr})")

    # DCA
    dca_df, fig_paths = _run_dca(cfg)
    dca_df.to_csv(NETBENEFIT_CSV, index=False)
    touched.append(NETBENEFIT_CSV)
    touched.extend(fig_paths)

    # Manuscript tables + final checkpoint
    _assemble_manuscript(cfg, touched)

    ha = {str(p): hash_file_before_write(p) for p in touched}

    transport_summary = pd.DataFrame(
        [
            {"evaluation": "strict", "qwk": strict_row["qwk"], "recall_stage3": strict_row["recall_stage3"]},
            {"evaluation": "recalibrated", "qwk": recal_row["qwk"], "recall_stage3": recal_row["recall_stage3"]},
        ]
    )
    sens_summary = sens_df[["ablation", "qwk", "thresholds", "oof_qwk"]]
    summary = pd.concat(
        [
            transport_summary.assign(section="transport"),
            sens_summary.assign(section="sensitivity"),
        ],
        ignore_index=True,
    )

    gate_pass = True
    gate_detail = (
        f"Manuscript artifacts under {OUT_MANUSCRIPT}; "
        f"strict transport QWK={strict_row['qwk']:.4f}; "
        f"sensitivity ablations={len(sens_df)}"
    )

    print_checkpoint("v6.2.6", touched, hb, ha, summary, gate_pass, gate_detail, surprises)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
