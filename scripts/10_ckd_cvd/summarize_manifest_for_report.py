"""Print key metric tables from MASTER_RESULTS_MANIFEST for documentation."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M = pd.read_csv(ROOT / "outputs" / "MASTER_RESULTS_MANIFEST.csv")

# normalize cohort names
M["cohort_norm"] = M["cohort"].astype(str).str.lower().replace({"nan": ""})
for c in ["nhanes", "knhanes"]:
    M.loc[M["cohort_norm"].str.contains(c, na=False), "cohort_norm"] = c

PROB_METRICS = {"auroc", "auprc", "brier", "calibration_slope", "calibration_intercept"}
CONF_METRICS = {"f1", "sensitivity", "specificity", "ppv", "npv", "balanced_accuracy"}


def table(title, sub, cols=None):
    print(f"\n=== {title} ({len(sub)} rows) ===")
    if sub.empty:
        print("(none)")
        return
    cols = cols or ["phase", "cohort_norm", "outcome", "model", "scenario", "weight_spec", "metric", "point_estimate"]
    cols = [c for c in cols if c in sub.columns]
    # dedupe for display: one row per key metric
    show = sub[cols].copy()
    if len(show) > 80:
        print(f"(showing first 80 of {len(show)}; see manifest for all)")
        show = show.head(80)
    print(show.to_string(index=False))


# 1) CKD/CVD S1 internal unweighted probabilistic
s1 = M[
    (M["source_file"].str.contains("supplementary_table_s1", na=False))
    & (M["scenario"].astype(str).str.contains("internal", na=False))
    & (M["metric"].isin(PROB_METRICS | {"f1"}))
    & (M["weight_spec"].astype(str).str.contains("unweighted", na=False))
    & (M["threshold_type"].astype(str).isin(["probabilistic", "f1_optimal", ""]))
]
table("S1 internal: probabilistic + f1_optimal", s1[s1["metric"].isin(["auroc", "auprc", "f1"])])

# 2) Primary manuscript LR naive_weighted
prim = M[
    (M["source_file"].str.contains("manuscript_primary_cis", na=False))
    & (M["model"].astype(str).str.contains("logistic", na=False))
]
table("Primary manuscript LR (naive_weighted)", prim)

# 3) Phase 4 model metrics auroc unweighted pre_registered
p4 = M[
    (M["phase"] == "phase4_internal")
    & (M["source_file"].str.endswith("_model_metrics.csv", na=False))
    & (M["metric"] == "auroc")
    & (M["weight_spec"].astype(str).str.contains("unweighted", na=False))
]
table("Phase 4 AUROC (advanced CKM)", p4)

# 4) Phase 5 transport summary
p5 = M[(M["phase"] == "phase5_transportability")]
table("Phase 5 transport", p5[p5["metric"] == "auroc"] if "auroc" in p5["metric"].values else p5)

# 5) Phase F composite
pf = M[
    (M["source_file"].str.contains("table5_phase_f", na=False))
    | (M["source_file"].str.contains("phase_f_definition", na=False) & M["definition"].astype(str).str.contains("post", na=False))
]
table("Phase F composite Stage 4", pf)

# 6) Cross prediction auroc
cp = M[(M["phase"] == "ckd_cvd") & (M["source_file"].str.contains("cross_prediction", na=False))]
table("Cross-prediction", cp[cp["metric"].isin(["auroc", "auroc_delta", "f1"])])

# 7) Confusion-class metrics sample from S1 f1_optimal
conf = M[
    (M["source_file"].str.contains("supplementary_table_s1", na=False))
    & (M["threshold_type"] == "f1_optimal")
    & (M["metric"].isin(CONF_METRICS))
    & (M["scenario"].astype(str).str.contains("internal", na=False))
]
table("S1 confusion-class @ F1-optimal (sample)", conf.groupby(["cohort_norm", "outcome", "model", "metric"]).first().reset_index())

# counts
print("\n=== MANIFEST STATS ===")
print("Total rows:", len(M))
print("Phases:", M["phase"].value_counts().to_dict())
print("Unique metrics:", sorted(M["metric"].dropna().unique().tolist()))
