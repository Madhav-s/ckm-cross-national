# PRIVATE EXPLORATION ONLY — NOT FOR MANUSCRIPT INCLUSION

Post-hoc comparison of four exploratory architectures against locked Phase 4 internal validation (unweighted, 67/33 split, 23 Set B features). These models are for personal learning and professor discussion only.

## NHANES — AUROC vs Phase 4 (unweighted test set)

| Post-hoc model | AUROC | 95% bootstrap CI | Phase 4 reference |
| --- | ---: | --- | --- |
| decision_tree | 0.684 | (0.655, 0.713) | RF 0.775 |
| cnn_1d | 0.791 (replicate mean 0.787, SD 0.003) | (0.767, 0.813) | logreg 0.779, shallow NN 0.786 |
| lstm | 0.747 (replicate mean 0.737, SD 0.011) | (0.721, 0.771) | logreg 0.779, shallow NN 0.786 |
| bayesian_logistic_regression | 0.778 | (0.753, 0.802) | logreg 0.779 |

## KNHANES — AUROC vs Phase 4

| Post-hoc model | AUROC | 95% bootstrap CI | Phase 4 reference |
| --- | ---: | --- | --- |
| decision_tree | 0.789 | (0.772, 0.806) | RF 0.825 |
| cnn_1d | 0.834 (replicate mean 0.831, SD 0.004) | (0.819, 0.850) | logreg 0.827, shallow NN 0.836 |
| lstm | 0.774 (replicate mean 0.765, SD 0.011) | (0.757, 0.792) | logreg 0.827, shallow NN 0.836 |
| bayesian_logistic_regression | 0.827 | (0.812, 0.844) | logreg 0.827 |

## Interpretation

### Decision tree vs random forest
On NHANES, a single tuned decision tree (AUROC 0.684) underperformed the Phase 4 random forest (0.775), as expected for a high-variance partition without ensembling. On KNHANES, the gap was similar (0.789 vs RF 0.825).

### 1D-CNN and LSTM vs logistic regression / shallow NN
- **NHANES:** CNN mean replicate AUROC 0.787 (SD 0.003); LSTM 0.737 (SD 0.011). Classical logreg 0.779 and shallow NN 0.786 remained stronger, consistent with Phase 4 rationale for excluding pseudo-sequential architectures on tabular Set B.
- **KNHANES:** CNN mean replicate AUROC 0.831 (SD 0.004); LSTM 0.765 (SD 0.011). Classical logreg 0.827 and shallow NN 0.836 remained stronger, consistent with Phase 4 rationale for excluding pseudo-sequential architectures on tabular Set B.

### Bayesian vs frequentist logistic regression
Weakly informative Normal(0, 2) priors on intercept and coefficients (Laplace approximation after MAP fit). Posterior mean test AUROC and coefficient HDIs are in `bayesian_logreg_posteriors_*.csv`. Top-|coefficient| features should be compared to L2 logreg from Phase 4; direction and relative ranking are typically similar, with posteriors quantifying uncertainty.

## Outputs
- `posthoc_models_nhanes.csv` / `posthoc_models_knhanes.csv`
- `bayesian_logreg_posteriors_nhanes.csv` / `bayesian_logreg_posteriors_knhanes.csv`