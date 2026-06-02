# Master results inventory (auto-generated)

Total metric rows harvested: **8957**
Source CSV files scanned: **183**

## By pipeline

- **ckd_cvd**: 7660 rows from 18 files
- **phase4**: 360 rows from 4 files
- **phase5**: 225 rows from 1 files
- **phase6**: 492 rows from 7 files
- **private_exploration**: 220 rows from 3 files

## Models observed

`baseline`, `bayesian_logistic_regression`, `bilstm`, `catboost`, `ckd_augmented`, `cnn_1d`, `decision_tree`, `delta_auroc_aug_minus_base`, `direct_advanced_ckm`, `direct_stage4`, `direct_vs_or`, `ft_transformer`, `gru`, `lightgbm`, `logistic_regression`, `lstm`, `mlp_batchnorm`, `neural_network_deep`, `neural_network_shallow`, `or_combined`, `random_forest`, `stacked_meta`, `stacking_ensemble`, `svm_rbf`, `transformer_encoder`, `xgboost`

## Outcomes observed

`advanced_ckm`, `ckd_lab`, `ckm_stage2_vs_other`, `cvd`, `stage4_ckm`

## Full long-form data

See `MASTER_RESULTS_MANIFEST.csv` for every harvested metric row with `source_file` and `method_note`.

## Not in manifest (non-tabular or row-level)

- `outputs/**/predictions/*.csv` (54 CKD/CVD prediction files)
- `outputs/phase4_internal/*_predictions.parquet`
- ~173 PNG figures (calibration, confusion matrices, ROC)
- Markdown reports (*.md)
