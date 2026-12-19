# Section 6 — Experimental Protocol & Classic Boosting Benchmark (AdaBoost & GBM)

**Role:** Student 4 — Boosting Specialist (AdaBoost & Gradient Boosting)

## Deliverables on This Branch
- `section_6_experiments.md`: Complete experimental protocol covering leak-free 5-fold Stratified Cross-Validation, 80/20 holdout evaluation, inverse-frequency class weighting, single-threaded CPU timing, and hyperparameter grids for all 11 models.
- `classic_boosting_models.py`: `AdaBoostClassifier` and `GradientBoostingClassifier` (GBM) benchmark with `GridSearchCV` tuning and class-imbalance handling.
- `results/classic_boosting_results.csv` & `results/classic_boosting_best_params.csv`.

## Key Results (16 Clinical Datasets, 5-Fold Stratified CV)
| Model | Mean CV Accuracy | Mean CV Macro-F1 | Mean CV ROC-AUC | Mean Train (ms) | Mean Infer (ms/1k) |
|---|---:|---:|---:|---:|---:|
| **GBM** | **85.63%** | **0.8115** | **0.8742** | 206.1 | **10.71** |
| **AdaBoost** | 82.84% | 0.7771 | 0.8546 | **142.9** | 141.61 |

GBM achieves top accuracy on **Heart (Hungarian)** (`84.0%`, `0.887` AUC) and strong performance on CKD (`98.9%`) and COVID-19 Liver (`99.1%`).
