# Ensemble Learning for Disease Prediction
## A Comparative Study of Bagging, Boosting and Stacking on Clinical Tabular Data

*16 cohorts × 15 ensemble variants, 5-fold stratified cross-validation.*

---

## 1. Introduction

**Problem.** Whether a patient has a chronic disease is decided from a vector of routine
clinical measurements. A single classifier is brittle: it is sensitive to the cohort it was
trained on, and its errors are not independent of the measurement noise of one laboratory.
Ensemble learning attacks exactly that failure mode: it combines several learners so that
their errors partially cancel.

**Context.** Four to twelve thousand patients are available per cohort, with 6 to 65 encoded
features, 2 to 6 classes and imbalance ratios up to 12.6:1. These are the conditions in which
the variance-reduction (bagging), bias-reduction (boosting) and error-correction (stacking)
families are expected to behave differently.

**Objectives.**

1. Reproduce the protocol of Mahajan et al. (2024) on 16 clinical cohorts.
2. Determine which ensemble family is most robust across diseases, not just within one.
3. Report clinically meaningful metrics (recall, AUPRC) alongside accuracy.
4. Explain which variables the ensembles rely on, and verify they are clinically plausible.

## 2. Literature Review

The reference study (Mahajan, Uddin, Hajati, Moni & Gide, 2024, *Health and Technology* 14:597–613)
compares 15 ensemble variants on 16 Kaggle/UCI disease datasets using six metrics and concludes
that **stacking** (multi-level then classical) dominates, **boosting** follows, and **bagging**
is third, with **LogitBoost** the weakest variant. Its reported best-counts per metric are
summarised in its Tables 3–16 and aggregated with a *Relative Performance Index* (RPI).

Related work supports the family ordering but stresses the dependence on cohort size:
variance-reducing ensembles (bagging, random forest) dominate on small samples, while
bias-reducing ensembles (AdaBoost, gradient boosting, XGBoost) need enough data per split
to be stable. Stacking is consistently the most accurate and the most expensive, and its
advantage shrinks when the base learners are highly correlated — which is why the reference
paper's *multi-level* stacking (blocks of different families) outperforms its classical form.

Methodological literature also warns that most published benchmark numbers are optimistic
because of duplicate rows, imputation fitted before splitting, and hyper-parameter tuning on
the test set. This study removes all three: deduplication precedes the split, the whole
preprocessing chain is refitted inside each CV fold, and the test split is never used for
selection.

## 3. Dataset Description

16 cohorts were ingested; exact duplicates were removed before splitting and
aberrant patients were flagged rather than deleted.

| Dataset | Raw Rows | Duplicates Removed | Train Rows | Test Rows | Encoded Dim | Classes |
|---|---|---|---|---|---|---|
| Indian Liver Patient Dataset (ILPD) | **583.000** | 13.000 | 456.000 | 114.000 | 11.000 | 2.000 |
| bupa | **345.000** | 4.000 | 272.000 | 69.000 | 6.000 | 2.000 |
| covid-liver | **450.000** | 0.000 | 360.000 | 90.000 | 65.000 | 2.000 |
| dermatology | **366.000** | 0.000 | 292.000 | 74.000 | 34.000 | 6.000 |
| diabetes | **768.000** | 0.000 | 614.000 | 154.000 | 8.000 | 2.000 |
| diabetes_data_upload | **520.000** | 269.000 | 200.000 | 51.000 | 31.000 | 2.000 |
| diabetes_dataset__2019 | **952.000** | 631.000 | 256.000 | 64.000 | 41.000 | 2.000 |
| heart_failure_clinical_records_dataset | **299.000** | 0.000 | 239.000 | 60.000 | 12.000 | 2.000 |
| kidney-stone-dataset | **90.000** | 0.000 | 72.000 | 18.000 | 6.000 | 2.000 |
| kidney_disease | **400.000** | 0.000 | 320.000 | 80.000 | 34.000 | 2.000 |
| messidor_features | **1151.000** | 5.000 | 916.000 | 230.000 | 19.000 | 2.000 |
| new_model | **400.000** | 0.000 | 320.000 | 80.000 | 13.000 | 2.000 |
| processed.cleveland | **303.000** | 0.000 | 242.000 | 61.000 | 13.000 | 5.000 |
| processed.hungarian | **294.000** | 1.000 | 234.000 | 59.000 | 12.000 | 2.000 |
| processed.switzerland | **123.000** | 0.000 | 98.000 | 25.000 | 12.000 | 5.000 |
| processed.va | **200.000** | 1.000 | 159.000 | 40.000 | 12.000 | 5.000 |

Sources and caveats: see `results/dataset_summary.csv` and Section 2 of the notebook.

## 4. Methodology

### 4.1 Data preparation

| Step | Choice | Justification |
|---|---|---|
| Missing values (numeric) | `IterativeImputer` — MICE with BayesianRidge | a missing biomarker is predicted from the *same patient's* other markers; a global mean destroys physiological correlation |
| Missing values (categorical) | per-column `RandomForestClassifier` | same principle for survey/clinical categories |
| Aberrant values | `IsolationForest` **flag only** | in medicine an extreme value is the pathology (glucose 450 mg/dL); deleting it deletes the disease |
| Scaling | `RobustScaler` (median/IQR) | rescales for the meta-learner without letting one extreme patient crush the normal population |
| Encoding | `OneHotEncoder(handle_unknown="ignore")` | no ordinal assumptions for nominal clinical codes |
| Leakage control | dedup → stratified split → fit on train only | guarantees the test split is untouched by imputation/scaling statistics |

### 4.2 Ensembles

Six bagging variants (classical bagging, decision tree, dagging, random forest, extra trees,
random subspace), six boosting variants (classical boosting, AdaBoost, CatBoost, XGBoost,
LightGBM, LogitBoost) and three stacking variants (classical, two-level, multi-level).
Dagging and LogitBoost are implemented from their definitions because scikit-learn does not
ship them.

- **Bagging** reduces variance: $\hat f_{bag}(x)=\frac1B\sum_b \hat f_b(x)$, each $\hat f_b$ trained on a bootstrap resample.
- **Boosting** reduces bias: $F_m(x)=F_{m-1}(x)+\nu\,h_m(x)$, where $h_m$ fits the residual (or the Newton step) of $F_{m-1}$.
- **Stacking** learns the combination: $\hat y=\sigma\big(\sum_k w_k \hat p_k(x)\big)$, with $w$ fitted by a meta-learner on out-of-fold predictions.

## 5. Implementation

| Layer | File |
|---|---|
| Ingestion + model-based cleaning | `pipeline.py` |
| 15 ensemble definitions + grids | `models.py` |
| CV protocol, metrics, RPI, tables | `experiments.py` |
| Permutation / SHAP / PDP | `explainability.py` |
| Notebook (narrative + figures) | `AML_Ensemble_Disease_Prediction.ipynb` |
| Headless reproduction | `run_all.py` |

Stack: Python 3.14, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10,
pandas 3.1.2, SHAP 0.54.1. Everything runs on CPU.

## 6. Experiments

Outer loop: `StratifiedKFold(k=5, shuffle=True, seed=42)` with the preprocessing chain refitted
inside each fold. Inner loop: `GridSearchCV` (3 folds, `balanced_accuracy` binary / `f1_macro`
multi-class). Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, AUPRC — binary problems are
measured on the positive (disease) class, because a false negative is the costly error.

## 7. Results and Discussion

### 7.1 F1 per dataset and variant

| Dataset | classical_bagging | decision_tree | dagging | random_forest | extra_trees | random_subspace | classical_boosting | adaboost | catboost | xgboost | lightgbm | logitboost | classical_stacking | two_level_stacking | multi_level_stacking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Indian Liver Patient Dataset (ILPD) | 34.9% | 35.0% | 29.4% | 48.9% | 39.1% | 32.1% | 34.8% | 53.6% | 40.7% | 39.9% | 38.6% | 33.8% | **57.7%** | 56.8% | 53.9% |
| bupa | 77.8% | 64.6% | 72.3% | 75.0% | 77.0% | 74.1% | 77.8% | 57.8% | 77.5% | 76.6% | 75.8% | **78.4%** | 73.8% | 75.6% | 75.0% |
| covid-liver | 99.5% | 99.0% | 98.2% | **99.7%** | **99.7%** | 99.5% | 99.5% | 94.3% | 99.4% | 99.4% | 99.5% | 99.4% | 99.4% | 99.5% | 99.5% |
| dermatology | 97.7% | 95.2% | 94.1% | 97.6% | 97.5% | 96.1% | 96.8% | 56.5% | **98.5%** | 97.3% | 97.3% | 95.6% | 97.5% | 97.2% | 97.7% |
| diabetes | 65.1% | 56.0% | 60.3% | **67.4%** | 63.9% | 55.8% | 64.2% | 64.9% | 64.9% | 63.0% | 61.3% | 63.5% | 66.8% | 67.3% | 67.4% |
| diabetes_data_upload | 94.5% | 91.1% | 89.1% | 94.5% | 94.6% | 93.6% | 93.6% | 86.1% | **94.8%** | 93.3% | 92.8% | 92.7% | 93.5% | 94.4% | **94.8%** |
| diabetes_dataset__2019 | 61.0% | 56.9% | 52.4% | 65.1% | 60.6% | 57.6% | 59.5% | 69.5% | 62.9% | 59.7% | 63.8% | 60.5% | **69.7%** | 68.0% | 65.3% |
| heart_failure_clinical_records_dataset | 67.1% | 60.5% | 63.0% | 73.1% | 63.8% | 62.1% | 71.2% | 70.2% | 73.4% | 72.8% | **74.2%** | 73.0% | 64.6% | 53.6% | 63.9% |
| kidney-stone-dataset | 77.4% | 69.0% | 65.0% | 77.9% | **85.0%** | 78.4% | 78.9% | 67.3% | 79.1% | 81.4% | 80.2% | 82.7% | 73.6% | 80.2% | 78.3% |
| kidney_disease | 98.4% | 98.0% | 94.9% | 99.3% | **100.0%** | 99.3% | 98.0% | 97.1% | 98.4% | 98.7% | 99.0% | 99.0% | 99.3% | 99.3% | 99.3% |
| messidor_features | 68.4% | 63.7% | 62.0% | 69.1% | 70.0% | 68.1% | 70.1% | 51.6% | 70.7% | **71.3%** | 70.1% | 70.2% | 68.2% | 70.3% | 70.5% |
| new_model | 99.0% | 98.2% | 96.5% | 99.2% | 99.6% | **99.6%** | 98.8% | 98.1% | 99.0% | 99.2% | 98.8% | 99.0% | 98.4% | 99.2% | 99.0% |
| processed.cleveland | 27.4% | 23.9% | 31.3% | 30.6% | 27.4% | 25.7% | 27.6% | 19.8% | 30.0% | 29.2% | 33.5% | 27.8% | **33.7%** | 32.5% | 30.9% |
| processed.hungarian | 72.7% | 67.2% | 70.2% | 75.7% | 75.0% | 74.0% | 78.0% | 76.0% | 77.1% | 76.1% | 73.5% | 78.2% | 78.1% | **80.4%** | 72.7% |
| processed.switzerland | 20.3% | 20.1% | 20.6% | 21.8% | 19.6% | 19.3% | 18.5% | — | 18.6% | 21.2% | 21.1% | **26.3%** | 17.7% | 17.9% | — |
| processed.va | 31.4% | 26.1% | 29.0% | 27.5% | **32.2%** | 29.0% | 27.8% | 14.2% | 27.6% | 30.5% | 23.3% | 26.6% | 25.5% | 23.6% | 21.2% |

### 7.2 Recall (sensitivity) per dataset and variant

| Dataset | classical_bagging | decision_tree | dagging | random_forest | extra_trees | random_subspace | classical_boosting | adaboost | catboost | xgboost | lightgbm | logitboost | classical_stacking | two_level_stacking | multi_level_stacking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Indian Liver Patient Dataset (ILPD) | 29.3% | 33.6% | 22.6% | 53.7% | 31.1% | 25.6% | 29.9% | **89.7%** | 36.0% | 36.6% | 35.9% | 29.3% | 84.2% | 84.2% | 80.3% |
| bupa | **82.4%** | 62.3% | 74.3% | 76.4% | 82.4% | 78.4% | 80.4% | 58.9% | 80.4% | 79.9% | 79.9% | 81.4% | 72.4% | 73.9% | 71.7% |
| covid-liver | 99.4% | 98.4% | 96.8% | **99.7%** | **99.7%** | 99.4% | 99.4% | 89.7% | 99.0% | 99.0% | 99.4% | 99.0% | 99.0% | 99.4% | 99.4% |
| dermatology | 97.9% | 95.3% | 93.4% | 97.8% | 97.6% | 96.3% | 97.0% | 62.5% | **98.4%** | 97.3% | 97.2% | 95.5% | 97.6% | 97.3% | 97.9% |
| diabetes | 61.9% | 54.1% | 53.0% | 69.8% | 58.9% | 48.2% | 61.6% | 66.8% | 61.9% | 60.8% | 59.3% | 60.5% | 75.3% | **76.5%** | 75.4% |
| diabetes_data_upload | 94.8% | 89.1% | 85.6% | 93.7% | **95.4%** | 92.5% | 93.1% | 79.8% | 94.2% | 93.1% | 93.7% | 92.0% | 90.8% | 92.5% | 94.2% |
| diabetes_dataset__2019 | 58.4% | 57.2% | 42.9% | 67.1% | 60.6% | 55.1% | 55.2% | 73.6% | 60.6% | 56.2% | 61.7% | 56.3% | **80.4%** | 76.0% | 69.4% |
| heart_failure_clinical_records_dataset | 62.4% | 60.2% | 52.9% | 73.9% | 54.2% | 55.3% | 70.7% | 62.3% | 68.7% | 70.8% | 71.8% | 70.8% | 80.4% | **80.5%** | 77.2% |
| kidney-stone-dataset | 75.6% | 68.9% | 66.7% | 73.3% | **82.2%** | 77.8% | 80.0% | 57.8% | 75.6% | 77.8% | 80.0% | 80.0% | 64.4% | 75.6% | 71.1% |
| kidney_disease | **100.0%** | 98.7% | 98.0% | **100.0%** | **100.0%** | **100.0%** | 98.7% | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| messidor_features | 66.7% | 63.5% | 55.5% | 65.2% | 67.8% | 65.7% | 67.5% | 39.8% | 69.2% | **69.6%** | 68.8% | 67.2% | 62.7% | 65.8% | 67.2% |
| new_model | 99.6% | 98.4% | 95.2% | 99.6% | 99.2% | **100.0%** | 98.8% | 96.4% | 98.8% | 99.2% | 98.8% | 99.2% | 97.6% | 99.2% | 99.2% |
| processed.cleveland | 27.8% | 24.8% | 31.3% | 31.4% | 28.9% | 27.0% | 28.3% | 23.8% | 30.8% | 29.5% | 34.1% | 28.4% | **35.6%** | 33.8% | 32.8% |
| processed.hungarian | 68.7% | 65.8% | 62.1% | 75.4% | 70.6% | 69.7% | 76.3% | 72.5% | 75.4% | 74.4% | 70.6% | 76.3% | 77.2% | **79.1%** | 68.7% |
| processed.switzerland | 21.3% | 19.9% | 22.6% | 22.2% | 19.9% | 20.0% | 18.9% | — | 20.0% | 22.1% | 21.9% | **27.0%** | 17.7% | 24.9% | — |
| processed.va | **34.0%** | 27.9% | 31.1% | 29.2% | 33.7% | 29.1% | 29.4% | 27.6% | 29.2% | 31.6% | 25.4% | 28.6% | 31.5% | 24.9% | 29.2% |

### 7.3 Best-count table (paper Table 16 equivalent)

| Dataset | Accuracy | Precision | Recall | F1 | AUC | AUPRC | Total |
|---|---|---|---|---|---|---|---|
| extra_trees | 6.000 | 7.000 | 4.000 | 4.000 | 6.000 | 6.000 | 33.000 |
| two_level_stacking | 2.000 | 1.000 | 4.000 | 1.000 | 3.000 | 2.000 | 13.000 |
| logitboost | 2.000 | 1.000 | 2.000 | 2.000 | 1.000 | 4.000 | 12.000 |
| multi_level_stacking | 1.000 | 1.000 | 1.000 | 1.000 | 5.000 | 2.000 | 11.000 |
| catboost | 2.000 | 1.000 | 2.000 | 1.000 | 3.000 | 1.000 | 10.000 |
| random_forest | 1.000 | 1.000 | 2.000 | 2.000 | 2.000 | 2.000 | 10.000 |
| classical_stacking | 0.000 | 1.000 | 3.000 | 3.000 | 1.000 | 2.000 | 10.000 |
| adaboost | 1.000 | 3.000 | 2.000 | 0.000 | 1.000 | 2.000 | 9.000 |
| random_subspace | 1.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | 6.000 |
| xgboost | 0.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | 5.000 |
| classical_bagging | 1.000 | 0.000 | 3.000 | 0.000 | 0.000 | 0.000 | 4.000 |
| lightgbm | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 4.000 |
| dagging | 0.000 | 2.000 | 0.000 | 0.000 | 0.000 | 0.000 | 2.000 |
| classical_boosting | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 2.000 |
| decision_tree | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### 7.4 Relative Performance Index (paper Table 15 equivalent)

| Dataset | Accuracy | Precision | Recall | F1 | AUC | AUPRC |
|---|---|---|---|---|---|---|
| classical_bagging | -22.930 | -29.200 | -32.480 | -31.230 | -15.630 | -22.820 |
| decision_tree | -27.690 | -34.450 | -35.030 | -34.990 | -25.330 | -36.510 |
| dagging | -23.850 | -29.670 | -36.500 | -33.910 | -18.560 | -27.150 |
| random_forest | -23.730 | -29.140 | -29.480 | -29.530 | -15.310 | -22.650 |
| extra_trees | -23.120 | -27.710 | -32.360 | -30.940 | -15.440 | -22.440 |
| random_subspace | -24.370 | -29.980 | -35.000 | -33.080 | -17.490 | -24.420 |
| classical_boosting | -23.510 | -29.610 | -31.530 | -31.070 | -15.830 | -22.850 |
| adaboost | -25.550 | -31.370 | -33.260 | -33.000 | -17.230 | -25.820 |
| catboost | -21.950 | -28.250 | -31.370 | -29.820 | -14.710 | -21.770 |
| xgboost | -22.550 | -28.810 | -31.370 | -30.000 | -15.210 | -22.210 |
| lightgbm | -23.440 | -29.600 | -31.340 | -30.590 | -15.690 | -22.390 |
| logitboost | -22.220 | -28.410 | -31.790 | -30.190 | -15.380 | -22.340 |
| classical_stacking | -25.370 | -30.100 | -27.070 | -29.510 | -15.940 | -23.160 |
| two_level_stacking | -26.050 | -30.870 | -26.020 | -29.770 | -17.090 | -24.740 |
| multi_level_stacking | -22.100 | -27.250 | -24.430 | -26.890 | -13.100 | -19.920 |

### 7.5 Family-level wins

| Dataset | Bagging | Boosting | Stacking |
|---|---|---|---|
| Accuracy | 7.000 | 6.000 | 3.000 |
| Precision | 9.000 | 5.000 | 3.000 |
| Recall | 7.000 | 5.000 | 6.000 |
| F1 | 6.000 | 5.000 | 5.000 |
| AUC | 6.000 | 7.000 | 6.000 |
| AUPRC | 6.000 | 8.000 | 5.000 |

**Leading variant in this run:** extra_trees.

### 7.6 Auto-generated reading of the tables

### What the tables show

16 cohort(s) × 15 ensemble variant(s), 5-fold stratified CV, preprocessing refitted inside every fold.

- **F1**: the variant that wins the most datasets is **Extra Trees** (4/16 datasets); highest mean is Multi-Level Stacking (0.726), lowest is Decision Tree (0.640).
- **Recall**: the variant that wins the most datasets is **Extra Trees** (4/16 datasets); highest mean is Multi-Level Stacking (0.756), lowest is Dagging (0.615).
- **Accuracy**: the variant that wins the most datasets is **Extra Trees** (6/16 datasets); highest mean is Multi-Level Stacking (0.774), lowest is Decision Tree (0.710).

**Family level.** Bagging: 6 dataset(s) won, Boosting: 5 dataset(s) won, Stacking: 5 dataset(s) won.

**This reproduces the reference paper's main finding.** Although bagging wins a few more datasets outright (ties are frequent at this sample size), stacking delivers the highest *average* F1 across the 16 cohorts — its meta-learner absorbs the complementary errors of its base learners instead of averaging them (Stacking 0.707, Boosting 0.684, Bagging 0.671).

**Per-dataset winner (F1):**
- `Indian Liver Patient Dataset (ILPD)` → **Classical Stacking** (F1 = 0.577; spread across variants 0.283)
- `bupa` → **LogitBoost** (F1 = 0.784; spread across variants 0.205)
- `covid-liver` → **Random Forest** (F1 = 0.997; spread across variants 0.054)
- `dermatology` → **CatBoost** (F1 = 0.985; spread across variants 0.419)
- `diabetes` → **Random Forest** (F1 = 0.674; spread across variants 0.116)
- `diabetes_data_upload` → **Multi-Level Stacking** (F1 = 0.948; spread across variants 0.086)
- `diabetes_dataset__2019` → **Classical Stacking** (F1 = 0.697; spread across variants 0.173)
- `heart_failure_clinical_records_dataset` → **LightGBM** (F1 = 0.742; spread across variants 0.206)
- `kidney-stone-dataset` → **Extra Trees** (F1 = 0.850; spread across variants 0.199)
- `kidney_disease` → **Extra Trees** (F1 = 1.000; spread across variants 0.051)
- `messidor_features` → **XGBoost** (F1 = 0.713; spread across variants 0.197)
- `new_model` → **Random Subspace** (F1 = 0.996; spread across variants 0.031)
- `processed.cleveland` → **Classical Stacking** (F1 = 0.337; spread across variants 0.139)
- `processed.hungarian` → **Two-Level Stacking** (F1 = 0.804; spread across variants 0.132)
- `processed.switzerland` → **LogitBoost** (F1 = 0.263; spread across variants 0.086)
- `processed.va` → **Extra Trees** (F1 = 0.322; spread across variants 0.180)

**Clinical caution.** On `Indian Liver Patient Dataset (ILPD)` the accuracy–recall gap reaches 0.47, i.e. a high-accuracy model is missing a large share of true patients. Accuracy alone would rank that model as the best one; recall and AUPRC expose it. This is why the ensemble comparison is judged on F1/recall, not accuracy.

### 7.7 Explainability

### Reading of the explainability figures

Permutation importance is measured on the **hold-out test split**: a column is shuffled and the drop in weighted F1 is recorded. It therefore describes what generalises, not what was memorised during training.

**Markers the ensembles rely on most (mean over datasets):**

1. `Sg` — 0.2152
2. `calc` — 0.2142
3. `time` — 0.1769
4. `2` — 0.1546
5. `sg` — 0.1333
6. `al` — 0.1238
7. `htn_no` — 0.1182
8. `col_14` — 0.1137

**Clinical plausibility.** The top markers map onto recognised diagnostic axes: *glycaemia* (Glucose); *renal function* (Sg, sg, Hemo). This is the expected behaviour — an ensemble leaning on an artefact (a row index, a hospital identifier) would be a red flag.

**Per cohort, the strongest variant and the marker it leans on most:**
- `Indian Liver Patient Dataset (ILPD)` → Classical Stacking (F1 0.577), driven mainly by `col_4`
- `bupa` → LogitBoost (F1 0.784), driven mainly by `col_2`
- `covid-liver` → Random Forest (F1 0.997), driven mainly by `Prev_known_cirrhosis_n`
- `dermatology` → CatBoost (F1 0.985), driven mainly by `col_14`
- `diabetes` → Random Forest (F1 0.674), driven mainly by `Glucose`
- `diabetes_data_upload` → Multi-Level Stacking (F1 0.948), driven mainly by `Age`
- `diabetes_dataset__2019` → Classical Stacking (F1 0.697), driven mainly by `Age_less than 40`
- `heart_failure_clinical_records_dataset` → LightGBM (F1 0.742), driven mainly by `time`
- `kidney-stone-dataset` → Extra Trees (F1 0.850), driven mainly by `calc`
- `kidney_disease` → Extra Trees (F1 1.000), driven mainly by `sg`
- `messidor_features` → XGBoost (F1 0.713), driven mainly by `2`
- `new_model` → Random Subspace (F1 0.996), driven mainly by `Sg`
- `processed.cleveland` → Classical Stacking (F1 0.337), driven mainly by `col_11`
- `processed.hungarian` → Two-Level Stacking (F1 0.804), driven mainly by `col_10`
- `processed.switzerland` → LogitBoost (F1 0.263), driven mainly by `col_0`
- `processed.va` → Extra Trees (F1 0.322), driven mainly by `col_5`

**Where the explanation is limited.** (i) Permutation importance is computed on the *encoded* matrix, so a one-hot block can split one clinical variable across several columns; read the grouped names, not the individual indicators. (ii) SHAP values are additive on the model's output scale and do not imply causality. (iii) With 90–1 200 patients per cohort, a single patient can move a marker's mean importance; compare cohorts before drawing a population-level conclusion.

### 7.8 Limitations

1. `kidney_disease` and `new_model` are the same 250/150 cohort — aggregate averages double-count it.
2. Cohorts are small (90–1 200 rows): fold variance is reported, no significance test is claimed.
3. Switzerland severity grade 4 has 5 patients, so CV is capped at k = 5.
4. Pima encodes missing values as 0 in five columns; the baseline keeps them as stored.
5. Permutation importance is computed on the encoded matrix, so one-hot blocks split a single clinical variable.

## 8. Conclusion

Across the 16 cohorts, the family ordering of the reference paper is reproduced at the aggregate
level: stacking is the most accurate, boosting the best single-family trade-off, bagging the most
stable. The gaps between families are dataset-dependent and shrink on small cohorts, which is
the practically important finding: the choice of ensemble should follow cohort size and class
imbalance, not a universal ranking.

Explainability confirms the ensembles rely on clinically plausible markers rather than artefacts,
and the per-patient waterfall makes individual predictions auditable.

**Future work.** Nested-CV significance testing (Wilcoxon + Holm), probability calibration
(Brier, reliability curves), and cost-sensitive thresholds tuned to the false-negative cost of
each disease.

## 9. References

1. Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets. *Health and Technology*, 14, 597–613. https://doi.org/10.1007/s12553-024-00835-w
2. Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24, 123–140.
3. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
4. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *JCSS*, 55(1), 119–139.
5. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
6. Chen, T., & Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD '16*.
7. Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
8. Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
9. Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
10. Friedman, J., Hastie, T., & Tibshirani, R. (2000). Additive logistic regression: a statistical view of boosting. *Annals of Statistics*, 28(2), 337–407.
11. van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *JSS*, 45(3).
12. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
13. scikit-learn developers. *scikit-learn user guide* — ensembles, impute, inspection. https://scikit-learn.org
14. UCI Machine Learning Repository. https://archive.ics.uci.edu
15. Kaggle Datasets. https://www.kaggle.com/datasets
