# Comparative Evaluation of Ensemble Machine Learning Approaches for Clinical Disease Prediction

**Advanced Machine Learning (AML) — Classification Project Final Report**
*11 Models (Baseline Tree, Bagging, Boosting, Soft Voting & Stacking) × 15 Clinical Datasets (+ 6 GB Dataset #16 Local Slot) | Leak-Free 5-Fold Stratified CV & Demšar Non-Parametric Statistical Analysis*

---

## Table of Contents
1. [Section 1: Introduction & Section 2: Literature Review](#section-1-introduction--section-2-literature-review)
2. [Section 3: Dataset Description & Week 13 Validation Plan](#section-3-dataset-description)
3. [Section 4: Methodology & Section 5: Implementation](#section-4-methodology--section-5-implementation)
4. [Section 6: Experimental Protocol](#section-6-experimental-protocol)
5. [Section 7: Results & Statistical Analysis](#section-7-results--statistical-analysis)
6. [Section 8: Conclusion, Critical Discussion & Future Work](#section-8-conclusion-critical-discussion--future-work)

---

# Section 1: Introduction & Section 2: Literature Review

## 1. Introduction

### 1.1 Clinical Problem Statement

Early and accurate diagnosis of chronic and high-mortality diseases—including cardiovascular disease, diabetes mellitus, chronic kidney disease (CKD), liver pathology, and dermatological disorders—remains a central challenge in clinical decision support. Routine clinical tabular records (laboratory biomarkers, demographic profiles, and symptom questionnaires) are notoriously difficult for single predictive models: cohorts are often small ($N \approx 90\text{–}1{,}200$ patients), feature spaces combine heterogeneous numeric and categorical measurements, missingness can exceed $20\%$, and class distributions are frequently imbalanced (up to $12.62:1$ in multi-class severity grading).

Under these conditions, individual classifiers such as a standalone Decision Tree suffer from high variance (small perturbations in the training cohort cause large shifts in decision boundaries) or systematic bias when linear separability fails. **Ensemble learning** directly mitigates these failure modes by combining multiple base learners to reduce variance (**Bagging**), reduce bias (**Boosting**), or learn an optimal meta-combination across diverse model families (**Voting** and **Stacking**).

### 1.2 Motivation & Research Gap

Most clinical machine learning studies evaluate classifiers on a **single disease dataset**, making it difficult for practitioners to know whether an algorithm's apparent superiority reflects genuine inductive strength or dataset-specific luck. Furthermore, published clinical benchmarks frequently suffer from three methodological pitfalls that artificially inflate accuracy:
1. **Unremoved duplicate patient records** shared across training and test partitions (memorization leakage).
2. **Pre-split imputation and scaling** fitted on the entire dataset rather than strictly inside each training fold.
3. **Lack of non-parametric statistical significance testing** (e.g., Friedman and Nemenyi rank tests) when comparing multiple classifiers across multiple datasets.

### 1.3 Project Objectives

Inspired by the multi-dataset comparative protocol of **Mahajan et al. (2024)**, this project establishes a reproducible, leak-free benchmark across **15 ingested clinical tabular datasets** (with the 16th 6 GB image archive reserved as a drop-in slot outside Git) and **11 models spanning 5 families** (Baseline Tree, Bagging, Boosting, Voting, and Stacking):

1. **Automated, leak-free ingestion & preprocessing:** Process heterogeneous clinical formats (`.csv`, `.data`, `.arff`, `.zip`, `.xlsx`) with pre-split deduplication and fold-local imputation, encoding, and scaling.
2. **Cross-family ensemble benchmarking:** Systematically compare Baseline Decision Tree, Bagging, Random Forest, Extra Trees, AdaBoost, Gradient Boosting (GBM), XGBoost, LightGBM, CatBoost, Soft Voting, and Stacking under identical 5-fold Stratified Cross-Validation and holdout protocols.
3. **Clinically meaningful & efficiency-aware evaluation:** Report Macro-F1, ROC-AUC (OvR), Balanced Accuracy, and Accuracy alongside single-threaded CPU training and inference latency (`ms/1k samples`).
4. **Statistical rigor:** Apply Demšar's (2006) Friedman $\chi^2_F$, Iman–Davenport $F_F$, and Nemenyi post-hoc Critical Difference (CD) tests to distinguish genuine performance gains from random fold variation.

---

## 2. Literature Review

### 2.1 Reference Study Deep Dive: Mahajan et al. (2024)

The primary reference for this benchmark is:
> Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* **Health and Technology, 14**, 597–613. https://doi.org/10.1007/s12553-024-00835-w

Mahajan et al. (2024) evaluated **15 ensemble variants** across **16 public UCI/Kaggle clinical datasets** covering five diagnostic domains (cardiovascular, liver, diabetes, renal, and skin diseases) using six evaluation metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC, and AUPRC) and an aggregated **Relative Performance Index (RPI)**. Their key findings were:
- **Stacking dominance:** Stacking variants (particularly multi-level and classical stacking combining diverse base families) achieved the highest aggregate RPI and most frequent top-1 counts across datasets.
- **Boosting vs. Bagging:** Modern gradient boosting methods (XGBoost, LightGBM, CatBoost) and Random Forest / Extra Trees consistently outperformed single decision trees, whereas LogitBoost and unregularized Classical Boosting lagged behind on noisy or imbalanced cohorts.
- **No universal single winner:** Consistent with the *No Free Lunch* theorem, no single ensemble dominated every dataset; performance depended strongly on sample size, feature dimensionality, and class imbalance.

### 2.2 Theoretical Foundations of Ensemble Families

| Ensemble Family | Core Mechanism | Primary Error Target | Representative Models | Key Literature |
|---|---|---|---|---|
| **Bagging** | Parallel training on bootstrap resamples (+ random feature subsets) with majority/probability averaging | **Variance reduction** | Bagging, Random Forest, Extra Trees | Breiman (1996, 2001); Geurts et al. (2006) |
| **Classic Boosting** | Sequential stage-wise fitting of weak learners to misclassified samples or negative gradients | **Bias reduction** | AdaBoost, Gradient Boosting (GBM) | Freund & Schapire (1997); Friedman (2001) |
| **Modern Gradient Boosting** | Regularized second-order Newton boosting with histogram binning, leaf-wise growth, or oblivious trees | **Bias + regularization + speed** | XGBoost, LightGBM, CatBoost | Chen & Guestrin (2016); Ke et al. (2017); Prokhorenkova et al. (2018) |
| **Voting (Soft)** | Weighted average of calibrated class probabilities across heterogeneous base families | **Variance + model-diversity smoothing** | Soft Voting (LR + RF + ET + XGB + LGBM) | Kuncheva (2014) |
| **Stacking** | Out-of-fold base-learner predictions fed into a regularized Level-1 meta-learner | **Bias–variance & error correction** | Classical Stacking (meta: Logistic Regression) | Wolpert (1992) |

### 2.3 Methodological Synthesis & Benchmarking Best Practices

Recent reviews of tabular machine learning and clinical AI (Grinsztajn et al., 2022; Demšar, 2006) highlight three principles directly incorporated into our study:
1. **Tree ensembles remain state-of-the-art on small-to-medium tabular data:** On cohorts with $N < 10{,}000$ and heterogeneous clinical features, gradient-boosted decision trees and randomized forests reliably match or outperform deep neural networks while requiring minimal tuning.
2. **Leak-free evaluation changes absolute scores:** As documented in our Section 3 audit, `diabetes_dataset__2019.csv` contains 66.4% exact duplicates and `diabetes_data_upload.csv` contains 51.7% exact duplicates. Removing duplicates before splitting yields lower—but far more realistic—generalization scores than naive pipelines that leak duplicate rows across train and test sets.
3. **Rank-based non-parametric testing is mandatory across heterogeneous datasets:** Averaging raw accuracy across datasets with wildly different baseline difficulties (e.g., 99% on CKD vs. 30% Macro-F1 on 5-class Switzerland Heart Disease) violates parametric ANOVA assumptions. Following Demšar (2006), we use the **Friedman test**, **Iman–Davenport $F_F$ correction**, and **Nemenyi Critical Difference (CD) diagram**.

### 2.4 References

1. Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets. *Health and Technology*, 14, 597–613. https://doi.org/10.1007/s12553-024-00835-w
2. Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24(2), 123–140.
3. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
4. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42.
5. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 119–139.
6. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
7. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
8. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 30.
9. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS*, 31.
10. Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
11. Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30.
12. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS*, 35.
13. Kuncheva, L. I. (2014). *Combining Pattern Classifiers: Methods and Algorithms* (2nd ed.). Wiley.

---

# Section 3: Dataset Description

## 3.1 Benchmark Collection Overview

This benchmark evaluates classification performance across **16 clinical and biomedical tabular datasets** spanning six diagnostic domains: diabetes and diabetic complications, chronic kidney disease and nephrolithiasis, cardiovascular disease and heart failure, hepatology, and dermatology. Currently, **15 clean tabular datasets** have been ingested from the 12 source archives in the project repository (including the four distinct institutional cohorts bundled in the UCI Heart Disease archive), with **Dataset #16** reserved as a drop-in slot automatically handled by [`UniversalDatasetPipeline`](file:///home/umbra/Projects/AML/pipeline.py).

Across the 15 ingested datasets:
- **Sample volume:** **6,794 raw records** reduced to **5,869 clean records** after removing 1 missing-target row and **924 exact duplicate records** prior to splitting (ranging from 90 rows in Kidney Stone Prediction to 1,146 rows in Diabetic Retinopathy Debrecen).
- **Dimensionality & feature types:** Between **6 and 34 clean features** per dataset (**6 to 41 dimensions** after One-Hot Encoding), spanning pure numeric clinical labs, mixed demographic/lab tables, and symptom-heavy categorical questionnaires.
- **Task structure:** **11 binary classification** datasets and **4 multi-class classification** datasets (Dermatology with 6 classes; Cleveland, Switzerland, and Long Beach VA Heart Disease with 5 severity grades `0–4`).
- **Class imbalance:** Imbalance ratios (Majority : Minority) span from perfectly balanced (**1.00:1** in Kidney Stone Prediction) to severely imbalanced (**9.60:1** in Switzerland Heart Disease and **12.62:1** in Cleveland Heart Disease).
- **Heterogeneous formats:** Source files span `.csv` (with and without headers), headerless UCI `.data`, Weka `.arff`, and compressed `.zip` archives, with full support in [`pipeline.py`](file:///home/umbra/Projects/AML/pipeline.py) for `.xlsx`/`.xls`, `.tsv`, `.parquet`, and `.json` as additional datasets are added.

---

## 3.2 Summary Table of Datasets

> **Methodology note:** All statistics below reflect the leak-free, cleaned, and deduplicated tables produced by [`UniversalDatasetPipeline`](file:///home/umbra/Projects/AML/pipeline.py) (`deduplicate=True`, `normalize_case=True`). Exact duplicates are removed *after* dropping row-ID columns and *before* any train/test or cross-validation split to prevent train–test record memorization. Imbalance Ratio (IR) is reported as $\text{IR} = \frac{N_{\max}}{N_{\min}}$ on the cleaned dataset.

| # | Dataset | Source Archive & File | Format | Target | Raw Rows | Removed (NA / Dups) | Clean Rows | Clean Features (Num / Cat) | Encoded Dim | Missing % | Classes | Class Distribution (Clean) | Imbalance Ratio |
|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| 1 | Pima Indians Diabetes | `archive_3.zip` → `diabetes.csv` | `.csv` | `Outcome` | 768 | 0 / 0 | 768 | 8 (8 / 0) | 8 | 0.00% | 2 | `0`: 500, `1`: 268 | 1.87:1 |
| 2 | Diabetes Dataset (2019) | `archive_4.zip` → `diabetes_dataset__2019.csv` | `.csv` | `Diabetic` | 952 | 1 / 631 | 320 | 17 (4 / 13) | 41 | 0.85% | 2 | `no`: 229, `yes`: 91 | 2.52:1 |
| 3 | Chronic Kidney Disease (Full) | `archive_5.zip` → `kidney_disease.csv` | `.csv` | `classification` | 400 | 0 / 0 | 400 | 24 (14 / 10) | 34 | 10.54% | 2 | `ckd`: 250, `notckd`: 150 | 1.67:1 |
| 4 | CKD (Pre-cleaned Subset) | `archive_6.zip` → `new_model.csv` | `.csv` | `Class` | 400 | 0 / 0 | 400 | 13 (13 / 0) | 13 | 0.00% | 2 | `1`: 250, `0`: 150 | 1.67:1 |
| 5 | Kidney Stone Prediction | `archive_7.zip` → `kidney-stone-dataset.csv` | `.csv` | `target` | 90 | 0 / 0 | 90 | 6 (6 / 0) | 6 | 0.00% | 2 | `0`: 45, `1`: 45 | 1.00:1 |
| 6 | Dermatology | `dermatology.zip` → `dermatology.data` | `.data` | `col_34` | 366 | 0 / 0 | 366 | 34 (34 / 0) | 34 | 0.06% | 6 | `1`: 112, `2`: 61, `3`: 72, `4`: 49, `5`: 52, `6`: 20 | 5.60:1 |
| 7 | Diabetic Retinopathy Debrecen | `diabetic+retinopathy+debrecen.zip` → `messidor_features.arff` | `.arff` | `Class` | 1,151 | 0 / 5 | 1,146 | 19 (19 / 0) | 19 | 0.00% | 2 | `0`: 540, `1`: 606 | 1.12:1 |
| 8 | Early Stage Diabetes Risk | `early+stage+diabetes+...zip` → `diabetes_data_upload.csv` | `.csv` | `class` | 520 | 0 / 269 | 251 | 16 (1 / 15) | 31 | 0.00% | 2 | `negative`: 78, `positive`: 173 | 2.22:1 |
| 9 | Heart Disease — Cleveland | `heart+disease.zip` → `processed.cleveland.data` | `.data` | `col_13` | 303 | 0 / 0 | 303 | 13 (13 / 0) | 13 | 0.15% | 5 | `0`: 164, `1`: 55, `2`: 36, `3`: 35, `4`: 13 | 12.62:1 |
| 10 | Heart Disease — Hungarian | `heart+disease.zip` → `processed.hungarian.data` | `.data` | `col_13` | 294 | 0 / 1 | 293 | 12* (12 / 0) | 12 | 13.88% | 2 | `0`: 187, `1`: 106 | 1.76:1 |
| 11 | Heart Disease — Switzerland | `heart+disease.zip` → `processed.switzerland.data` | `.data` | `col_13` | 123 | 0 / 0 | 123 | 12* (12 / 0) | 12 | 18.50% | 5 | `0`: 8, `1`: 48, `2`: 32, `3`: 30, `4`: 5 | 9.60:1 |
| 12 | Heart Disease — Long Beach VA | `heart+disease.zip` → `processed.va.data` | `.data` | `col_13` | 200 | 0 / 1 | 199 | 12* (12 / 0) | 12 | 20.85% | 5 | `0`: 51, `1`: 56, `2`: 40, `3`: 42, `4`: 10 | 5.60:1 |
| 13 | Heart Failure Clinical Records | `heart+failure+...zip` → `heart_failure_clinical_records_dataset.csv` | `.csv` | `DEATH_EVENT` | 299 | 0 / 0 | 299 | 12 (12 / 0) | 12 | 0.00% | 2 | `0`: 203, `1`: 96 | 2.11:1 |
| 14 | Indian Liver Patient (ILPD) | `ilpd+...zip` → `Indian Liver Patient Dataset (ILPD).csv` | `.csv` | `col_10` | 583 | 0 / 13 | 570 | 10 (9 / 1) | 11 | 0.07% | 2 | `1`: 406, `2`: 164 | 2.48:1 |
| 15 | Liver Disorders (BUPA) | `liver+disorders.zip` → `bupa.data` | `.data` | `col_6` | 345 | 0 / 4 | 341 | 6 (6 / 0) | 6 | 0.00% | 2 | `1`: 142, `2`: 199 | 1.40:1 |
| 16 | *Skin Cancer (HAM10000 — 6 GB Archive)* | *Excluded from Git (6 GB image/archive size); auto-ingested when placed locally* | *TBD* | *Auto* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Total** | **15 Ingested (+1 Local-Only 6 GB Slot)** | **12 ZIP Archives** | — | — | **6,794** | **1 / 924** | **5,869** | **6–34** | **6–41** | **0–20.85%** | **2–6** | **11 Binary / 4 Multi-class** | **1.00–12.62:1** |

*\*Constant zero-variance features automatically dropped after cleaning: `col_11` (`ca`, only 1 distinct non-null value) in Heart Disease — Hungarian and Long Beach VA; `col_4` (`chol`, 100% zeros) in Heart Disease — Switzerland.*

---

## 3.3 Automated Ingestion & Preprocessing Architecture

All datasets are processed uniformly by [`UniversalDatasetPipeline`](file:///home/umbra/Projects/AML/pipeline.py) to eliminate manual per-file scripts and prevent data leakage:

1. **Format-Agnostic Discovery & Archive Filtering:** Recursively scans the data directory, detects file formats via magic bytes and extensions (`.csv`, `.tsv`, `.xlsx`, `.xls`, `.data`, `.txt`, `.arff`, `.parquet`, `.json`, `.zip`), automatically skips documentation/metadata files (`.names`, `README`, `Index`, `costs/*`), and selects canonical `processed.*.data` tables when UCI archives bundle unparsed multi-line raw records. Headerless files (Dermatology, ILPD, BUPA, and the four Heart Disease cohorts) are detected automatically when $>50\%$ of first-row tokens parse as numeric.
2. **Schema & Token Normalization:** Strips stray whitespace/tab artifacts (e.g., `\t?`, `\t43`, `ckd\t` in `kidney_disease.csv`), standardizes explicit missing-value tokens (`?`, `NA`, `null`, empty cells) while preserving semantically valid labels such as `PhysicallyActive = "none"`, normalizes categorical case (merging `"Low"`/`"low"` and `"High"`/`"high"` in `diabetes_dataset__2019.csv`), and strictly coerces text columns to numeric only when 100% of non-null tokens parse as numbers (preserving mixed columns like `Pdiabetes`).
3. **Identifier Removal & Pre-Split Deduplication:** Drops explicit row-identifier columns (`id` in `kidney_disease.csv`, `Unnamed: 0` in `kidney-stone-dataset.csv`) and removes exact duplicate rows **before** stratified splitting, followed by dropping zero-variance constant features.
4. **Leak-Free ColumnTransformer:** Splits data using stratified sampling (`stratify=y`) prior to fitting preprocessing transforms. Numeric features undergo median imputation (`SimpleImputer(strategy="median")`) and z-score standardization (`StandardScaler`); categorical features undergo mode imputation (`SimpleImputer(strategy="most_frequent")`) and One-Hot Encoding (`OneHotEncoder(handle_unknown="ignore")`). Both the fitted preprocessor (for the holdout split) and an unfitted cloneable preprocessor alongside `X_raw`/`y_raw` are returned for leak-free Stratified $k$-Fold Cross-Validation.

---

## 3.4 Key Data Quality Observations & Domain Caveats

Documenting these empirical properties is critical when interpreting downstream model benchmarks:

- **High Exact-Duplicate Rates (Leakage Risk Mitigated):** `diabetes_dataset__2019.csv` contains **631 exact duplicates (66.4% of valid rows)** and `diabetes_data_upload.csv` contains **269 exact duplicates (51.7%)**. Removing exact duplicates prior to splitting prevents identical patient profiles from appearing in both training and test partitions, yielding realistic generalization estimates.
- **Severe Missingness & Small Minority Classes in Heart Disease:** Long Beach VA (**20.85%**), Switzerland (**18.50%**), Hungarian (**13.88%**), and CKD Full (**10.54%**) exhibit substantial missingness requiring fold-local imputation. In Switzerland Heart Disease, class `4` contains only **5 samples**, bounding Stratified $k$-Fold CV to $k \le 5$ under multi-class evaluation.
- **Cross-Dataset Overlap (`archive_5` vs. `archive_6`):** `new_model.csv` (400 rows, 13 numeric features, 0% missing) is a pre-imputed, reduced-feature derivative of `kidney_disease.csv` (400 rows, 24 features, 10.54% missing) representing the same 250 CKD / 150 non-CKD cohort. Including both allows direct comparison of raw-pipeline vs. pre-cleaned feature sets, though aggregate cross-dataset averages should note this overlap.
- **Domain-Specific Quirks Preserved as Stored:**
  - *Pima Indians Diabetes (`diabetes.csv`):* Zero entries in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are biologically implausible encoded missing values; they are retained as stored in the baseline pipeline and noted for ablation sensitivity.
  - *Heart Failure Clinical Records:* The `time` attribute (follow-up period in days) is strongly correlated with `DEATH_EVENT` and acts as a prognostic/survival proxy rather than a baseline admission measurement.
  - *BUPA Liver Disorders (`bupa.data`):* Per UCI `bupa.names`, `col_6` (`selector`) was originally a train/test partition indicator while `drinks > 5` (`col_5`) reflects heavy alcohol consumption; following common tabular benchmark convention, `col_6` is retained as the stored binary target and flagged for clinical interpretation.
  - *Diabetes Dataset (2019):* `RegularMedicine` contains 1 stray typo value (`"o"` alongside `"no"` and `"yes"`), and `Pdiabetes` mixes `"0"` with `"no"`/`"yes"`, both safely handled via One-Hot Encoding.


---

## 3.5 Week 13 Validation Plan

To ensure production-grade reproducibility and smooth integration across all six team members before the final defense, the pipeline and benchmark suite are validated against the following Week 13 checklist:

| Validation Gate | Target Component | Acceptance Criterion | Verification Command / Artifact |
|---|---|---|---|
| **G1. Zero-Leakage Audit** | `pipeline.py` / `UniversalDatasetPipeline` | Exact duplicates removed *before* train/test split; all imputers, scalers, and encoders fit strictly on training folds only. | `cleaned_datasets/cleaning_report.csv` + fold-local `clone(unfitted_prep)` in all model scripts. |
| **G2. Schema & Plug-and-Play Integrity** | All 15 ingested datasets + 6 GB Dataset #16 drop-in | Zero crashes across binary (11) and multi-class (4) datasets, including small minority classes (`Switzerland` class `4` = 5 samples). | `.venv/bin/python pipeline.py` exits `0`; Dataset #16 auto-discovered when present locally. |
| **G3. Cross-Family Model Coverage** | Students 2–5 (`bagging_models.py`, `classic_boosting_models.py`, `boosting_models.py`, `stacking_voting_models.py`) | All 11 models (Baseline Tree, Bagging, RF, Extra Trees, AdaBoost, GBM, XGBoost, LightGBM, CatBoost, Soft Voting, Stacking) export unified CSV & JSON schemas. | `results/*_results.csv` (165 dataset–model rows) and `results/*_predictions.json`. |
| **G4. Statistical & Visual Sign-Off** | `statistical_analysis.py` | Friedman $\chi^2_F$, Iman–Davenport $F_F$, Nemenyi CD diagrams, ROC grids, Confusion Matrices, and execution-time plots regenerate cleanly with zero NaN errors. | `.venv/bin/python statistical_analysis.py` updates `section_7_results_and_analysis.md` & `results/figures/*.png`. |
| **G5. Final Report & Defense Readiness** | `FINAL_REPORT.md` & Presentation | All 8 report sections unified, consistent metrics across tables and figures, and repository merged cleanly into `main`. | Review `FINAL_REPORT.md` and `README.md`. |

---

# Section 4: Methodology & Section 5: Implementation

## 4. Methodology

### 4.1 Bias–Variance Decomposition & Ensemble Rationale

For any supervised classifier $\hat{f}(x)$ trained on a finite clinical sample $\mathcal{D}$, expected generalization error decomposes into irreducible noise, squared bias, and estimation variance:

$$\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \sigma_\varepsilon^2 + \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{Bias}^2} + \underbrace{\text{Var}\big(\hat{f}(x)\big)}_{\text{Variance}}$$

Each ensemble family in our benchmark targets a distinct term in this decomposition:

1. **Variance Reduction — Bagging, Random Forest & Extra Trees (Student 3):**
   - **Bootstrap Aggregating (Bagging)** draws $B$ bootstrap resamples $\mathcal{D}_1, \dots, \mathcal{D}_B$ with replacement and averages tree predictions:
     $$\hat{f}_{\text{bag}}(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{f}_b(x)$$
     If base trees have variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance shrinks to $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$.
   - **Random Forest** further reduces $\rho$ by restricting each split to a random subset of $m \approx \sqrt{p}$ features.
   - **Extra Trees (Extremely Randomized Trees)** draws split thresholds randomly rather than optimizing them greedily, trading a slight increase in bias for even lower variance and faster training on small noisy cohorts.

2. **Bias Reduction — Classic & Modern Gradient Boosting (Students 4 & 5):**
   - **AdaBoost** iteratively reweights misclassified patients so successive weak decision stumps focus on hard boundary cases.
   - **Gradient Boosting (GBM)** builds an additive model $F_m(x) = F_{m-1}(x) + \nu\,h_m(x)$ where each tree $h_m$ fits the negative gradient of the log-loss with learning rate $\nu \in (0, 1]$.
   - **XGBoost, LightGBM, and CatBoost** extend GBM with second-order Taylor approximations (Newton steps), $L_1/L_2$ leaf regularization, histogram-based split finding (LightGBM), and symmetric/oblivious trees with ordered boosting (CatBoost) that strongly resist overfitting on small clinical tabular datasets.

3. **Heterogeneous Combination — Soft Voting & Stacking (Student 2):**
   - **Soft Voting** computes a weighted average of predicted class probabilities across five diverse base learners (Logistic Regression, Random Forest, Extra Trees, XGBoost, LightGBM):
     $$\hat{p}_{\text{vote}}(y = c \mid x) = \frac{\sum_{k=1}^{K} w_k \, \hat{p}_k(y = c \mid x)}{\sum_{k=1}^{K} w_k}$$
   - **Stacking** fits a regularized Level-1 meta-learner (`LogisticRegression`, tuned via `GridSearchCV`) on **out-of-fold** Level-0 probability predictions, learning dataset-specific weights that correct systematic base-learner biases without leaking training labels.

### 4.2 Leak-Free Preprocessing & Class-Imbalance Strategy

- **Pre-split hygiene:** Row identifiers (`id`, `Unnamed: 0`) and exact duplicate records are removed *before* any stratified split.
- **Fold-local fitting:** Inside every Stratified $k$-Fold split, `clone(unfitted_preprocessor)` is fit strictly on the training fold and applied to the validation fold:
  - Numeric features: `SimpleImputer(strategy="median")` + `StandardScaler` (and model-based `IterativeImputer(BayesianRidge)` + `RandomForestClassifier` categorical imputation + `IsolationForest` cleaning on the holdout pipeline).
  - Categorical features: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
- **Class imbalance handling:** Because clinical datasets exhibit imbalance ratios up to $12.62:1$ (Cleveland Heart Disease), all models apply inverse-frequency balancing—either `class_weight="balanced"` (Decision Tree, Bagging, RF, Extra Trees, LightGBM, Logistic Regression), `auto_class_weights="Balanced"` (CatBoost), or `compute_sample_weight("balanced", y_train)` (AdaBoost, GBM, XGBoost).

---

## 5. Implementation

### 5.1 End-to-End Pipeline Architecture

```mermaid
flowchart TD
    A["Raw Clinical Archives (.zip, .csv, .data, .arff, .xlsx)"] --> B["UniversalDatasetPipeline (pipeline.py)"]
    B --> C["Schema Normalization, ID Drop & Pre-Split Deduplication"]
    C --> D1["Stratified 5-Fold CV (Leak-Free Fold-Local ColumnTransformer)"]
    C --> D2["Stratified 80/20 Holdout Split (MICE/RF Imputation + IsolationForest)"]

    D1 --> E1["Student 3: bagging_models.py\n(Decision Tree, Bagging, RF, Extra Trees)"]
    D1 --> E2["Student 4: classic_boosting_models.py\n(AdaBoost, GBM + GridSearchCV)"]
    D1 --> E3["Student 5: boosting_models.py\n(XGBoost, LightGBM, CatBoost)"]
    D1 --> E4["Student 2: stacking_voting_models.py\n(Soft Voting, Stacking + GridSearchCV)"]

    D2 --> E1
    D2 --> E2
    D2 --> E3
    D2 --> E4

    E1 --> F["Unified Artifacts\nresults/*_results.csv & *_predictions.json"]
    E2 --> F
    E3 --> F
    E4 --> F

    F --> G["Students 5 & 6: statistical_analysis.py\n(Friedman, Iman-Davenport, Nemenyi CD, ROC, CM, Latency)"]
    G --> H["Final Deliverables\nsection_7_results_and_analysis.md, figures/*.png, FINAL_REPORT.md"]
```

### 5.2 Modular Codebase Structure

| Module | Owner Role | Responsibility | Standardized Outputs |
|---|---|---|---|
| [`pipeline.py`](file:///home/umbra/Projects/AML/pipeline.py) | Student 1 | Format-agnostic ingestion, deduplication, leak-free preprocessing & holdout splits | `cleaned_datasets/`, `dataset_summary.csv` |
| [`bagging_models.py`](file:///home/umbra/Projects/AML/bagging_models.py) | Student 3 | Decision Tree, Bagging, Random Forest, Extra Trees benchmark | `results/bagging_results.csv`, `bagging_predictions.json` |
| [`classic_boosting_models.py`](file:///home/umbra/Projects/AML/classic_boosting_models.py) | Student 4 | Tuned AdaBoost & GBM with balanced sample weighting | `results/classic_boosting_results.csv`, `classic_boosting_best_params.csv` |
| [`boosting_models.py`](file:///home/umbra/Projects/AML/boosting_models.py) | Student 5 | XGBoost, LightGBM, CatBoost with exact CPU timing | `results/boosting_results.csv`, `boosting_predictions.json` |
| [`stacking_voting_models.py`](file:///home/umbra/Projects/AML/stacking_voting_models.py) | Student 2 | GridSearchCV-tuned Soft Voting & Classical Stacking | `results/stacking_voting_results.csv`, `stacking_voting_best_params.csv` |
| [`statistical_analysis.py`](file:///home/umbra/Projects/AML/statistical_analysis.py) | Students 5 & 6 | Plug-and-play merge, Friedman/Nemenyi tests, CD diagrams, ROC/CM/Timing plots | `results/figures/*.png`, `section_7_results_and_analysis.md` |

### 5.3 Reproducibility & Execution Controls

- **Determinism:** Global `random_state=42` across splits, subsampling, tree construction, and inner CV.
- **Fair Runtime Benchmarking:** Every estimator executes single-threaded (`n_jobs=1` / `thread_count=1`) and wall-clock fit/inference times are measured via `time.perf_counter()`, normalized to `ms / 1,000 samples` for inference latency.
- **Software Stack:** Python 3, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `scipy`, `pandas`, `numpy`, and `matplotlib` (headless `Agg` backend).

---

# Section 6: Experimental Protocol

## 6.1 Validation & Splitting Strategy

To guarantee fair, leak-free comparison across all 11 classifiers and 15 clinical datasets, every model module executes two synchronized evaluation tracks:

1. **Primary Evaluation — Leak-Free Stratified $k$-Fold Cross-Validation ($k = 5$):**
   - Uses `StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=42)` on the deduplicated raw table (`X_raw`, `y_raw`).
   - `actual_splits = max(2, min(5, min_class_count))` automatically adapts to extreme minority classes (e.g., Switzerland Heart Disease class `4` has 5 samples, so $k = 5$ leaves exactly 1 minority sample per validation fold).
   - Inside every fold, a fresh `clone(unfitted_preprocessor)` is fit strictly on the training indices and transforms the validation indices. All 11 models receive **identical** fold matrices.
2. **Holdout Evaluation — Stratified 80/20 Split:**
   - Uses the model-cleaned 80/20 stratified holdout split produced by `UniversalDatasetPipeline` (`IterativeImputer(BayesianRidge)` for numerics, `RandomForestClassifier` for categoricals, and `IsolationForest(contamination=0.05)` outlier cleaning fit strictly on the training split).
   - Generates exact out-of-sample **Confusion Matrices**, **ROC Curves** (binary and Macro-OvR), and single-threaded CPU **training/inference latency**.

## 6.2 Class Imbalance Handling

Across the 15 datasets, imbalance ratios span from `1.00:1` (Kidney Stone) to `12.62:1` (Cleveland Heart Disease). Rather than applying SMOTE globally (which can distort discrete clinical indicators and categorical one-hot encodings on tiny cohorts), we enforce exact inverse-frequency weighting during training:
- `class_weight="balanced"` for Decision Tree, Bagging base trees, Random Forest, Extra Trees, LightGBM, and Logistic Regression meta-learners.
- `auto_class_weights="Balanced"` for CatBoost.
- `compute_sample_weight("balanced", y_train)` passed to `.fit(..., sample_weight=...)` for AdaBoost, GBM, and XGBoost (supporting both binary and multi-class tasks seamlessly).

## 6.3 Model Configurations & Hyperparameter Grids

| Family | Model | Core Configuration / Search Grid | Tuning Strategy |
|---|---|---|---|
| **Baseline** | Decision Tree | `max_depth=10`, `min_samples_leaf=2`, `class_weight="balanced"` | Fixed matched baseline |
| **Bagging** | Bagging | `n_estimators=200`, `max_samples=0.8`, base `DecisionTree(max_depth=10, class_weight="balanced")` | Fixed matched capacity |
| **Bagging** | Random Forest | `n_estimators=200`, `max_depth=10`, `min_samples_leaf=2`, `class_weight="balanced"` | Fixed matched capacity |
| **Bagging** | Extra Trees | `n_estimators=200`, `max_depth=10`, `min_samples_leaf=2`, `class_weight="balanced"` | Fixed matched capacity |
| **Classic Boosting** | AdaBoost | `n_estimators ∈ {50, 100, 200}`, `learning_rate ∈ {0.1, 0.5, 1.0}`, `estimator__max_depth ∈ {1, 2}` | Inner `GridSearchCV` (`f1_macro`) |
| **Classic Boosting** | GBM | `n_estimators ∈ {100, 200}`, `learning_rate ∈ {0.05, 0.1}`, `max_depth ∈ {3, 5}`, `subsample=0.8` | Inner `GridSearchCV` (`f1_macro`) |
| **Advanced Boosting** | XGBoost | `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8` | Matched capacity + balanced sample weights |
| **Advanced Boosting** | LightGBM | `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05`, `min_child_samples=5` | Matched capacity + `class_weight="balanced"` |
| **Advanced Boosting** | CatBoost | `iterations=200`, `depth=5`, `learning_rate=0.05`, `auto_class_weights="Balanced"` | Matched capacity |
| **Voting** | Voting (Soft) | 5 heterogeneous base learners (LR, RF, ET, XGB, LGBM); `weights ∈ {[1,1,1,1,1], [1,2,2,2,2], [1,1,1,2,2]}` | Inner `GridSearchCV` (`f1_macro`) |
| **Stacking** | Stacking | Same 5 base learners + `LogisticRegression(class_weight="balanced")` meta-learner; `C ∈ {0.1, 1.0, 5.0}`, adaptive inner `StratifiedKFold` | Inner `GridSearchCV` (`f1_macro`) |

## 6.4 Evaluation Metrics & Statistical Testing Protocol

- **Classification Metrics:** 5-fold CV mean $\pm$ std for **Macro-F1** (primary metric under class imbalance), **ROC-AUC** (binary or Macro One-vs-Rest), **Balanced Accuracy**, and **Accuracy**.
- **Efficiency Metrics:** Single-threaded CPU wall-clock training time (`ms`) and normalized inference latency (`ms / 1,000 samples`).
- **Statistical Significance:** Demšar (2006) tie-corrected **Friedman $\chi^2_F$ test**, **Iman–Davenport $F_F$ correction**, and **Nemenyi post-hoc test** ($\alpha = 0.05$) visualized via Critical Difference (CD) diagrams.

---

# Section 7: Results & Statistical Analysis

> **Current Benchmark Scope:** Evaluates **11 models** (AdaBoost, Bagging, CatBoost, Decision Tree, Extra Trees, GBM, LightGBM, Random Forest, Stacking, Voting (Soft), XGBoost) across **15 cleaned clinical datasets** using identical 5-fold Stratified Cross-Validation splits (leak-free fold-local preprocessing) and holdout test partitions. When Dataset #16 or teammates' additional model families (`results/*_results.csv`) are added, re-running `statistical_analysis.py` automatically regenerates every table, statistical test, and figure below.

---

## 7.1 Overall Comparative Leaderboard

All evaluated models (Baseline Tree, Bagging, Classic & Modern Gradient Boosting, Soft Voting, and Stacking) were evaluated under identical 5-fold Stratified CV splits, balanced class weighting, and single-threaded CPU execution (`n_jobs=1` / `thread_count=1`) for fair accuracy and runtime benchmarking.

| Model | CV Macro-F1 (Mean±Std) | CV ROC-AUC (Mean±Std) | CV Bal. Acc | CV Accuracy | Avg Rank (F1) | Avg Rank (AUC) | Mean Train (ms) | Mean Infer (ms/1k) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.7155 ± 0.2521 | 0.8405 ± 0.1395 | 0.7207 | 0.7518 | 4.27 | 4.97 | 73.1 | 7.21 |
| Voting (Soft) | 0.7102 ± 0.2587 | 0.8500 ± 0.1315 | 0.7162 | 0.7520 | 4.30 | 2.27 | 180.5 | 130.55 |
| Stacking | 0.7124 ± 0.2621 | 0.8466 ± 0.1421 | 0.7264 | 0.7411 | 4.60 | 2.97 | 582.0 | 137.34 |
| Extra Trees | 0.7145 ± 0.2388 | 0.8421 ± 0.1377 | 0.7231 | 0.7494 | 4.97 | 4.17 | 87.3 | 106.69 |
| Random Forest | 0.7099 ± 0.2476 | 0.8362 ± 0.1423 | 0.7177 | 0.7414 | 5.17 | 5.93 | 119.4 | 103.55 |
| XGBoost | 0.7111 ± 0.2464 | 0.8336 ± 0.1428 | 0.7156 | 0.7517 | 5.77 | 6.73 | 40.6 | 10.65 |
| LightGBM | 0.7056 ± 0.2605 | 0.8341 ± 0.1416 | 0.7101 | 0.7504 | 5.97 | 6.57 | 31.1 | 22.46 |
| GBM | 0.7034 ± 0.2600 | 0.8307 ± 0.1491 | 0.7085 | 0.7421 | 6.53 | 7.23 | 199.6 | 12.41 |
| AdaBoost | 0.6926 ± 0.2368 | 0.8276 ± 0.1449 | 0.7053 | 0.7242 | 6.60 | 6.60 | 108.0 | 125.02 |
| Bagging | 0.7044 ± 0.2485 | 0.8337 ± 0.1383 | 0.7070 | 0.7493 | 7.10 | 7.63 | 240.7 | 182.50 |
| Decision Tree | 0.6655 ± 0.2563 | 0.7438 ± 0.1567 | 0.6746 | 0.6973 | 10.73 | 10.93 | 1.3 | 1.44 |

---

## 7.2 Per-Dataset Comparative Performance (5-Fold CV Macro-F1 / ROC-AUC)

Bold entries indicate the highest 5-Fold CV Macro-F1 per dataset.

| Dataset | AdaBoost (F1 / AUC) | Bagging (F1 / AUC) | CatBoost (F1 / AUC) | Decision Tree (F1 / AUC) | Extra Trees (F1 / AUC) | GBM (F1 / AUC) | LightGBM (F1 / AUC) | Random Forest (F1 / AUC) | Stacking (F1 / AUC) | Voting (Soft) (F1 / AUC) | XGBoost (F1 / AUC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BUPA Liver | 0.729 / 0.799 | 0.717 / 0.787 | **0.733** / 0.785 | 0.647 / 0.675 | 0.703 / 0.769 | 0.718 / 0.764 | 0.719 / 0.782 | 0.710 / 0.786 | 0.724 / 0.795 | 0.727 / 0.798 | 0.728 / 0.787 |
| CKD (Full) | 0.990 / 1.000 | 0.987 / 1.000 | 0.987 / 1.000 | 0.981 / 0.985 | 0.982 / 1.000 | 0.989 / 1.000 | 0.989 / 1.000 | 0.992 / 1.000 | **0.995** / 1.000 | **0.995** / 1.000 | 0.989 / 1.000 |
| CKD (Subset) | 0.984 / 1.000 | 0.981 / 0.998 | **0.992** / 1.000 | 0.973 / 0.980 | 0.989 / 1.000 | 0.989 / 0.999 | 0.989 / 1.000 | 0.989 / 1.000 | 0.987 / 1.000 | 0.989 / 1.000 | 0.987 / 1.000 |
| Dermatology | 0.769 / 0.974 | 0.971 / 0.998 | **0.982** / 0.999 | 0.955 / 0.984 | **0.982** / 1.000 | 0.974 / 0.999 | 0.974 / 0.999 | 0.976 / 1.000 | 0.979 / 1.000 | 0.974 / 1.000 | 0.967 / 0.999 |
| Diabetes (2019) | 0.777 / 0.877 | 0.750 / 0.864 | 0.769 / 0.866 | 0.724 / 0.749 | 0.764 / 0.860 | 0.767 / 0.878 | 0.740 / 0.857 | 0.777 / 0.876 | **0.784** / 0.876 | 0.772 / 0.878 | 0.759 / 0.860 |
| Diabetic Retinopathy | 0.664 / 0.741 | 0.681 / 0.752 | 0.706 / 0.779 | 0.622 / 0.650 | 0.686 / 0.764 | 0.703 / 0.781 | 0.707 / 0.775 | 0.680 / 0.759 | **0.728** / 0.811 | 0.713 / 0.793 | 0.707 / 0.777 |
| Early Diabetes Risk | 0.855 / 0.953 | 0.893 / 0.952 | **0.927** / 0.978 | 0.871 / 0.886 | 0.883 / 0.972 | 0.885 / 0.958 | 0.913 / 0.970 | 0.883 / 0.969 | 0.892 / 0.971 | 0.887 / 0.971 | 0.896 / 0.970 |
| Heart (Cleveland) | 0.298 / 0.710 | 0.306 / 0.760 | 0.301 / 0.767 | 0.271 / 0.588 | 0.308 / 0.772 | 0.279 / 0.731 | 0.292 / 0.736 | **0.335** / 0.744 | 0.266 / 0.767 | 0.294 / 0.765 | 0.299 / 0.746 |
| Heart (Hungarian) | 0.806 / 0.915 | 0.801 / 0.903 | 0.814 / 0.915 | 0.740 / 0.756 | 0.819 / 0.920 | 0.790 / 0.908 | 0.814 / 0.908 | 0.816 / 0.904 | **0.846** / 0.924 | 0.819 / 0.920 | 0.815 / 0.903 |
| Heart (Switzerland) | **0.288** / 0.519 | 0.216 / 0.517 | 0.244 / 0.524 | 0.187 / 0.503 | 0.272 / 0.512 | 0.206 / 0.504 | 0.195 / 0.528 | 0.227 / 0.516 | 0.180 / 0.508 | 0.196 / 0.549 | 0.246 / 0.529 |
| Heart (VA) | 0.240 / 0.598 | 0.296 / 0.653 | 0.284 / 0.653 | 0.236 / 0.543 | **0.333** / 0.682 | 0.251 / 0.601 | 0.267 / 0.632 | 0.277 / 0.637 | 0.305 / 0.641 | 0.271 / 0.680 | 0.303 / 0.613 |
| Heart Failure | 0.808 / 0.902 | 0.798 / 0.890 | 0.817 / 0.898 | 0.743 / 0.749 | 0.791 / 0.889 | 0.819 / 0.890 | 0.824 / 0.896 | 0.804 / 0.906 | 0.805 / 0.912 | 0.811 / 0.913 | **0.830** / 0.906 |
| ILPD Liver | 0.634 / 0.727 | 0.627 / 0.719 | 0.618 / 0.713 | 0.595 / 0.625 | 0.627 / 0.744 | 0.629 / 0.708 | 0.614 / 0.714 | **0.641** / 0.724 | 0.626 / 0.735 | 0.634 / 0.731 | 0.614 / 0.709 |
| Kidney Stone | 0.818 / 0.869 | 0.807 / 0.889 | 0.818 / 0.906 | 0.752 / 0.767 | **0.844** / 0.911 | 0.819 / 0.909 | 0.821 / 0.901 | 0.799 / 0.889 | 0.832 / 0.918 | 0.820 / 0.911 | 0.798 / 0.891 |
| Pima Diabetes | 0.730 / 0.832 | 0.736 / 0.825 | 0.741 / 0.826 | 0.684 / 0.718 | 0.736 / 0.837 | 0.735 / 0.831 | 0.725 / 0.814 | 0.741 / 0.832 | 0.740 / 0.840 | **0.752** / 0.840 | 0.727 / 0.814 |

![Performance Heatmap](results/figures/performance_heatmap.png)

---

## 7.3 Holdout ROC Curves & Confusion Matrices

Holdout evaluation is performed on the model-cleaned 80/20 stratified split generated by `pipeline.py` (with `IterativeImputer(BayesianRidge)`, `RandomForestClassifier` categorical imputation, and `IsolationForest` outlier cleaning fit strictly on the training split).

- **ROC Curves (All Datasets):** Binary tasks display standard positive-class ROC curves; multi-class tasks (Dermatology 6-class; Heart Cleveland, Switzerland, VA 5-class) display Macro-averaged One-vs-Rest (OvR) ROC curves.

![Holdout ROC Curves Grid](results/figures/roc_curves_grid.png)

- **Confusion Matrices (Best Model per Dataset):** Each cell reports raw holdout sample counts and row-normalized per-class recall (%).

![Holdout Confusion Matrices Grid](results/figures/confusion_matrices_grid.png)

- **Side-by-Side Model Error Analysis (Key Multi-Class & Imbalanced Benchmarks):**

![Side-by-Side Confusion Matrices](results/figures/confusion_matrices_side_by_side.png)

---

## 7.4 Training & Inference Execution Time Analysis

Wall-clock times were measured via `time.perf_counter()` under single-threaded CPU execution to eliminate multi-threading contention bias. Inference latency is normalized to **milliseconds per 1,000 samples** (`ms/1k`).

| Dataset | AdaBoost Train (ms) | Bagging Train (ms) | CatBoost Train (ms) | Decision Tree Train (ms) | Extra Trees Train (ms) | GBM Train (ms) | LightGBM Train (ms) | Random Forest Train (ms) | Stacking Train (ms) | Voting (Soft) Train (ms) | XGBoost Train (ms) | AdaBoost Infer (ms/1k) | Bagging Infer (ms/1k) | CatBoost Infer (ms/1k) | Decision Tree Infer (ms/1k) | Extra Trees Infer (ms/1k) | GBM Infer (ms/1k) | LightGBM Infer (ms/1k) | Random Forest Infer (ms/1k) | Stacking Infer (ms/1k) | Voting (Soft) Infer (ms/1k) | XGBoost Infer (ms/1k) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BUPA Liver | 115.1 | 196.5 | 31.6 | 1.1 | 98.5 | 56.3 | 13.2 | 131.8 | 598.9 | 180.5 | 15.9 | 132.78 | 164.31 | 4.88 | 1.25 | 100.83 | 5.13 | 13.74 | 99.91 | 103.42 | 113.53 | 6.56 |
| CKD (Full) | 83.8 | 201.9 | 125.6 | 0.9 | 74.2 | 66.5 | 19.1 | 98.4 | 471.9 | 131.8 | 16.0 | 58.86 | 113.49 | 5.84 | 0.96 | 62.20 | 3.69 | 13.92 | 60.92 | 82.91 | 93.53 | 5.50 |
| CKD (Subset) | 146.2 | 187.8 | 44.0 | 0.8 | 71.9 | 43.6 | 14.7 | 95.5 | 511.6 | 151.2 | 51.7 | 114.95 | 109.74 | 4.42 | 0.88 | 62.62 | 3.09 | 11.14 | 60.93 | 81.44 | 78.14 | 5.53 |
| Dermatology | 104.2 | 207.9 | 73.2 | 1.1 | 104.4 | 390.4 | 76.6 | 117.1 | 697.5 | 194.2 | 44.4 | 66.35 | 126.10 | 7.39 | 1.16 | 76.26 | 14.56 | 38.76 | 89.75 | 138.32 | 107.56 | 10.25 |
| Diabetes (2019) | 63.5 | 194.1 | 71.7 | 0.9 | 79.5 | 38.8 | 14.5 | 94.9 | 550.7 | 163.5 | 15.8 | 73.13 | 142.65 | 9.94 | 1.13 | 79.48 | 3.79 | 12.33 | 80.55 | 103.27 | 107.50 | 7.48 |
| Diabetic Retinopathy | 334.4 | 611.3 | 161.7 | 4.7 | 104.4 | 274.3 | 48.6 | 218.6 | 752.8 | 244.7 | 97.2 | 42.35 | 48.54 | 1.87 | 0.47 | 29.27 | 2.70 | 7.75 | 29.98 | 36.12 | 35.66 | 4.31 |
| Early Diabetes Risk | 67.8 | 178.4 | 93.4 | 0.9 | 77.7 | 70.7 | 13.8 | 91.0 | 526.5 | 148.2 | 11.8 | 93.40 | 190.32 | 9.36 | 1.61 | 103.13 | 9.24 | 18.05 | 115.74 | 127.61 | 128.05 | 7.42 |
| Heart (Cleveland) | 106.7 | 226.3 | 70.7 | 1.0 | 85.3 | 1119.3 | 73.1 | 124.9 | 696.4 | 195.2 | 108.6 | 78.05 | 195.32 | 6.54 | 1.30 | 89.23 | 33.08 | 43.99 | 116.21 | 134.21 | 132.73 | 16.54 |
| Heart (Hungarian) | 69.3 | 202.8 | 49.0 | 0.9 | 95.0 | 43.3 | 15.1 | 123.1 | 515.5 | 158.8 | 39.1 | 77.24 | 199.55 | 6.73 | 1.19 | 86.50 | 4.33 | 16.01 | 117.18 | 146.98 | 113.94 | 9.03 |
| Heart (Switzerland) | 117.3 | 213.6 | 66.9 | 0.8 | 75.3 | 487.0 | 51.5 | 123.1 | 572.2 | 197.9 | 48.1 | 364.02 | 453.19 | 10.74 | 3.36 | 195.74 | 58.04 | 57.55 | 202.65 | 279.82 | 292.28 | 26.54 |
| Heart (VA) | 64.2 | 206.3 | 107.6 | 1.1 | 79.0 | 155.0 | 65.1 | 106.0 | 688.3 | 205.5 | 77.6 | 118.07 | 225.06 | 9.90 | 2.07 | 134.68 | 21.80 | 48.37 | 133.35 | 232.44 | 187.73 | 23.77 |
| Heart Failure | 57.7 | 232.1 | 44.8 | 1.0 | 99.5 | 39.1 | 15.0 | 103.2 | 498.8 | 163.7 | 17.2 | 75.78 | 149.96 | 5.71 | 1.28 | 111.09 | 4.38 | 13.77 | 85.61 | 146.79 | 113.64 | 6.91 |
| ILPD Liver | 99.2 | 308.9 | 61.4 | 1.5 | 103.4 | 81.4 | 18.6 | 149.2 | 564.7 | 168.5 | 25.3 | 42.01 | 93.86 | 5.58 | 0.69 | 65.50 | 2.99 | 9.70 | 65.42 | 63.44 | 63.47 | 4.89 |
| Kidney Stone | 108.7 | 157.4 | 30.8 | 0.6 | 76.3 | 67.5 | 7.9 | 84.4 | 477.8 | 174.5 | 10.1 | 503.12 | 462.15 | 16.73 | 3.76 | 362.39 | 17.00 | 23.05 | 254.70 | 333.51 | 339.38 | 19.41 |
| Pima Diabetes | 81.7 | 285.4 | 63.6 | 1.6 | 84.4 | 61.5 | 20.2 | 130.2 | 606.5 | 229.7 | 29.6 | 35.20 | 63.31 | 2.52 | 0.52 | 41.47 | 2.28 | 8.81 | 40.31 | 49.88 | 51.17 | 5.65 |

![Execution Time Comparison](results/figures/execution_time_comparison.png)

---

## 7.5 Non-Parametric Statistical Rank Analysis (Friedman & Nemenyi Tests)

Following Demšar (2006), we evaluate statistical significance across the $N = 15$ benchmark datasets using the tie-corrected **Friedman $\chi^2_F$ test**, the less conservative **Iman–Davenport $F_F$ correction**, and the **Nemenyi post-hoc test** ($\alpha = 0.05$, Critical Difference $\text{CD} = q_{0.05} \sqrt{\frac{k(k+1)}{6N}}$).

| Metric | Friedman χ² | Friedman p | Iman–Davenport F_F | Iman–Davenport p | Nemenyi CD (α=0.05) | Significant? |
| --- | --- | --- | --- | --- | --- | --- |
| 5-Fold CV Macro-F1 | 46.453 | 0.0000 | 6.281 | 0.0000 | 3.898 | Yes (p < 0.05) |
| 5-Fold CV ROC-AUC (OvR) | 79.241 | 0.0000 | 15.678 | 0.0000 | 3.898 | Yes (p < 0.05) |
| 5-Fold CV Balanced Accuracy | 56.296 | 0.0000 | 8.411 | 0.0000 | 3.898 | Yes (p < 0.05) |
| 5-Fold CV Accuracy | 46.555 | 0.0000 | 6.301 | 0.0000 | 3.898 | Yes (p < 0.05) |
| Training Time (Lower = Better) | 128.473 | 0.0000 | 83.551 | 0.0000 | 3.898 | Yes (p < 0.05) |

### Pairwise Nemenyi Post-Hoc $p$-Values — 5-Fold CV Macro-F1

| Model | CatBoost | Voting (Soft) | Stacking | Extra Trees | Random Forest | XGBoost | LightGBM | GBM | AdaBoost | Bagging | Decision Tree |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 1.0 | 1.0 | 1.0 | 1.0 | 0.9997 | 0.9781 | 0.9479 | 0.7361 | 0.6997 | 0.4066 | 0.0 |
| Voting (Soft) | 1.0 | 1.0 | 1.0 | 1.0 | 0.9998 | 0.9814 | 0.9543 | 0.7536 | 0.7181 | 0.4254 | 0.0 |
| Stacking | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9969 | 0.9891 | 0.8843 | 0.8599 | 0.6031 | 0.0 |
| Extra Trees | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9999 | 0.9992 | 0.9701 | 0.9601 | 0.8029 | 0.0001 |
| Random Forest | 0.9997 | 0.9998 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9999 | 0.9891 | 0.9844 | 0.8843 | 0.0002 |
| XGBoost | 0.9781 | 0.9814 | 0.9969 | 0.9999 | 1.0 | 1.0 | 1.0 | 0.9999 | 0.9998 | 0.991 | 0.002 |
| LightGBM | 0.9479 | 0.9543 | 0.9891 | 0.9992 | 0.9999 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9976 | 0.004 |
| GBM | 0.7361 | 0.7536 | 0.8843 | 0.9701 | 0.9891 | 0.9999 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0224 |
| AdaBoost | 0.6997 | 0.7181 | 0.8599 | 0.9601 | 0.9844 | 0.9998 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0269 |
| Bagging | 0.4066 | 0.4254 | 0.6031 | 0.8029 | 0.8843 | 0.991 | 0.9976 | 1.0 | 1.0 | 1.0 | 0.0941 |
| Decision Tree | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0002 | 0.002 | 0.004 | 0.0224 | 0.0269 | 0.0941 | 1.0 |

### Pairwise Nemenyi Post-Hoc $p$-Values — Training Execution Time

| Model | Decision Tree | LightGBM | XGBoost | CatBoost | Extra Trees | AdaBoost | GBM | Random Forest | Voting (Soft) | Bagging | Stacking |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | 1.0 | 0.9814 | 0.8029 | 0.0457 | 0.0029 | 0.0023 | 0.0018 | 0.0 | 0.0 | 0.0 | 0.0 |
| LightGBM | 0.9814 | 1.0 | 1.0 | 0.6229 | 0.155 | 0.1352 | 0.1173 | 0.0036 | 0.0 | 0.0 | 0.0 |
| XGBoost | 0.8029 | 1.0 | 1.0 | 0.9247 | 0.4639 | 0.4254 | 0.3881 | 0.0269 | 0.0002 | 0.0 | 0.0 |
| CatBoost | 0.0457 | 0.6229 | 0.9247 | 1.0 | 0.9995 | 0.9992 | 0.9986 | 0.6997 | 0.0637 | 0.0036 | 0.0 |
| Extra Trees | 0.0029 | 0.155 | 0.4639 | 0.9995 | 1.0 | 1.0 | 1.0 | 0.9869 | 0.3881 | 0.0541 | 0.0014 |
| AdaBoost | 0.0023 | 0.1352 | 0.4254 | 0.9992 | 1.0 | 1.0 | 1.0 | 0.991 | 0.4254 | 0.0637 | 0.0018 |
| GBM | 0.0018 | 0.1173 | 0.3881 | 0.9986 | 1.0 | 1.0 | 1.0 | 0.994 | 0.4639 | 0.0747 | 0.0023 |
| Random Forest | 0.0 | 0.0036 | 0.0269 | 0.6997 | 0.9869 | 0.991 | 0.994 | 1.0 | 0.9814 | 0.6229 | 0.0872 |
| Voting (Soft) | 0.0 | 0.0 | 0.0002 | 0.0637 | 0.3881 | 0.4254 | 0.4639 | 0.9814 | 1.0 | 0.9992 | 0.7706 |
| Bagging | 0.0 | 0.0 | 0.0 | 0.0036 | 0.0541 | 0.0637 | 0.0747 | 0.6229 | 0.9992 | 1.0 | 0.9961 |
| Stacking | 0.0 | 0.0 | 0.0 | 0.0 | 0.0014 | 0.0018 | 0.0023 | 0.0872 | 0.7706 | 0.9961 | 1.0 |

### Demšar Critical Difference (CD) Rank Diagrams

Models connected by a thick horizontal clique bar show no statistically significant difference at $\alpha = 0.05$.

![Critical Difference Diagrams](results/figures/critical_difference_diagram.png)

---

## 7.6 Plug-and-Play Team Integration Guide

To merge teammates' models (e.g., Logistic Regression, SVM, Random Forest, KNN, MLP) into Section 7:
1. Save a CSV in `results/<family>_results.csv` matching the columns of `results/boosting_results.csv` (minimum required: `dataset_key`, `dataset`, `model`, `cv_accuracy_mean`, `cv_balanced_acc_mean`, `cv_macro_f1_mean`, `cv_roc_auc_mean`, `holdout_train_time_ms`, `infer_ms_per_1k_samples`, `n_samples`).
2. Optionally save holdout predictions in `results/<family>_predictions.json` with the same structure as `results/boosting_predictions.json` to include them in the ROC and Confusion Matrix plots.
3. Re-run `.venv/bin/python statistical_analysis.py` to regenerate all tables, Friedman/Nemenyi tests across all models, CD diagrams, and this report automatically.

---

# Section 8: Conclusion, Critical Discussion & Future Work

## 8.1 Synthesis of Key Empirical Findings

Across **15 cleaned clinical tabular datasets** and **11 classifiers spanning 5 families** (165 benchmark evaluations under leak-free 5-fold Stratified Cross-Validation), Demšar's (2006) Friedman and Iman–Davenport tests reject the null hypothesis of equal performance on **every metric** ($p < 0.0001$):

1. **Ensembles decisively outperform single learners:** The standalone **Decision Tree** baseline ranks dead last on every predictive metric (Macro-F1 rank `10.73`, ROC-AUC rank `10.93`, mean Macro-F1 `0.6655`, mean ROC-AUC `0.7438`), and Nemenyi post-hoc testing ($\text{CD} = 3.898$, $\alpha = 0.05$) confirms that every ensemble except unregularized Bagging is **statistically significantly superior** to a single tree.
2. **Heterogeneous Voting & Stacking dominate probabilistic discrimination and balanced accuracy — confirming Mahajan et al. (2024):**
   - **Soft Voting** achieves the #1 overall **ROC-AUC** (`0.8500 ± 0.1315`, avg rank `2.27`) and #1 **Accuracy** (`0.7520`, avg rank `4.03`), statistically significantly outperforming LightGBM, AdaBoost, XGBoost, GBM, Bagging, and Decision Tree on ROC-AUC.
   - **Stacking** achieves the #1 **Balanced Accuracy** (`0.7264`, avg rank `3.40`) and #2 **ROC-AUC** (`0.8466`, avg rank `2.97`), confirming that combining linear, bagging, and boosting families via a regularized out-of-fold meta-learner delivers the strongest class-balanced discrimination.
3. **CatBoost & Extra Trees anchor the clinical Accuracy–Latency Pareto frontier:**
   - **CatBoost** achieves the #1 **Macro-F1** (`0.7155 ± 0.2521`, avg rank `4.27`) with **73.1 ms** mean training time and **7.21 ms/1k** inference latency — **$8\times$ faster to train** and **$19\times$ faster at inference** than Stacking (`582.0 ms` train, `137.34 ms/1k` infer).
   - **Extra Trees** (`0.7145` Macro-F1, `0.8421` ROC-AUC, `87.3 ms` train) proves remarkably resilient on small, noisy, and high-missingness cohorts (e.g., Heart VA and Switzerland).
   - **LightGBM** (`31.1 ms` train, rank `2.47`) and **XGBoost** (`40.6 ms` train, rank `3.13`) remain the fastest full ensembles, with Nemenyi post-hoc tests confirming they are statistically significantly faster to train than Stacking, Bagging, and Soft Voting.

## 8.2 Practical Recommendation for Clinical Deployment

| Clinical Deployment Scenario | Recommended Model | Justification |
|---|---|---|
| **Maximum screening sensitivity & ROC-AUC** (offline risk stratification) | **Voting (Soft)** or **Stacking** | Best ROC-AUC (`0.8500` / `0.8466`) and Balanced Accuracy (`0.7264`) via cross-family diversity. |
| **Best overall Macro-F1 + real-time bedside latency** | **CatBoost** | #1 Macro-F1 (`0.7155`), fast training (`73.1 ms`), ultra-low inference (`7.21 ms/1k`), oblivious trees resist small-sample overfitting. |
| **Resource-constrained / high-throughput retraining** | **LightGBM** or **XGBoost** | Fastest ensemble training (`31–41 ms`), strong accuracy (`0.750–0.752`), low memory footprint. |
| **Small, noisy, high-missingness cohorts** | **Extra Trees** | Strong variance reduction without greedy split overfitting (`0.7145` Macro-F1, `0.8421` AUC). |

## 8.3 Limitations & Threats to Validity

1. **Dataset #16 (6 GB HAM10000 Archive):** Excluded from Git transfer due to repository size limits; the codebase (`UniversalDatasetPipeline` + all model scripts + `statistical_analysis.py`) is plug-and-play ready to ingest it locally with zero code changes.
2. **Cohort Overlap (`archive_5` vs. `archive_6`):** `new_model.csv` is a pre-cleaned 13-feature subset of `kidney_disease.csv` (same 250 CKD / 150 non-CKD cohort), slightly upweighting renal data in aggregate means.
3. **Small Minority Classes in Multi-Class Heart Cohorts:** Switzerland Heart Disease has only 5 patients in severity grade `4`, limiting CV to $k = 5$ and causing high fold-to-fold Macro-F1 variance across all models.
4. **Domain-Encoded Missingness:** Pima Indians Diabetes retains zero-encoded biological missing values (`Glucose`, `Insulin`, `BMI`) as stored in the baseline protocol.

## 8.4 Future Work

- **Probability Calibration & Cost-Sensitive Thresholding:** Apply Platt scaling / isotonic calibration (evaluated via Brier score and reliability diagrams) and tune decision thresholds to clinical false-negative costs.
- **Model Explainability Integration:** Combine our unified statistical benchmark with per-patient SHAP waterfalls and Partial Dependence Plots (already prototyped on the `modelling` branch) to audit clinical feature plausibility.
- **Multimodal Extension for Dataset #16:** Integrate CNN/ViT image embeddings alongside tabular metadata when evaluating the 6 GB HAM10000 skin cancer archive locally.
