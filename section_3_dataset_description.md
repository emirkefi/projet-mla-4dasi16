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
