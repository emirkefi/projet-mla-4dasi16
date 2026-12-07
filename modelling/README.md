# AML Project 2 — Ensemble Learning for Disease Prediction

Comparative study of **Bagging, Boosting and Stacking** on 16 clinical tabular datasets, reproducing
the protocol of:

> Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024).
> *A comparative evaluation of machine learning ensemble approaches for disease prediction using
> multiple datasets.* **Health and Technology, 14**, 597–613.
> https://doi.org/10.1007/s12553-024-00835-w

## Deliverables

| File | Role |
|---|---|
| `AML_Ensemble_Disease_Prediction.ipynb` | Final notebook: data prep → 15 ensembles → 6 metrics → RPI → explainability |
| `pipeline.py` | Ingestion + model-based cleaning (MICE/RF imputation, IsolationForest *flagging*, RobustScaler) |
| `models.py` | 15 ensemble variants from the paper's Table 1, incl. custom **Dagging** and **LogitBoost** |
| `experiments.py` | 5-fold stratified CV + inner GridSearchCV, 6 metrics, best-counts, RPI, auto commentary |
| `explainability.py` | Permutation importance, SHAP (beeswarm + per-patient waterfall), PDP, auto commentary |
| `datasets/` | The 16 source cohorts (read-only copies) |
| `results/` | Everything the notebook writes: CSV tables, JSON, figures, Markdown commentary |

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# full study: 16 datasets x 15 variants, tuning on  (~1-3 h on a laptop)
jupyter notebook AML_Ensemble_Disease_Prediction.ipynb

# smoke test: 4 datasets x 6 variants, no tuning  (~4 min)
AML_PROFILE=fast jupyter notebook AML_Ensemble_Disease_Prediction.ipynb
```

Headless reproduction of the dataset stage only:

```bash
python pipeline.py     # writes cleaned_datasets/ + cleaned_datasets/cleaning_report.csv
```

### Runtime knobs (environment variables read by notebook cell 2)

| Variable | Default | Meaning |
|---|---|---|
| `AML_PROFILE` | `report` | `report` = full study, `fast` = 4 datasets × 6 variants, no tuning |
| `AML_DATASETS` | all | cap the number of datasets |
| `AML_JOBS` | `-1` | parallel jobs for GridSearchCV / ensembles |
| `AML_TUNING` | `1` | `0` disables the inner GridSearchCV |

## Datasets (16 cohorts, 5 disease families)

Heart disease (Cleveland, Hungarian, Switzerland, Long Beach VA, heart failure), renal disease
(CKD full, CKD pre-cleaned, kidney stone), liver disease (BUPA, ILPD, COVID-19 liver cancer),
diabetes (Pima, Diabetes 2019, early-stage, diabetic retinopathy Debrecen) and dermatology.

All statistics, per-dataset citations and caveats are in `results/dataset_summary.csv` and §2 of the
notebook. Known caveats, documented rather than hidden:

* `kidney_disease` and `new_model` are the **same 250/150 cohort** (raw vs pre-cleaned feature set) —
  aggregate averages double-count it.
* Switzerland severity grade 4 has 5 patients → CV folds are capped at `k = 5` adaptively.
* Pima encodes missing values as `0` in five columns; the baseline keeps them as stored.

## Methodology in one paragraph

Exact duplicates are removed **before** the stratified 80/20 split. Every fitted object (imputer,
anomaly detector, scaler, one-hot encoder) is fitted on the **training split only** and applied to the
test split. Missing values are reconstructed by models, never by a global mean: numerics by
`IterativeImputer` (MICE with BayesianRidge), categoricals by a per-column `RandomForestClassifier`.
Aberrant patients are **flagged, not deleted**: in medicine an extreme biomarker is the pathology, so
`IsolationForest` only annotates rows (`is_aberrant`, `anomaly_score`) and `RobustScaler` (median/IQR)
rescales without erasing them. Evaluation is 5-fold stratified CV with per-fold refitting of the whole
preprocessing chain and an inner GridSearchCV; metrics are Accuracy, Precision, Recall, F1, ROC-AUC and
AUPRC, with binary problems measured on the positive (disease) class because a false negative is the
expensive error.

## Results produced by the notebook

* Per-metric tables (paper Tables 3–13) and the best-count table (paper Table 16).
* Family-level comparison and the **Relative Performance Index** (paper Table 15).
* A reproduction check of the paper's conclusion (stacking > boosting > bagging, LogitBoost weakest).
* Heatmaps and confusion matrices.
* Explainability: permutation importance, SHAP beeswarm, per-patient waterfall, partial dependence,
  plus auto-generated comments (`results/results_commentary.md`, `results/explainability/explainability_report.md`).
