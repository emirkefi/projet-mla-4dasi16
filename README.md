# Section 3 — Dataset Description, Automated Ingestion Pipeline & Week 13 Validation Plan

**Role:** Student 1 — Team Lead & Data Pipeline Architect

## Deliverables on This Branch
- `section_3_dataset_description.md`: Comprehensive dataset summary table across all clinical tabular cohorts (raw/clean rows, feature types, missingness %, class distributions, imbalance ratios), data quality caveats, and the **Week 13 Validation Plan (Gates G1–G5)**.
- `pipeline.py` & `universal_model_cleaning_pipeline.py`: Format-agnostic ingestion (`.csv`, `.data`, `.arff`, `.xlsx`, `.zip`), automatic headerless detection, schema/token normalization, pre-split deduplication option, and fold-local `ColumnTransformer` (imputation, scaling, one-hot encoding).
- `dataset_summary.csv` & `cleaned_datasets/cleaning_report.csv`.

## Dataset Coverage
- **16 tabular clinical cohorts** across Cardiovascular, Diabetes, Renal, Liver, and Dermatology domains (`covid-liver.csv` included in the 16-dataset benchmark).
- **6 GB HAM10000 image archive:** Excluded from Git transfer due to repository size limits; automatically ingested by `UniversalDatasetPipeline` when placed locally.
