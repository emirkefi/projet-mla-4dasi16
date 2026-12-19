# Ensemble Learning for Clinical Disease Prediction — AML Classification Benchmark

A reproducible, leak-free comparative study of **11 classification models across 5 ensemble families** (Baseline Tree, Bagging, Classic Boosting, Modern Gradient Boosting, Soft Voting, and Stacking) evaluated on **15 clinical tabular datasets** (with the 16th 6 GB HAM10000 archive supported as a local drop-in outside Git), inspired by:

> Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* **Health and Technology, 14**, 597–613. https://doi.org/10.1007/s12553-024-00835-w

---

## Team Structure & Deliverables

| Member | Primary Role | Code Modules | Report Deliverables |
|---|---|---|---|
| **Student 1** | Team Lead & Data Pipeline Architect | `pipeline.py`, `universal_model_cleaning_pipeline.py`, `README.md` | `section_3_dataset_description.md` (15+1 dataset summary + Week 13 Validation Plan) |
| **Student 2** | Literature & Stacking / Voting Specialist | `stacking_voting_models.py` | `section_1_2_intro_and_literature_review.md` |
| **Student 3** | Bagging & Random Forest Specialist | `bagging_models.py` | `section_4_5_methodology_and_implementation.md` (with Mermaid architecture diagram) |
| **Student 4** | Boosting Specialist (AdaBoost & GBM) | `classic_boosting_models.py` | `section_6_experiments.md` |
| **Student 5** | Advanced Boosting & Statistical Analysis | `boosting_models.py`, `statistical_analysis.py` | `section_7_results_and_analysis.md` (tables, ROC, CM, Friedman/Nemenyi CD diagrams) |
| **Student 6** | Evaluation, Visualization & Presentation Lead | Centralized evaluation & report compiler (`statistical_analysis.py`) | `section_8_conclusion.md`, `FINAL_REPORT.md`, final presentation slides |

---

## Project Structure

```text
AML/
├── pipeline.py                                  # Automated ingestion, deduplication & leak-free preprocessing
├── universal_model_cleaning_pipeline.py         # Extended model-based cleaning (MICE/RF/IsolationForest)
├── bagging_models.py                            # Student 3: Decision Tree, Bagging, Random Forest, Extra Trees
├── classic_boosting_models.py                   # Student 4: Tuned AdaBoost & GBM with balanced weights
├── boosting_models.py                           # Student 5: XGBoost, LightGBM, CatBoost with CPU timing
├── stacking_voting_models.py                    # Student 2: GridSearchCV-tuned Soft Voting & Classical Stacking
├── statistical_analysis.py                      # Students 5 & 6: Unified merge, Friedman/Nemenyi tests & figures
├── section_1_2_intro_and_literature_review.md   # Sections 1–2
├── section_3_dataset_description.md             # Section 3 + Week 13 Validation Plan
├── section_4_5_methodology_and_implementation.md# Sections 4–5 + Mermaid pipeline diagram
├── section_6_experiments.md                     # Section 6: Experimental protocol & grids
├── section_7_results_and_analysis.md            # Section 7: Auto-generated tables, stats & figures
├── section_8_conclusion.md                      # Section 8: Synthesis, limitations & future work
├── FINAL_REPORT.md                              # Complete compiled report (Sections 1–8)
├── cleaned_datasets/                            # Pre-split deduplicated datasets & cleaning report
└── results/                                     # Standardized *_results.csv, *_predictions.json & figures/
```

---

## Quick Start & Reproduction

```bash
# 1. Activate the virtual environment
source .venv/bin/activate

# 2. Run all model families (exports unified CSVs & holdout predictions to results/)
python bagging_models.py
python classic_boosting_models.py
python boosting_models.py
python stacking_voting_models.py

# 3. Run centralized statistical analysis (Friedman, Iman-Davenport, Nemenyi CD & all figures)
python statistical_analysis.py
```

### Handling Dataset #16 (6 GB Archive)
The 16th dataset (6 GB HAM10000 archive) is excluded from Git due to repository size limits. Dropping it into the project root directory allows `UniversalDatasetPipeline` to auto-discover, clean, and evaluate it without modifying any code.
