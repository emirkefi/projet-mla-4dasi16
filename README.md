# Ensemble Learning for Clinical Disease Prediction — AML Classification Benchmark

A reproducible comparative evaluation of **11 classification models across 5 ensemble families** (Baseline Tree, Bagging, Classic Boosting, Modern Gradient Boosting, Soft Voting, and Stacking) across **16 clinical tabular datasets** (with the 6 GB HAM10000 image archive supported as a local drop-in outside Git), reproducing the protocol and conclusions of:

> **Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024).** *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* **Health and Technology, 14**, 597–613. https://doi.org/10.1007/s12553-024-00835-w
> *(Companion review: Mahajan et al., 2023, Healthcare, PMC10297515)*

---

## Overall Leaderboard (16 Clinical Datasets × 11 Models, 5-Fold Stratified CV)

All Friedman & Iman–Davenport tests are **statistically significant ($p < 0.0001$, Nemenyi $\text{CD} = 3.774$ at $\alpha = 0.05$)**. Matching Mahajan et al. (2024), **Stacking** ranks **#1 in Accuracy (`86.50%`, rank `3.44`) and #1 in ROC-AUC rank (`2.84`)**, while **Voting (Soft)** leads mean **Macro-F1 (`0.8174`)** and **ROC-AUC (`0.8785`)**:

| Rank (Acc) | Model | Family | CV Accuracy | CV Macro-F1 | CV ROC-AUC | CV Bal. Acc | Avg Rank (AUC) | Mean Train (ms) | Mean Infer (ms/1k) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Stacking** | Stacking | **86.50%** | 0.8042 | 0.8712 | 0.8054 | **2.84** | 1627.9 | 307.00 |
| **2** | **Voting (Soft)** | Voting | **86.45%** | **0.8174** | **0.8785** | **0.8158** | 2.94 | 452.2 | 241.98 |
| **3** | **CatBoost** | Gradient Boosting | 86.22% | 0.8155 | 0.8743 | 0.8140 | 5.06 | 185.9 | **8.51** |
| **4** | **Random Forest** | Bagging | 86.21% | 0.8149 | 0.8745 | 0.8118 | 4.81 | 132.4 | 105.47 |
| **5** | **Extra Trees** | Bagging | 86.14% | 0.8121 | 0.8745 | 0.8088 | 4.16 | 96.0 | 112.44 |
| **6** | **LightGBM** | Gradient Boosting | 86.03% | 0.8145 | 0.8673 | 0.8136 | 6.16 | **27.3** | 17.49 |
| **7** | **GBM** | Classic Boosting | 85.63% | 0.8115 | 0.8742 | 0.8110 | 5.66 | 206.1 | 10.71 |
| **8** | **XGBoost** | Gradient Boosting | 85.52% | 0.8047 | 0.8693 | 0.8038 | 6.91 | 33.4 | 9.41 |
| **9** | **Bagging** | Bagging | 85.03% | 0.8034 | 0.8642 | 0.8033 | 8.59 | 187.2 | 141.20 |
| **10** | **AdaBoost** | Classic Boosting | 82.84% | 0.7771 | 0.8546 | 0.7772 | 8.50 | 142.9 | 141.61 |
| **11** | **Decision Tree** | Baseline Tree | 81.88% | 0.7779 | 0.8060 | 0.7815 | 10.38 | 1.3 | 1.50 |

---

## Side-by-Side Comparison with Mahajan et al. (2024) Table 3

| Dataset | Rows | Our Best CV Accuracy | Our Best Model | Our Best ROC-AUC | Mahajan et al. (2024) Best |
|---|---:|---:|---|---:|---:|
| CKD (Full) | 400 | **100.0%** | Extra Trees | 1.000 | 100% |
| CKD (Subset) | 400 | **99.5%** | Extra Trees | 1.000 | 100% |
| COVID-19 Liver | 450 | **99.6%** | Extra Trees | 1.000 | 100% |
| Early Diabetes Risk | 520 | **98.7%** | Stacking | 0.999 | 99% |
| Dermatology (6-class) | 366 | **98.6%** | Extra Trees | 1.000 | 97% |
| Diabetes (2019) | 951 | **96.4%** | Random Forest | 0.984 | 97% |
| Heart (Switzerland, binary) | 123 | **94.3%** | Random Forest | 0.639 | 96% *(Heart Comp.)* |
| Heart Failure | 299 | **85.3%** | Voting (Soft) | 0.911 | 99% |
| Heart (Hungarian, binary) | 294 | **84.0%** | GBM | 0.887 | 89% *(Heart Attack)* |
| Heart (Cleveland, binary) | 303 | **83.8%** | XGBoost | 0.898 | 89% *(Heart Attack)* |
| Kidney Stone | 90 | **82.2%** | CatBoost | 0.906 | 100% |
| Heart (VA, binary) | 200 | **80.0%** | CatBoost | 0.684 | — |
| Pima Diabetes | 768 | **77.6%** | Voting (Soft) | 0.830 | 80% |
| BUPA Liver | 345 | **73.6%** | CatBoost | 0.755 | 82% |
| ILPD Liver | 583 | **72.6%** | Stacking | 0.774 | 80% |
| Diabetic Retinopathy | 1,151 | **71.2%** | Voting (Soft) | 0.779 | 72% |

---

## Repository Branches & 6-Student Division

Each section of the project lives on its own dedicated branch with its own `README.md`, code, results, and report deliverables:

| Branch | Student Role | Deliverables |
|---|---|---|
| `section-1-2-intro-literature-stacking` | **Student 2** — Literature, Stacking & Voting | `README.md`, `section_1_2_intro_and_literature_review.md`, `stacking_voting_models.py`, `results/stacking_voting_*` |
| `section-3-dataset-description-pipeline` | **Student 1** — Team Lead & Data Pipeline | `README.md`, `section_3_dataset_description.md` (+ Week 13 Validation Plan), `pipeline.py`, `universal_model_cleaning_pipeline.py` |
| `section-4-5-methodology-bagging` | **Student 3** — Methodology & Bagging/RF | `README.md`, `section_4_5_methodology_and_implementation.md` (+ Mermaid diagrams), `bagging_models.py`, `results/bagging_*` |
| `section-6-experiments-classic-boosting` | **Student 4** — Experiments & AdaBoost/GBM | `README.md`, `section_6_experiments.md`, `classic_boosting_models.py`, `results/classic_boosting_*` |
| `section-7-results-advanced-boosting` | **Student 5** — Advanced Boosting & Stats | `README.md`, `section_7_results_and_analysis.md`, `boosting_models.py`, `statistical_analysis.py`, `reproduce_mahajan2024.py`, `results/figures/*.png` |
| `dashboard` | **Interactive Dashboard** — All Models & Stats | `README.md`, `build_dashboard.py`, `dashboard/index.html`, `dashboard/figures/*.png` |
| `section-8-conclusion-final-report` | **Student 6** — Conclusion, Report & Slides | `README.md`, `section_8_conclusion.md`, `FINAL_REPORT.md`, `presentation_outline.md` |

---

## Quick Start & Reproduction

```bash
source .venv/bin/activate
python reproduce_mahajan2024.py   # Runs all 16 tabular datasets x 11 models (Mahajan et al. 2024 aligned)
python statistical_analysis.py    # Generates Friedman/Nemenyi tests, CD diagrams, ROC/CM plots & Section 7
python build_dashboard.py         # Builds interactive dashboard at dashboard/index.html
```
