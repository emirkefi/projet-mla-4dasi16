# Sections 4 & 5 — Methodology, Architecture Diagrams & Bagging / Random Forest Benchmark

**Role:** Student 3 — Bagging & Random Forest Specialist

## Deliverables on This Branch
- `section_4_5_methodology_and_implementation.md`: Bias–variance decomposition, mathematical formulation of Bagging, Random Forest, Extra Trees, Boosting, Voting, and Stacking, plus an end-to-end **Mermaid pipeline architecture diagram**.
- `bagging_models.py`: Baseline `DecisionTreeClassifier`, `BaggingClassifier`, `RandomForestClassifier`, and `ExtraTreesClassifier` with matched ensemble capacity (200 trees) and single-threaded CPU timing.
- `results/bagging_results.csv`.

## Key Results (16 Clinical Datasets, 5-Fold Stratified CV)
| Model | Mean CV Accuracy | Mean CV Macro-F1 | Mean CV ROC-AUC | Avg Rank (F1 / AUC) | Mean Train (ms) |
|---|---:|---:|---:|---:|---:|
| **Extra Trees** | **86.14%** | 0.8121 | **0.8745** | **4.25 (#1)** / 4.16 | **96.0** |
| **Random Forest** | **86.21%** | **0.8149** | **0.8745** | 4.75 / 4.81 | 132.4 |
| **Bagging** | 85.03% | 0.8034 | 0.8642 | 7.09 / 8.59 | 187.2 |
| **Decision Tree** *(baseline)* | 81.88% | 0.7779 | 0.8060 | 10.25 / 10.38 | 1.3 |

Notable highlights: **Extra Trees** achieves `100.0%` on CKD (Full), `99.6%` on COVID-19 Liver, `99.5%` on CKD (Subset), and `98.6%` on Dermatology; **Random Forest** reaches `96.4%` on Diabetes (2019) and `94.3%` on Heart (Switzerland).
