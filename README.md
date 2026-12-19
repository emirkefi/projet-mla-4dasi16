# Section 7 — Advanced Boosting, Statistical Rank Analysis & Visualizations

**Role:** Student 5 — Advanced Boosting Specialist (XGBoost, LightGBM, CatBoost) & Statistical Analysis

## Deliverables on This Branch
- `section_7_results_and_analysis.md`: Auto-generated comparative leaderboard, per-dataset F1/AUC matrix, execution-time table, Friedman/Iman–Davenport/Nemenyi significance tables, and Critical Difference diagrams across all **16 datasets × 11 models**.
- `boosting_models.py` & `reproduce_mahajan2024.py`: XGBoost, LightGBM, CatBoost, and full Mahajan et al. (2024) aligned benchmark runner.
- `statistical_analysis.py`: Plug-and-play results aggregator, Demšar (2006) Friedman/Nemenyi engine, and 6 publication-ready figures in `results/figures/`.

## Key Advanced Boosting & Statistical Highlights
| Model | Mean CV Accuracy | Mean CV Macro-F1 | Mean CV ROC-AUC | Mean Train (ms) | Mean Infer (ms/1k) |
|---|---:|---:|---:|---:|---:|
| **CatBoost** | **86.22%** | **0.8155** | **0.8743** | 185.9 | **8.51** |
| **LightGBM** | 86.03% | 0.8145 | 0.8673 | **27.3 (#1 fastest ensemble)** | 17.49 |
| **XGBoost** | 85.52% | 0.8047 | 0.8693 | 33.4 | 9.41 |

- **Friedman & Iman–Davenport tests ($N=16$, $k=11$, $\text{CD}=3.774$):** Statistically significant ($p < 0.0001$) on **all 5 metrics** (Accuracy $\chi^2=68.66$, ROC-AUC $\chi^2=86.37$, Macro-F1 $\chi^2=46.29$, Balanced Acc $\chi^2=42.75$, Training Time $\chi^2=148.88$).
