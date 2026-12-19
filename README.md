# Sections 1 & 2 — Introduction, Literature Review & Stacking / Voting Benchmark

**Role:** Student 2 — Literature & Stacking / Voting Specialist

## Deliverables on This Branch
- `section_1_2_intro_and_literature_review.md`: Clinical problem statement, deep dive into Mahajan et al. (2024) (*Health and Technology* 14:597–613, `doi:10.1007/s12553-024-00835-w`), theoretical foundations of Bagging, Boosting, Voting, and Stacking, and 13 core references.
- `stacking_voting_models.py`: Heterogeneous `VotingClassifier(voting="soft")` and `StackingClassifier` (Level-0: RF, Extra Trees, XGBoost, LightGBM, CatBoost; Level-1: regularized `LogisticRegression` on out-of-fold probabilities).
- `results/stacking_voting_results.csv` & `results/stacking_voting_best_params.csv`.

## Key Results (16 Clinical Datasets, 5-Fold Stratified CV)
| Model | Mean CV Accuracy | Mean CV Macro-F1 | Mean CV ROC-AUC | Avg Rank (Acc / AUC) | Mean Train (ms) |
|---|---:|---:|---:|---:|---:|
| **Stacking** | **86.50% (#1)** | 0.8042 | 0.8712 | **3.44 / 2.84 (#1)** | 1627.9 |
| **Voting (Soft)** | **86.45% (#2)** | **0.8174 (#1)** | **0.8785 (#1)** | 4.62 / 2.94 (#2) | 452.2 |

Matches Mahajan et al. (2024)'s headline finding: **Stacking and Soft Voting rank #1/#2 overall in accuracy and probabilistic discrimination across the 16 clinical cohorts**, reaching `98.7%` on Early Diabetes Risk, `99.5%` on CKD Full, `99.3%` on COVID-19 Liver, and `85.3%` on Heart Failure.
