# Final Presentation Deck Outline — Ensemble Learning for Clinical Disease Prediction (12 Slides)

> Ready-to-build slide structure for Student 6's final `.pptx` (pairs directly with the figures in `results/figures/` and Oussama's validation deck on `origin/modelling`).

---

### Slide 1 — Title Slide
- **Title:** Ensemble Learning for Clinical Disease Prediction
- **Subtitle:** A Leak-Free Comparative Benchmark of Bagging, Boosting, Voting, and Stacking Across 15+ Clinical Datasets
- **Team:** 6-Member AML Classification Group | Reference: Mahajan et al. (2024), *Health and Technology*

### Slide 2 — Clinical Problem & Motivation
- Why single classifiers fail on clinical tabular data (small $N$, up to 20.85% missingness, up to 12.62:1 class imbalance).
- Why published benchmarks are often optimistic (duplicate patient leakage, pre-split imputation, no statistical rank testing).
- Project goal: Reproducible, leak-free multi-dataset benchmark + statistical significance testing.

### Slide 3 — Literature Review: Mahajan et al. (2024)
- Summary of Mahajan et al. (2024): 15 ensemble variants × 16 UCI/Kaggle datasets × 6 metrics.
- Key reference findings: Stacking > Boosting > Bagging; no universal single winner.
- Our methodological upgrades: pre-split deduplication, fold-local preprocessing, exact CPU latency, Friedman/Nemenyi CD tests.

### Slide 4 — Dataset Overview (Section 3)
- **15 ingested clinical tabular datasets** (6,794 raw → 5,869 clean rows after removing 924 exact duplicates & 1 NA target).
- 11 Binary + 4 Multi-class tasks; IR `1.00:1` to `12.62:1`; missingness `0%` to `20.85%`.
- Highlight duplicate leakage prevented: Diabetes 2019 (66.4% dups), Early Diabetes Risk (51.7% dups).
- Note on Dataset #16 (6 GB HAM10000 archive): plug-and-play drop-in outside Git.

### Slide 5 — Leak-Free Pipeline Architecture (Sections 4 & 5)
- Insert Mermaid architecture diagram from `section_4_5_methodology_and_implementation.md`.
- Pre-split deduplication → Stratified 5-Fold CV with fold-local `ColumnTransformer` + 80/20 Holdout (MICE/RF imputation + IsolationForest).
- Balanced class/sample weights across all 11 models.

### Slide 6 — Ensemble Families & Experimental Protocol (Section 6)
- 11 models across 5 families: Baseline (`Decision Tree`), Bagging (`Bagging`, `Random Forest`, `Extra Trees`), Classic Boosting (`AdaBoost`, `GBM`), Modern Boosting (`XGBoost`, `LightGBM`, `CatBoost`), Heterogeneous (`Voting (Soft)`, `Stacking`).
- Matched capacity, `GridSearchCV` inner tuning, single-threaded CPU timing (`n_jobs=1`).

### Slide 7 — Overall Leaderboard (Section 7.1)
- Highlight top performers across 15 datasets:
  - **Best Macro-F1:** CatBoost (`0.7155`, rank `4.27`), Extra Trees (`0.7145`), Stacking (`0.7124`), Voting (`0.7102`).
  - **Best ROC-AUC:** Voting (Soft) (`0.8500`, rank `2.27`), Stacking (`0.8466`, rank `2.97`).
  - **Best Balanced Accuracy:** Stacking (`0.7264`, rank `3.40`).
  - **Baseline:** Decision Tree (`0.6655` F1, `0.7438` AUC — rank `10.73` / `10.93`).

### Slide 8 — Per-Dataset Performance Heatmap (Section 7.2)
- Visual: `results/figures/performance_heatmap.png`
- Takeaways: Near-perfect scores on CKD & Dermatology (`>0.97` F1); extreme difficulty on 5-class imbalanced Heart cohorts (Cleveland, Switzerland, VA).

### Slide 9 — Holdout ROC Curves & Error Analysis (Section 7.3)
- Visuals: `results/figures/roc_curves_grid.png` and `results/figures/confusion_matrices_grid.png`
- Highlight binary vs. 5/6-class OvR ROC discrimination and minority-class recall behavior.

### Slide 10 — Friedman & Nemenyi Statistical Rank Analysis (Section 7.5)
- Visual: `results/figures/critical_difference_diagram.png`
- Every metric statistically significant ($p < 0.0001$, $\text{CD} = 3.898$):
  - All ensembles except Bagging significantly beat Decision Tree on Macro-F1.
  - **Voting (Soft)** & **Stacking** significantly outperform XGBoost, LightGBM, AdaBoost, GBM, Bagging, and Decision Tree on ROC-AUC.

### Slide 11 — Training & Inference Latency Trade-Off (Section 7.4)
- Visual: `results/figures/execution_time_comparison.png`
- Pareto frontier: **CatBoost** (`73.1 ms` train, `7.21 ms/1k` infer) and **LightGBM** (`31.1 ms` train) deliver near-top F1 at **$8\times\text{–}19\times$ lower cost** than **Stacking** (`582.0 ms` train, `137.34 ms/1k` infer).

### Slide 12 — Conclusion, Clinical Recommendations & Future Work (Section 8)
- Practical model selection guide (Screening → Voting/Stacking; Real-time bedside → CatBoost; Small noisy cohorts → Extra Trees).
- Week 13 validation gates passed (`G1–G5`); Future work: probability calibration, SHAP explainability, multimodal HAM10000 integration.
