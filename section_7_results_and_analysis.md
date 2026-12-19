# Section 7: Results & Statistical Analysis

> **Current Benchmark Scope:** Evaluates **11 models** (AdaBoost, Bagging, CatBoost, Decision Tree, Extra Trees, GBM, LightGBM, Random Forest, Stacking, Voting (Soft), XGBoost) across **16 cleaned clinical datasets** using identical 5-fold Stratified Cross-Validation splits (leak-free fold-local preprocessing) and holdout test partitions. When Dataset #16 or teammates' additional model families (`results/*_results.csv`) are added, re-running `statistical_analysis.py` automatically regenerates every table, statistical test, and figure below.

---

## 7.1 Overall Comparative Leaderboard

All evaluated models (Baseline Tree, Bagging, Classic & Modern Gradient Boosting, Soft Voting, and Stacking) were evaluated under identical 5-fold Stratified CV splits, balanced class weighting, and single-threaded CPU execution (`n_jobs=1` / `thread_count=1`) for fair accuracy and runtime benchmarking.

| Model | CV Macro-F1 (Mean±Std) | CV ROC-AUC (Mean±Std) | CV Bal. Acc | CV Accuracy | Avg Rank (F1) | Avg Rank (AUC) | Mean Train (ms) | Mean Infer (ms/1k) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Extra Trees | 0.8121 ± 0.1624 | 0.8745 ± 0.1264 | 0.8088 | 0.8614 | 4.25 | 4.16 | 96.0 | 112.44 |
| Stacking | 0.8042 ± 0.1738 | 0.8712 ± 0.1461 | 0.8054 | 0.8650 | 4.66 | 2.84 | 1627.9 | 307.00 |
| Voting (Soft) | 0.8174 ± 0.1526 | 0.8785 ± 0.1240 | 0.8158 | 0.8645 | 4.66 | 2.94 | 452.2 | 241.98 |
| Random Forest | 0.8149 ± 0.1510 | 0.8745 ± 0.1237 | 0.8118 | 0.8621 | 4.75 | 4.81 | 132.4 | 105.47 |
| LightGBM | 0.8145 ± 0.1538 | 0.8673 ± 0.1367 | 0.8136 | 0.8603 | 5.00 | 6.16 | 27.3 | 17.49 |
| CatBoost | 0.8155 ± 0.1510 | 0.8743 ± 0.1257 | 0.8140 | 0.8622 | 5.34 | 5.06 | 185.9 | 8.51 |
| GBM | 0.8115 ± 0.1547 | 0.8742 ± 0.1234 | 0.8110 | 0.8563 | 6.00 | 5.66 | 206.1 | 10.71 |
| XGBoost | 0.8047 ± 0.1654 | 0.8693 ± 0.1301 | 0.8038 | 0.8552 | 6.72 | 6.91 | 33.4 | 9.41 |
| Bagging | 0.8034 ± 0.1578 | 0.8642 ± 0.1289 | 0.8033 | 0.8503 | 7.09 | 8.59 | 187.2 | 141.20 |
| AdaBoost | 0.7771 ± 0.1504 | 0.8546 ± 0.1375 | 0.7772 | 0.8284 | 7.28 | 8.50 | 142.9 | 141.61 |
| Decision Tree | 0.7779 ± 0.1564 | 0.8060 ± 0.1458 | 0.7815 | 0.8188 | 10.25 | 10.38 | 1.3 | 1.50 |

---

## 7.2 Per-Dataset Comparative Performance (5-Fold CV Macro-F1 / ROC-AUC)

Bold entries indicate the highest 5-Fold CV Macro-F1 per dataset.

| Dataset | AdaBoost (F1 / AUC) | Bagging (F1 / AUC) | CatBoost (F1 / AUC) | Decision Tree (F1 / AUC) | Extra Trees (F1 / AUC) | GBM (F1 / AUC) | LightGBM (F1 / AUC) | Random Forest (F1 / AUC) | Stacking (F1 / AUC) | Voting (Soft) (F1 / AUC) | XGBoost (F1 / AUC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BUPA Liver | 0.705 / 0.759 | 0.717 / 0.754 | **0.722** / 0.755 | 0.620 / 0.639 | 0.674 / 0.761 | 0.690 / 0.764 | 0.695 / 0.763 | 0.710 / 0.762 | 0.690 / 0.777 | 0.697 / 0.773 | 0.681 / 0.772 |
| CKD (Full) | 0.989 / 1.000 | 0.989 / 1.000 | 0.987 / 1.000 | 0.973 / 0.985 | **1.000** / 1.000 | 0.989 / 1.000 | 0.989 / 1.000 | 0.992 / 1.000 | 0.995 / 1.000 | 0.989 / 1.000 | 0.989 / 1.000 |
| CKD (Subset) | 0.981 / 0.999 | 0.984 / 0.992 | 0.989 / 1.000 | 0.976 / 0.984 | **0.995** / 1.000 | 0.987 / 0.999 | 0.992 / 1.000 | 0.987 / 1.000 | 0.987 / 1.000 | 0.987 / 1.000 | 0.987 / 1.000 |
| COVID-19 Liver | 0.992 / 0.999 | 0.992 / 0.996 | 0.990 / 0.999 | 0.982 / 0.990 | **0.995** / 1.000 | 0.990 / 1.000 | 0.990 / 1.000 | 0.992 / 1.000 | 0.992 / 1.000 | 0.990 / 1.000 | 0.992 / 0.998 |
| Dermatology | 0.575 / 0.942 | 0.957 / 0.996 | 0.981 / 0.999 | 0.914 / 0.963 | **0.985** / 1.000 | 0.970 / 1.000 | 0.974 / 1.000 | 0.974 / 1.000 | 0.977 / 0.999 | 0.974 / 1.000 | 0.970 / 0.999 |
| Diabetes (2019) | 0.896 / 0.970 | 0.953 / 0.984 | 0.938 / 0.985 | 0.928 / 0.964 | 0.953 / 0.966 | 0.948 / 0.986 | 0.953 / 0.989 | **0.955** / 0.984 | 0.952 / 0.988 | 0.951 / 0.988 | 0.953 / 0.987 |
| Diabetic Retinopathy | 0.666 / 0.742 | 0.679 / 0.754 | 0.697 / 0.770 | 0.629 / 0.662 | 0.695 / 0.771 | 0.706 / 0.783 | 0.696 / 0.775 | 0.678 / 0.756 | 0.707 / 0.781 | **0.711** / 0.779 | 0.702 / 0.772 |
| Early Diabetes Risk | 0.962 / 0.990 | 0.972 / 0.996 | 0.976 / 0.999 | 0.962 / 0.973 | 0.982 / 0.999 | 0.978 / 0.997 | 0.978 / 0.997 | 0.978 / 0.999 | **0.986** / 0.999 | 0.974 / 0.999 | 0.974 / 0.996 |
| Heart (Cleveland) | 0.783 / 0.878 | 0.810 / 0.892 | 0.817 / 0.900 | 0.772 / 0.794 | 0.817 / 0.916 | 0.796 / 0.890 | 0.813 / 0.892 | 0.823 / 0.913 | 0.827 / 0.912 | **0.837** / 0.910 | 0.836 / 0.898 |
| Heart (Hungarian) | 0.809 / 0.882 | 0.793 / 0.884 | 0.804 / 0.884 | 0.760 / 0.775 | 0.809 / 0.894 | **0.824** / 0.887 | 0.804 / 0.883 | 0.799 / 0.883 | 0.804 / 0.898 | 0.801 / 0.897 | 0.788 / 0.871 |
| Heart (Switzerland) | **0.583** / 0.561 | 0.516 / 0.609 | 0.518 / 0.617 | 0.577 / 0.665 | 0.472 / 0.598 | 0.512 / 0.674 | 0.516 / 0.556 | 0.552 / 0.639 | 0.483 / 0.474 | 0.516 / 0.617 | 0.479 / 0.604 |
| Heart (VA) | 0.617 / 0.612 | 0.621 / 0.671 | **0.690** / 0.684 | 0.605 / 0.605 | 0.660 / 0.688 | 0.643 / 0.637 | 0.670 / 0.663 | 0.656 / 0.677 | 0.526 / 0.691 | 0.661 / 0.682 | 0.615 / 0.652 |
| Heart Failure | 0.782 / 0.880 | 0.786 / 0.874 | 0.798 / 0.904 | 0.750 / 0.760 | 0.783 / 0.897 | 0.812 / 0.896 | 0.815 / 0.899 | 0.816 / 0.901 | 0.818 / 0.911 | **0.826** / 0.911 | 0.811 / 0.907 |
| ILPD Liver | 0.594 / 0.749 | 0.580 / 0.731 | 0.593 / 0.753 | 0.568 / 0.658 | **0.622** / 0.771 | 0.609 / 0.745 | 0.607 / 0.745 | 0.600 / 0.759 | 0.571 / 0.774 | 0.599 / 0.768 | 0.568 / 0.748 |
| Kidney Stone | 0.763 / 0.881 | 0.785 / 0.875 | 0.818 / 0.906 | 0.752 / 0.767 | 0.821 / 0.912 | 0.807 / 0.906 | **0.821** / 0.901 | 0.799 / 0.895 | 0.821 / 0.906 | 0.821 / 0.901 | 0.798 / 0.891 |
| Pima Diabetes | 0.736 / 0.829 | 0.721 / 0.818 | 0.729 / 0.831 | 0.678 / 0.715 | 0.731 / 0.820 | 0.723 / 0.823 | 0.718 / 0.814 | 0.729 / 0.825 | 0.732 / 0.830 | **0.745** / 0.830 | 0.731 / 0.815 |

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
| BUPA Liver | 113.3 | 145.8 | 121.5 | 0.8 | 93.5 | 117.8 | 16.1 | 124.5 | 1316.9 | 293.0 | 19.3 | 120.32 | 123.13 | 6.41 | 1.47 | 113.57 | 7.16 | 13.66 | 100.05 | 208.38 | 242.47 | 6.93 |
| CKD (Full) | 153.8 | 149.9 | 208.5 | 1.0 | 79.8 | 187.9 | 23.0 | 112.5 | 1618.8 | 393.2 | 20.1 | 109.13 | 105.77 | 9.30 | 1.08 | 74.59 | 5.95 | 10.56 | 73.76 | 229.22 | 182.08 | 6.81 |
| CKD (Subset) | 126.2 | 136.8 | 100.1 | 0.8 | 79.6 | 141.4 | 19.1 | 112.0 | 1242.3 | 281.6 | 27.4 | 106.83 | 102.70 | 5.60 | 1.13 | 80.78 | 7.26 | 15.19 | 73.34 | 152.18 | 167.64 | 10.98 |
| COVID-19 Liver | 166.5 | 165.1 | 371.2 | 1.4 | 83.2 | 213.0 | 33.7 | 116.3 | 1710.4 | 496.4 | 29.0 | 99.23 | 95.24 | 7.29 | 1.21 | 70.98 | 8.04 | 14.49 | 66.36 | 173.61 | 143.08 | 7.00 |
| Dermatology | 133.3 | 145.1 | 184.4 | 0.8 | 93.3 | 791.1 | 93.5 | 120.4 | 1833.0 | 490.7 | 58.9 | 115.94 | 115.67 | 6.40 | 1.24 | 98.33 | 34.91 | 49.21 | 85.07 | 263.68 | 215.97 | 14.24 |
| Diabetes (2019) | 167.9 | 228.2 | 182.3 | 1.6 | 123.9 | 206.6 | 27.9 | 146.4 | 1859.7 | 582.8 | 46.0 | 47.82 | 55.14 | 3.89 | 0.55 | 45.48 | 5.70 | 9.66 | 41.49 | 173.19 | 103.52 | 5.49 |
| Diabetic Retinopathy | 320.1 | 624.0 | 267.2 | 5.6 | 174.3 | 467.6 | 62.7 | 293.3 | 3205.2 | 801.4 | 113.5 | 39.98 | 46.05 | 2.32 | 0.54 | 57.48 | 5.05 | 10.24 | 41.65 | 93.37 | 95.86 | 5.02 |
| Early Diabetes Risk | 128.5 | 150.1 | 211.6 | 0.9 | 90.7 | 146.8 | 22.5 | 113.8 | 1510.5 | 461.4 | 17.9 | 84.16 | 85.09 | 7.91 | 0.86 | 62.63 | 7.96 | 11.20 | 59.49 | 228.25 | 165.86 | 4.98 |
| Heart (Cleveland) | 115.9 | 140.8 | 197.1 | 0.8 | 86.2 | 122.4 | 17.9 | 113.8 | 1602.8 | 356.0 | 40.5 | 138.30 | 139.19 | 7.53 | 1.43 | 103.68 | 8.25 | 14.48 | 104.56 | 248.04 | 222.54 | 7.81 |
| Heart (Hungarian) | 117.9 | 139.3 | 93.9 | 0.8 | 84.5 | 120.3 | 16.5 | 114.6 | 1615.0 | 490.4 | 23.0 | 144.41 | 141.21 | 7.38 | 1.53 | 107.64 | 8.94 | 14.22 | 104.17 | 278.19 | 238.40 | 8.18 |
| Heart (Switzerland) | 104.3 | 110.0 | 229.9 | 0.5 | 74.3 | 82.8 | 11.8 | 100.8 | 1258.2 | 263.4 | 10.7 | 327.70 | 313.20 | 18.50 | 3.25 | 241.84 | 14.78 | 25.90 | 227.62 | 603.62 | 539.95 | 13.52 |
| Heart (VA) | 112.7 | 136.1 | 187.1 | 0.8 | 82.0 | 106.0 | 14.8 | 111.2 | 1674.0 | 487.4 | 21.2 | 207.02 | 210.50 | 11.39 | 2.16 | 157.70 | 13.12 | 17.93 | 155.13 | 402.97 | 324.31 | 10.68 |
| Heart Failure | 117.6 | 148.4 | 138.5 | 0.9 | 90.2 | 124.8 | 18.1 | 117.8 | 1354.5 | 548.4 | 21.6 | 136.05 | 139.56 | 7.71 | 1.52 | 115.72 | 9.78 | 16.81 | 103.73 | 219.00 | 245.15 | 10.08 |
| ILPD Liver | 147.2 | 219.2 | 217.8 | 1.6 | 108.9 | 185.2 | 22.9 | 153.0 | 1785.8 | 561.4 | 32.8 | 74.18 | 78.88 | 8.15 | 0.81 | 74.79 | 6.92 | 11.01 | 64.38 | 317.97 | 158.96 | 6.37 |
| Kidney Stone | 99.8 | 112.2 | 103.4 | 0.5 | 74.3 | 81.7 | 8.7 | 104.2 | 948.4 | 336.6 | 13.8 | 457.89 | 444.37 | 23.43 | 4.52 | 323.77 | 21.87 | 32.09 | 334.60 | 1206.07 | 693.44 | 26.36 |
| Pima Diabetes | 161.2 | 244.0 | 160.0 | 1.8 | 118.1 | 202.6 | 27.3 | 163.8 | 1510.3 | 391.0 | 37.8 | 56.82 | 63.42 | 3.03 | 0.66 | 70.10 | 5.59 | 13.14 | 52.13 | 114.23 | 132.46 | 6.07 |

![Execution Time Comparison](results/figures/execution_time_comparison.png)

---

## 7.5 Non-Parametric Statistical Rank Analysis (Friedman & Nemenyi Tests)

Following Demšar (2006), we evaluate statistical significance across the $N = 16$ benchmark datasets using the tie-corrected **Friedman $\chi^2_F$ test**, the less conservative **Iman–Davenport $F_F$ correction**, and the **Nemenyi post-hoc test** ($\alpha = 0.05$, Critical Difference $\text{CD} = q_{0.05} \sqrt{\frac{k(k+1)}{6N}}$).

| Metric | Friedman χ² | Friedman p | Iman–Davenport F_F | Iman–Davenport p | Nemenyi CD (α=0.05) | Significant? |
| --- | --- | --- | --- | --- | --- | --- |
| 5-Fold CV Macro-F1 | 46.291 | 0.0000 | 6.107 | 0.0000 | 3.774 | Yes (p < 0.05) |
| 5-Fold CV ROC-AUC (OvR) | 86.366 | 0.0000 | 17.594 | 0.0000 | 3.774 | Yes (p < 0.05) |
| 5-Fold CV Balanced Accuracy | 42.751 | 0.0000 | 5.469 | 0.0000 | 3.774 | Yes (p < 0.05) |
| 5-Fold CV Accuracy | 68.659 | 0.0000 | 11.275 | 0.0000 | 3.774 | Yes (p < 0.05) |
| Training Time (Lower = Better) | 148.875 | 0.0000 | 200.730 | 0.0000 | 3.774 | Yes (p < 0.05) |

### Pairwise Nemenyi Post-Hoc $p$-Values — 5-Fold CV Macro-F1

| Model | Extra Trees | Stacking | Voting (Soft) | Random Forest | LightGBM | CatBoost | GBM | XGBoost | Bagging | AdaBoost | Decision Tree |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Extra Trees | 1.0 | 1.0 | 1.0 | 1.0 | 0.9999 | 0.9977 | 0.9228 | 0.5734 | 0.3502 | 0.2564 | 0.0 |
| Stacking | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9877 | 0.8043 | 0.5927 | 0.477 | 0.0001 |
| Voting (Soft) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9877 | 0.8043 | 0.5927 | 0.477 | 0.0001 |
| Random Forest | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.993 | 0.8466 | 0.6499 | 0.5347 | 0.0001 |
| LightGBM | 0.9999 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9989 | 0.931 | 0.7891 | 0.687 | 0.0004 |
| CatBoost | 0.9977 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9854 | 0.9228 | 0.8595 | 0.0014 |
| GBM | 0.9228 | 0.9877 | 0.9877 | 0.993 | 0.9989 | 1.0 | 1.0 | 0.9999 | 0.9977 | 0.9915 | 0.013 |
| XGBoost | 0.5734 | 0.8043 | 0.8043 | 0.8466 | 0.931 | 0.9854 | 0.9999 | 1.0 | 1.0 | 1.0 | 0.0912 |
| Bagging | 0.3502 | 0.5927 | 0.5927 | 0.6499 | 0.7891 | 0.9228 | 0.9977 | 1.0 | 1.0 | 1.0 | 0.2034 |
| AdaBoost | 0.2564 | 0.477 | 0.477 | 0.5347 | 0.687 | 0.8595 | 0.9915 | 1.0 | 1.0 | 1.0 | 0.2858 |
| Decision Tree | 0.0 | 0.0001 | 0.0001 | 0.0001 | 0.0004 | 0.0014 | 0.013 | 0.0912 | 0.2034 | 0.2858 | 1.0 |

### Pairwise Nemenyi Post-Hoc $p$-Values — Training Execution Time

| Model | Decision Tree | LightGBM | XGBoost | Extra Trees | Random Forest | AdaBoost | GBM | CatBoost | Bagging | Voting (Soft) | Stacking |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | 1.0 | 0.9854 | 0.9387 | 0.3013 | 0.0013 | 0.0004 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| LightGBM | 0.9854 | 1.0 | 1.0 | 0.9633 | 0.0847 | 0.0383 | 0.0016 | 0.0008 | 0.0 | 0.0 | 0.0 |
| XGBoost | 0.9387 | 1.0 | 1.0 | 0.993 | 0.169 | 0.0847 | 0.0048 | 0.0025 | 0.0001 | 0.0 | 0.0 |
| Extra Trees | 0.3013 | 0.9633 | 0.993 | 1.0 | 0.8332 | 0.6686 | 0.1485 | 0.0981 | 0.013 | 0.0 | 0.0 |
| Random Forest | 0.0013 | 0.0847 | 0.169 | 0.8332 | 1.0 | 1.0 | 0.9898 | 0.9724 | 0.705 | 0.0271 | 0.0008 |
| AdaBoost | 0.0004 | 0.0383 | 0.0847 | 0.6686 | 1.0 | 1.0 | 0.9989 | 0.9954 | 0.8595 | 0.0624 | 0.0025 |
| GBM | 0.0 | 0.0016 | 0.0048 | 0.1485 | 0.9898 | 0.9989 | 1.0 | 1.0 | 0.9994 | 0.4394 | 0.0532 |
| CatBoost | 0.0 | 0.0008 | 0.0025 | 0.0981 | 0.9724 | 0.9954 | 1.0 | 1.0 | 0.9999 | 0.554 | 0.0847 |
| Bagging | 0.0 | 0.0 | 0.0001 | 0.013 | 0.705 | 0.8595 | 0.9994 | 0.9999 | 1.0 | 0.9228 | 0.3674 |
| Voting (Soft) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0271 | 0.0624 | 0.4394 | 0.554 | 0.9228 | 1.0 | 0.9982 |
| Stacking | 0.0 | 0.0 | 0.0 | 0.0 | 0.0008 | 0.0025 | 0.0532 | 0.0847 | 0.3674 | 0.9982 | 1.0 |

### Demšar Critical Difference (CD) Rank Diagrams

Models connected by a thick horizontal clique bar show no statistically significant difference at $\alpha = 0.05$.

![Critical Difference Diagrams](results/figures/critical_difference_diagram.png)

---

## 7.6 Plug-and-Play Team Integration Guide

To merge teammates' models (e.g., Logistic Regression, SVM, Random Forest, KNN, MLP) into Section 7:
1. Save a CSV in `results/<family>_results.csv` matching the columns of `results/boosting_results.csv` (minimum required: `dataset_key`, `dataset`, `model`, `cv_accuracy_mean`, `cv_balanced_acc_mean`, `cv_macro_f1_mean`, `cv_roc_auc_mean`, `holdout_train_time_ms`, `infer_ms_per_1k_samples`, `n_samples`).
2. Optionally save holdout predictions in `results/<family>_predictions.json` with the same structure as `results/boosting_predictions.json` to include them in the ROC and Confusion Matrix plots.
3. Re-run `.venv/bin/python statistical_analysis.py` to regenerate all tables, Friedman/Nemenyi tests across all models, CD diagrams, and this report automatically.
