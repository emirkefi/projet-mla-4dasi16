# Section 7: Results & Statistical Analysis

> **Current Benchmark Scope:** Evaluates **11 models** (AdaBoost, Bagging, CatBoost, Decision Tree, Extra Trees, GBM, LightGBM, Random Forest, Stacking, Voting (Soft), XGBoost) across **15 cleaned clinical datasets** using identical 5-fold Stratified Cross-Validation splits (leak-free fold-local preprocessing) and holdout test partitions. When Dataset #16 or teammates' additional model families (`results/*_results.csv`) are added, re-running `statistical_analysis.py` automatically regenerates every table, statistical test, and figure below.

---

## 7.1 Overall Comparative Leaderboard

All evaluated models (Baseline Tree, Bagging, Classic & Modern Gradient Boosting, Soft Voting, and Stacking) were evaluated under identical 5-fold Stratified CV splits, balanced class weighting, and single-threaded CPU execution (`n_jobs=1` / `thread_count=1`) for fair accuracy and runtime benchmarking.

| Model | CV Macro-F1 (Mean±Std) | CV ROC-AUC (Mean±Std) | CV Bal. Acc | CV Accuracy | Avg Rank (F1) | Avg Rank (AUC) | Mean Train (ms) | Mean Infer (ms/1k) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.7155 ± 0.2521 | 0.8405 ± 0.1395 | 0.7207 | 0.7518 | 4.27 | 4.97 | 73.1 | 7.21 |
| Voting (Soft) | 0.7102 ± 0.2587 | 0.8500 ± 0.1315 | 0.7162 | 0.7520 | 4.30 | 2.27 | 180.5 | 130.55 |
| Stacking | 0.7124 ± 0.2621 | 0.8466 ± 0.1421 | 0.7264 | 0.7411 | 4.60 | 2.97 | 582.0 | 137.34 |
| Extra Trees | 0.7145 ± 0.2388 | 0.8421 ± 0.1377 | 0.7231 | 0.7494 | 4.97 | 4.17 | 87.3 | 106.69 |
| Random Forest | 0.7099 ± 0.2476 | 0.8362 ± 0.1423 | 0.7177 | 0.7414 | 5.17 | 5.93 | 119.4 | 103.55 |
| XGBoost | 0.7111 ± 0.2464 | 0.8336 ± 0.1428 | 0.7156 | 0.7517 | 5.77 | 6.73 | 40.6 | 10.65 |
| LightGBM | 0.7056 ± 0.2605 | 0.8341 ± 0.1416 | 0.7101 | 0.7504 | 5.97 | 6.57 | 31.1 | 22.46 |
| GBM | 0.7034 ± 0.2600 | 0.8307 ± 0.1491 | 0.7085 | 0.7421 | 6.53 | 7.23 | 199.6 | 12.41 |
| AdaBoost | 0.6926 ± 0.2368 | 0.8276 ± 0.1449 | 0.7053 | 0.7242 | 6.60 | 6.60 | 108.0 | 125.02 |
| Bagging | 0.7044 ± 0.2485 | 0.8337 ± 0.1383 | 0.7070 | 0.7493 | 7.10 | 7.63 | 240.7 | 182.50 |
| Decision Tree | 0.6655 ± 0.2563 | 0.7438 ± 0.1567 | 0.6746 | 0.6973 | 10.73 | 10.93 | 1.3 | 1.44 |

---

## 7.2 Per-Dataset Comparative Performance (5-Fold CV Macro-F1 / ROC-AUC)

Bold entries indicate the highest 5-Fold CV Macro-F1 per dataset.

| Dataset | AdaBoost (F1 / AUC) | Bagging (F1 / AUC) | CatBoost (F1 / AUC) | Decision Tree (F1 / AUC) | Extra Trees (F1 / AUC) | GBM (F1 / AUC) | LightGBM (F1 / AUC) | Random Forest (F1 / AUC) | Stacking (F1 / AUC) | Voting (Soft) (F1 / AUC) | XGBoost (F1 / AUC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BUPA Liver | 0.729 / 0.799 | 0.717 / 0.787 | **0.733** / 0.785 | 0.647 / 0.675 | 0.703 / 0.769 | 0.718 / 0.764 | 0.719 / 0.782 | 0.710 / 0.786 | 0.724 / 0.795 | 0.727 / 0.798 | 0.728 / 0.787 |
| CKD (Full) | 0.990 / 1.000 | 0.987 / 1.000 | 0.987 / 1.000 | 0.981 / 0.985 | 0.982 / 1.000 | 0.989 / 1.000 | 0.989 / 1.000 | 0.992 / 1.000 | **0.995** / 1.000 | **0.995** / 1.000 | 0.989 / 1.000 |
| CKD (Subset) | 0.984 / 1.000 | 0.981 / 0.998 | **0.992** / 1.000 | 0.973 / 0.980 | 0.989 / 1.000 | 0.989 / 0.999 | 0.989 / 1.000 | 0.989 / 1.000 | 0.987 / 1.000 | 0.989 / 1.000 | 0.987 / 1.000 |
| Dermatology | 0.769 / 0.974 | 0.971 / 0.998 | **0.982** / 0.999 | 0.955 / 0.984 | **0.982** / 1.000 | 0.974 / 0.999 | 0.974 / 0.999 | 0.976 / 1.000 | 0.979 / 1.000 | 0.974 / 1.000 | 0.967 / 0.999 |
| Diabetes (2019) | 0.777 / 0.877 | 0.750 / 0.864 | 0.769 / 0.866 | 0.724 / 0.749 | 0.764 / 0.860 | 0.767 / 0.878 | 0.740 / 0.857 | 0.777 / 0.876 | **0.784** / 0.876 | 0.772 / 0.878 | 0.759 / 0.860 |
| Diabetic Retinopathy | 0.664 / 0.741 | 0.681 / 0.752 | 0.706 / 0.779 | 0.622 / 0.650 | 0.686 / 0.764 | 0.703 / 0.781 | 0.707 / 0.775 | 0.680 / 0.759 | **0.728** / 0.811 | 0.713 / 0.793 | 0.707 / 0.777 |
| Early Diabetes Risk | 0.855 / 0.953 | 0.893 / 0.952 | **0.927** / 0.978 | 0.871 / 0.886 | 0.883 / 0.972 | 0.885 / 0.958 | 0.913 / 0.970 | 0.883 / 0.969 | 0.892 / 0.971 | 0.887 / 0.971 | 0.896 / 0.970 |
| Heart (Cleveland) | 0.298 / 0.710 | 0.306 / 0.760 | 0.301 / 0.767 | 0.271 / 0.588 | 0.308 / 0.772 | 0.279 / 0.731 | 0.292 / 0.736 | **0.335** / 0.744 | 0.266 / 0.767 | 0.294 / 0.765 | 0.299 / 0.746 |
| Heart (Hungarian) | 0.806 / 0.915 | 0.801 / 0.903 | 0.814 / 0.915 | 0.740 / 0.756 | 0.819 / 0.920 | 0.790 / 0.908 | 0.814 / 0.908 | 0.816 / 0.904 | **0.846** / 0.924 | 0.819 / 0.920 | 0.815 / 0.903 |
| Heart (Switzerland) | **0.288** / 0.519 | 0.216 / 0.517 | 0.244 / 0.524 | 0.187 / 0.503 | 0.272 / 0.512 | 0.206 / 0.504 | 0.195 / 0.528 | 0.227 / 0.516 | 0.180 / 0.508 | 0.196 / 0.549 | 0.246 / 0.529 |
| Heart (VA) | 0.240 / 0.598 | 0.296 / 0.653 | 0.284 / 0.653 | 0.236 / 0.543 | **0.333** / 0.682 | 0.251 / 0.601 | 0.267 / 0.632 | 0.277 / 0.637 | 0.305 / 0.641 | 0.271 / 0.680 | 0.303 / 0.613 |
| Heart Failure | 0.808 / 0.902 | 0.798 / 0.890 | 0.817 / 0.898 | 0.743 / 0.749 | 0.791 / 0.889 | 0.819 / 0.890 | 0.824 / 0.896 | 0.804 / 0.906 | 0.805 / 0.912 | 0.811 / 0.913 | **0.830** / 0.906 |
| ILPD Liver | 0.634 / 0.727 | 0.627 / 0.719 | 0.618 / 0.713 | 0.595 / 0.625 | 0.627 / 0.744 | 0.629 / 0.708 | 0.614 / 0.714 | **0.641** / 0.724 | 0.626 / 0.735 | 0.634 / 0.731 | 0.614 / 0.709 |
| Kidney Stone | 0.818 / 0.869 | 0.807 / 0.889 | 0.818 / 0.906 | 0.752 / 0.767 | **0.844** / 0.911 | 0.819 / 0.909 | 0.821 / 0.901 | 0.799 / 0.889 | 0.832 / 0.918 | 0.820 / 0.911 | 0.798 / 0.891 |
| Pima Diabetes | 0.730 / 0.832 | 0.736 / 0.825 | 0.741 / 0.826 | 0.684 / 0.718 | 0.736 / 0.837 | 0.735 / 0.831 | 0.725 / 0.814 | 0.741 / 0.832 | 0.740 / 0.840 | **0.752** / 0.840 | 0.727 / 0.814 |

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
| BUPA Liver | 115.1 | 196.5 | 31.6 | 1.1 | 98.5 | 56.3 | 13.2 | 131.8 | 598.9 | 180.5 | 15.9 | 132.78 | 164.31 | 4.88 | 1.25 | 100.83 | 5.13 | 13.74 | 99.91 | 103.42 | 113.53 | 6.56 |
| CKD (Full) | 83.8 | 201.9 | 125.6 | 0.9 | 74.2 | 66.5 | 19.1 | 98.4 | 471.9 | 131.8 | 16.0 | 58.86 | 113.49 | 5.84 | 0.96 | 62.20 | 3.69 | 13.92 | 60.92 | 82.91 | 93.53 | 5.50 |
| CKD (Subset) | 146.2 | 187.8 | 44.0 | 0.8 | 71.9 | 43.6 | 14.7 | 95.5 | 511.6 | 151.2 | 51.7 | 114.95 | 109.74 | 4.42 | 0.88 | 62.62 | 3.09 | 11.14 | 60.93 | 81.44 | 78.14 | 5.53 |
| Dermatology | 104.2 | 207.9 | 73.2 | 1.1 | 104.4 | 390.4 | 76.6 | 117.1 | 697.5 | 194.2 | 44.4 | 66.35 | 126.10 | 7.39 | 1.16 | 76.26 | 14.56 | 38.76 | 89.75 | 138.32 | 107.56 | 10.25 |
| Diabetes (2019) | 63.5 | 194.1 | 71.7 | 0.9 | 79.5 | 38.8 | 14.5 | 94.9 | 550.7 | 163.5 | 15.8 | 73.13 | 142.65 | 9.94 | 1.13 | 79.48 | 3.79 | 12.33 | 80.55 | 103.27 | 107.50 | 7.48 |
| Diabetic Retinopathy | 334.4 | 611.3 | 161.7 | 4.7 | 104.4 | 274.3 | 48.6 | 218.6 | 752.8 | 244.7 | 97.2 | 42.35 | 48.54 | 1.87 | 0.47 | 29.27 | 2.70 | 7.75 | 29.98 | 36.12 | 35.66 | 4.31 |
| Early Diabetes Risk | 67.8 | 178.4 | 93.4 | 0.9 | 77.7 | 70.7 | 13.8 | 91.0 | 526.5 | 148.2 | 11.8 | 93.40 | 190.32 | 9.36 | 1.61 | 103.13 | 9.24 | 18.05 | 115.74 | 127.61 | 128.05 | 7.42 |
| Heart (Cleveland) | 106.7 | 226.3 | 70.7 | 1.0 | 85.3 | 1119.3 | 73.1 | 124.9 | 696.4 | 195.2 | 108.6 | 78.05 | 195.32 | 6.54 | 1.30 | 89.23 | 33.08 | 43.99 | 116.21 | 134.21 | 132.73 | 16.54 |
| Heart (Hungarian) | 69.3 | 202.8 | 49.0 | 0.9 | 95.0 | 43.3 | 15.1 | 123.1 | 515.5 | 158.8 | 39.1 | 77.24 | 199.55 | 6.73 | 1.19 | 86.50 | 4.33 | 16.01 | 117.18 | 146.98 | 113.94 | 9.03 |
| Heart (Switzerland) | 117.3 | 213.6 | 66.9 | 0.8 | 75.3 | 487.0 | 51.5 | 123.1 | 572.2 | 197.9 | 48.1 | 364.02 | 453.19 | 10.74 | 3.36 | 195.74 | 58.04 | 57.55 | 202.65 | 279.82 | 292.28 | 26.54 |
| Heart (VA) | 64.2 | 206.3 | 107.6 | 1.1 | 79.0 | 155.0 | 65.1 | 106.0 | 688.3 | 205.5 | 77.6 | 118.07 | 225.06 | 9.90 | 2.07 | 134.68 | 21.80 | 48.37 | 133.35 | 232.44 | 187.73 | 23.77 |
| Heart Failure | 57.7 | 232.1 | 44.8 | 1.0 | 99.5 | 39.1 | 15.0 | 103.2 | 498.8 | 163.7 | 17.2 | 75.78 | 149.96 | 5.71 | 1.28 | 111.09 | 4.38 | 13.77 | 85.61 | 146.79 | 113.64 | 6.91 |
| ILPD Liver | 99.2 | 308.9 | 61.4 | 1.5 | 103.4 | 81.4 | 18.6 | 149.2 | 564.7 | 168.5 | 25.3 | 42.01 | 93.86 | 5.58 | 0.69 | 65.50 | 2.99 | 9.70 | 65.42 | 63.44 | 63.47 | 4.89 |
| Kidney Stone | 108.7 | 157.4 | 30.8 | 0.6 | 76.3 | 67.5 | 7.9 | 84.4 | 477.8 | 174.5 | 10.1 | 503.12 | 462.15 | 16.73 | 3.76 | 362.39 | 17.00 | 23.05 | 254.70 | 333.51 | 339.38 | 19.41 |
| Pima Diabetes | 81.7 | 285.4 | 63.6 | 1.6 | 84.4 | 61.5 | 20.2 | 130.2 | 606.5 | 229.7 | 29.6 | 35.20 | 63.31 | 2.52 | 0.52 | 41.47 | 2.28 | 8.81 | 40.31 | 49.88 | 51.17 | 5.65 |

![Execution Time Comparison](results/figures/execution_time_comparison.png)

---

## 7.5 Non-Parametric Statistical Rank Analysis (Friedman & Nemenyi Tests)

Following Demšar (2006), we evaluate statistical significance across the $N = 15$ benchmark datasets using the tie-corrected **Friedman $\chi^2_F$ test**, the less conservative **Iman–Davenport $F_F$ correction**, and the **Nemenyi post-hoc test** ($\alpha = 0.05$, Critical Difference $\text{CD} = q_{0.05} \sqrt{\frac{k(k+1)}{6N}}$).

| Metric | Friedman χ² | Friedman p | Iman–Davenport F_F | Iman–Davenport p | Nemenyi CD (α=0.05) | Significant? |
| --- | --- | --- | --- | --- | --- | --- |
| 5-Fold CV Macro-F1 | 46.453 | 0.0000 | 6.281 | 0.0000 | 3.898 | Yes (p < 0.05) |
| 5-Fold CV ROC-AUC (OvR) | 79.241 | 0.0000 | 15.678 | 0.0000 | 3.898 | Yes (p < 0.05) |
| 5-Fold CV Balanced Accuracy | 56.296 | 0.0000 | 8.411 | 0.0000 | 3.898 | Yes (p < 0.05) |
| 5-Fold CV Accuracy | 46.555 | 0.0000 | 6.301 | 0.0000 | 3.898 | Yes (p < 0.05) |
| Training Time (Lower = Better) | 128.473 | 0.0000 | 83.551 | 0.0000 | 3.898 | Yes (p < 0.05) |

### Pairwise Nemenyi Post-Hoc $p$-Values — 5-Fold CV Macro-F1

| Model | CatBoost | Voting (Soft) | Stacking | Extra Trees | Random Forest | XGBoost | LightGBM | GBM | AdaBoost | Bagging | Decision Tree |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 1.0 | 1.0 | 1.0 | 1.0 | 0.9997 | 0.9781 | 0.9479 | 0.7361 | 0.6997 | 0.4066 | 0.0 |
| Voting (Soft) | 1.0 | 1.0 | 1.0 | 1.0 | 0.9998 | 0.9814 | 0.9543 | 0.7536 | 0.7181 | 0.4254 | 0.0 |
| Stacking | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9969 | 0.9891 | 0.8843 | 0.8599 | 0.6031 | 0.0 |
| Extra Trees | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9999 | 0.9992 | 0.9701 | 0.9601 | 0.8029 | 0.0001 |
| Random Forest | 0.9997 | 0.9998 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9999 | 0.9891 | 0.9844 | 0.8843 | 0.0002 |
| XGBoost | 0.9781 | 0.9814 | 0.9969 | 0.9999 | 1.0 | 1.0 | 1.0 | 0.9999 | 0.9998 | 0.991 | 0.002 |
| LightGBM | 0.9479 | 0.9543 | 0.9891 | 0.9992 | 0.9999 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9976 | 0.004 |
| GBM | 0.7361 | 0.7536 | 0.8843 | 0.9701 | 0.9891 | 0.9999 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0224 |
| AdaBoost | 0.6997 | 0.7181 | 0.8599 | 0.9601 | 0.9844 | 0.9998 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0269 |
| Bagging | 0.4066 | 0.4254 | 0.6031 | 0.8029 | 0.8843 | 0.991 | 0.9976 | 1.0 | 1.0 | 1.0 | 0.0941 |
| Decision Tree | 0.0 | 0.0 | 0.0 | 0.0001 | 0.0002 | 0.002 | 0.004 | 0.0224 | 0.0269 | 0.0941 | 1.0 |

### Pairwise Nemenyi Post-Hoc $p$-Values — Training Execution Time

| Model | Decision Tree | LightGBM | XGBoost | CatBoost | Extra Trees | AdaBoost | GBM | Random Forest | Voting (Soft) | Bagging | Stacking |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | 1.0 | 0.9814 | 0.8029 | 0.0457 | 0.0029 | 0.0023 | 0.0018 | 0.0 | 0.0 | 0.0 | 0.0 |
| LightGBM | 0.9814 | 1.0 | 1.0 | 0.6229 | 0.155 | 0.1352 | 0.1173 | 0.0036 | 0.0 | 0.0 | 0.0 |
| XGBoost | 0.8029 | 1.0 | 1.0 | 0.9247 | 0.4639 | 0.4254 | 0.3881 | 0.0269 | 0.0002 | 0.0 | 0.0 |
| CatBoost | 0.0457 | 0.6229 | 0.9247 | 1.0 | 0.9995 | 0.9992 | 0.9986 | 0.6997 | 0.0637 | 0.0036 | 0.0 |
| Extra Trees | 0.0029 | 0.155 | 0.4639 | 0.9995 | 1.0 | 1.0 | 1.0 | 0.9869 | 0.3881 | 0.0541 | 0.0014 |
| AdaBoost | 0.0023 | 0.1352 | 0.4254 | 0.9992 | 1.0 | 1.0 | 1.0 | 0.991 | 0.4254 | 0.0637 | 0.0018 |
| GBM | 0.0018 | 0.1173 | 0.3881 | 0.9986 | 1.0 | 1.0 | 1.0 | 0.994 | 0.4639 | 0.0747 | 0.0023 |
| Random Forest | 0.0 | 0.0036 | 0.0269 | 0.6997 | 0.9869 | 0.991 | 0.994 | 1.0 | 0.9814 | 0.6229 | 0.0872 |
| Voting (Soft) | 0.0 | 0.0 | 0.0002 | 0.0637 | 0.3881 | 0.4254 | 0.4639 | 0.9814 | 1.0 | 0.9992 | 0.7706 |
| Bagging | 0.0 | 0.0 | 0.0 | 0.0036 | 0.0541 | 0.0637 | 0.0747 | 0.6229 | 0.9992 | 1.0 | 0.9961 |
| Stacking | 0.0 | 0.0 | 0.0 | 0.0 | 0.0014 | 0.0018 | 0.0023 | 0.0872 | 0.7706 | 0.9961 | 1.0 |

### Demšar Critical Difference (CD) Rank Diagrams

Models connected by a thick horizontal clique bar show no statistically significant difference at $\alpha = 0.05$.

![Critical Difference Diagrams](results/figures/critical_difference_diagram.png)

---

## 7.6 Plug-and-Play Team Integration Guide

To merge teammates' models (e.g., Logistic Regression, SVM, Random Forest, KNN, MLP) into Section 7:
1. Save a CSV in `results/<family>_results.csv` matching the columns of `results/boosting_results.csv` (minimum required: `dataset_key`, `dataset`, `model`, `cv_accuracy_mean`, `cv_balanced_acc_mean`, `cv_macro_f1_mean`, `cv_roc_auc_mean`, `holdout_train_time_ms`, `infer_ms_per_1k_samples`, `n_samples`).
2. Optionally save holdout predictions in `results/<family>_predictions.json` with the same structure as `results/boosting_predictions.json` to include them in the ROC and Confusion Matrix plots.
3. Re-run `.venv/bin/python statistical_analysis.py` to regenerate all tables, Friedman/Nemenyi tests across all models, CD diagrams, and this report automatically.
