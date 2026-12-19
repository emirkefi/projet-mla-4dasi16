# Section 1: Introduction & Section 2: Literature Review

## 1. Introduction

### 1.1 Clinical Problem Statement

Early and accurate diagnosis of chronic and high-mortality diseases—including cardiovascular disease, diabetes mellitus, chronic kidney disease (CKD), liver pathology, and dermatological disorders—remains a central challenge in clinical decision support. Routine clinical tabular records (laboratory biomarkers, demographic profiles, and symptom questionnaires) are notoriously difficult for single predictive models: cohorts are often small ($N \approx 90\text{–}1{,}200$ patients), feature spaces combine heterogeneous numeric and categorical measurements, missingness can exceed $20\%$, and class distributions are frequently imbalanced (up to $12.62:1$ in multi-class severity grading).

Under these conditions, individual classifiers such as a standalone Decision Tree suffer from high variance (small perturbations in the training cohort cause large shifts in decision boundaries) or systematic bias when linear separability fails. **Ensemble learning** directly mitigates these failure modes by combining multiple base learners to reduce variance (**Bagging**), reduce bias (**Boosting**), or learn an optimal meta-combination across diverse model families (**Voting** and **Stacking**).

### 1.2 Motivation & Research Gap

Most clinical machine learning studies evaluate classifiers on a **single disease dataset**, making it difficult for practitioners to know whether an algorithm's apparent superiority reflects genuine inductive strength or dataset-specific luck. Furthermore, published clinical benchmarks frequently suffer from three methodological pitfalls that artificially inflate accuracy:
1. **Unremoved duplicate patient records** shared across training and test partitions (memorization leakage).
2. **Pre-split imputation and scaling** fitted on the entire dataset rather than strictly inside each training fold.
3. **Lack of non-parametric statistical significance testing** (e.g., Friedman and Nemenyi rank tests) when comparing multiple classifiers across multiple datasets.

### 1.3 Project Objectives

Inspired by the multi-dataset comparative protocol of **Mahajan et al. (2024)**, this project establishes a reproducible, leak-free benchmark across **15 ingested clinical tabular datasets** (with the 16th 6 GB image archive reserved as a drop-in slot outside Git) and **11 models spanning 5 families** (Baseline Tree, Bagging, Boosting, Voting, and Stacking):

1. **Automated, leak-free ingestion & preprocessing:** Process heterogeneous clinical formats (`.csv`, `.data`, `.arff`, `.zip`, `.xlsx`) with pre-split deduplication and fold-local imputation, encoding, and scaling.
2. **Cross-family ensemble benchmarking:** Systematically compare Baseline Decision Tree, Bagging, Random Forest, Extra Trees, AdaBoost, Gradient Boosting (GBM), XGBoost, LightGBM, CatBoost, Soft Voting, and Stacking under identical 5-fold Stratified Cross-Validation and holdout protocols.
3. **Clinically meaningful & efficiency-aware evaluation:** Report Macro-F1, ROC-AUC (OvR), Balanced Accuracy, and Accuracy alongside single-threaded CPU training and inference latency (`ms/1k samples`).
4. **Statistical rigor:** Apply Demšar's (2006) Friedman $\chi^2_F$, Iman–Davenport $F_F$, and Nemenyi post-hoc Critical Difference (CD) tests to distinguish genuine performance gains from random fold variation.

---

## 2. Literature Review

### 2.1 Reference Study Deep Dive: Mahajan et al. (2024)

The primary reference for this benchmark is:
> Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* **Health and Technology, 14**, 597–613. https://doi.org/10.1007/s12553-024-00835-w

Mahajan et al. (2024) evaluated **15 ensemble variants** across **16 public UCI/Kaggle clinical datasets** covering five diagnostic domains (cardiovascular, liver, diabetes, renal, and skin diseases) using six evaluation metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC, and AUPRC) and an aggregated **Relative Performance Index (RPI)**. Their key findings were:
- **Stacking dominance:** Stacking variants (particularly multi-level and classical stacking combining diverse base families) achieved the highest aggregate RPI and most frequent top-1 counts across datasets.
- **Boosting vs. Bagging:** Modern gradient boosting methods (XGBoost, LightGBM, CatBoost) and Random Forest / Extra Trees consistently outperformed single decision trees, whereas LogitBoost and unregularized Classical Boosting lagged behind on noisy or imbalanced cohorts.
- **No universal single winner:** Consistent with the *No Free Lunch* theorem, no single ensemble dominated every dataset; performance depended strongly on sample size, feature dimensionality, and class imbalance.

### 2.2 Theoretical Foundations of Ensemble Families

| Ensemble Family | Core Mechanism | Primary Error Target | Representative Models | Key Literature |
|---|---|---|---|---|
| **Bagging** | Parallel training on bootstrap resamples (+ random feature subsets) with majority/probability averaging | **Variance reduction** | Bagging, Random Forest, Extra Trees | Breiman (1996, 2001); Geurts et al. (2006) |
| **Classic Boosting** | Sequential stage-wise fitting of weak learners to misclassified samples or negative gradients | **Bias reduction** | AdaBoost, Gradient Boosting (GBM) | Freund & Schapire (1997); Friedman (2001) |
| **Modern Gradient Boosting** | Regularized second-order Newton boosting with histogram binning, leaf-wise growth, or oblivious trees | **Bias + regularization + speed** | XGBoost, LightGBM, CatBoost | Chen & Guestrin (2016); Ke et al. (2017); Prokhorenkova et al. (2018) |
| **Voting (Soft)** | Weighted average of calibrated class probabilities across heterogeneous base families | **Variance + model-diversity smoothing** | Soft Voting (LR + RF + ET + XGB + LGBM) | Kuncheva (2014) |
| **Stacking** | Out-of-fold base-learner predictions fed into a regularized Level-1 meta-learner | **Bias–variance & error correction** | Classical Stacking (meta: Logistic Regression) | Wolpert (1992) |

### 2.3 Methodological Synthesis & Benchmarking Best Practices

Recent reviews of tabular machine learning and clinical AI (Grinsztajn et al., 2022; Demšar, 2006) highlight three principles directly incorporated into our study:
1. **Tree ensembles remain state-of-the-art on small-to-medium tabular data:** On cohorts with $N < 10{,}000$ and heterogeneous clinical features, gradient-boosted decision trees and randomized forests reliably match or outperform deep neural networks while requiring minimal tuning.
2. **Leak-free evaluation changes absolute scores:** As documented in our Section 3 audit, `diabetes_dataset__2019.csv` contains 66.4% exact duplicates and `diabetes_data_upload.csv` contains 51.7% exact duplicates. Removing duplicates before splitting yields lower—but far more realistic—generalization scores than naive pipelines that leak duplicate rows across train and test sets.
3. **Rank-based non-parametric testing is mandatory across heterogeneous datasets:** Averaging raw accuracy across datasets with wildly different baseline difficulties (e.g., 99% on CKD vs. 30% Macro-F1 on 5-class Switzerland Heart Disease) violates parametric ANOVA assumptions. Following Demšar (2006), we use the **Friedman test**, **Iman–Davenport $F_F$ correction**, and **Nemenyi Critical Difference (CD) diagram**.

### 2.4 References

1. Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets. *Health and Technology*, 14, 597–613. https://doi.org/10.1007/s12553-024-00835-w
2. Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24(2), 123–140.
3. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
4. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42.
5. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 119–139.
6. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
7. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
8. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 30.
9. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS*, 31.
10. Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241–259.
11. Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30.
12. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS*, 35.
13. Kuncheva, L. I. (2014). *Combining Pattern Classifiers: Methods and Algorithms* (2nd ed.). Wiley.
