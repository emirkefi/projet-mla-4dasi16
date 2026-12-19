# Section 8: Conclusion, Critical Discussion & Future Work

## 8.1 Synthesis of Key Empirical Findings

Across **15 cleaned clinical tabular datasets** and **11 classifiers spanning 5 families** (165 benchmark evaluations under leak-free 5-fold Stratified Cross-Validation), Demšar's (2006) Friedman and Iman–Davenport tests reject the null hypothesis of equal performance on **every metric** ($p < 0.0001$):

1. **Ensembles decisively outperform single learners:** The standalone **Decision Tree** baseline ranks dead last on every predictive metric (Macro-F1 rank `10.73`, ROC-AUC rank `10.93`, mean Macro-F1 `0.6655`, mean ROC-AUC `0.7438`), and Nemenyi post-hoc testing ($\text{CD} = 3.898$, $\alpha = 0.05$) confirms that every ensemble except unregularized Bagging is **statistically significantly superior** to a single tree.
2. **Heterogeneous Voting & Stacking dominate probabilistic discrimination and balanced accuracy — confirming Mahajan et al. (2024):**
   - **Soft Voting** achieves the #1 overall **ROC-AUC** (`0.8500 ± 0.1315`, avg rank `2.27`) and #1 **Accuracy** (`0.7520`, avg rank `4.03`), statistically significantly outperforming LightGBM, AdaBoost, XGBoost, GBM, Bagging, and Decision Tree on ROC-AUC.
   - **Stacking** achieves the #1 **Balanced Accuracy** (`0.7264`, avg rank `3.40`) and #2 **ROC-AUC** (`0.8466`, avg rank `2.97`), confirming that combining linear, bagging, and boosting families via a regularized out-of-fold meta-learner delivers the strongest class-balanced discrimination.
3. **CatBoost & Extra Trees anchor the clinical Accuracy–Latency Pareto frontier:**
   - **CatBoost** achieves the #1 **Macro-F1** (`0.7155 ± 0.2521`, avg rank `4.27`) with **73.1 ms** mean training time and **7.21 ms/1k** inference latency — **$8\times$ faster to train** and **$19\times$ faster at inference** than Stacking (`582.0 ms` train, `137.34 ms/1k` infer).
   - **Extra Trees** (`0.7145` Macro-F1, `0.8421` ROC-AUC, `87.3 ms` train) proves remarkably resilient on small, noisy, and high-missingness cohorts (e.g., Heart VA and Switzerland).
   - **LightGBM** (`31.1 ms` train, rank `2.47`) and **XGBoost** (`40.6 ms` train, rank `3.13`) remain the fastest full ensembles, with Nemenyi post-hoc tests confirming they are statistically significantly faster to train than Stacking, Bagging, and Soft Voting.

## 8.2 Practical Recommendation for Clinical Deployment

| Clinical Deployment Scenario | Recommended Model | Justification |
|---|---|---|
| **Maximum screening sensitivity & ROC-AUC** (offline risk stratification) | **Voting (Soft)** or **Stacking** | Best ROC-AUC (`0.8500` / `0.8466`) and Balanced Accuracy (`0.7264`) via cross-family diversity. |
| **Best overall Macro-F1 + real-time bedside latency** | **CatBoost** | #1 Macro-F1 (`0.7155`), fast training (`73.1 ms`), ultra-low inference (`7.21 ms/1k`), oblivious trees resist small-sample overfitting. |
| **Resource-constrained / high-throughput retraining** | **LightGBM** or **XGBoost** | Fastest ensemble training (`31–41 ms`), strong accuracy (`0.750–0.752`), low memory footprint. |
| **Small, noisy, high-missingness cohorts** | **Extra Trees** | Strong variance reduction without greedy split overfitting (`0.7145` Macro-F1, `0.8421` AUC). |

## 8.3 Limitations & Threats to Validity

1. **Dataset #16 (6 GB HAM10000 Archive):** Excluded from Git transfer due to repository size limits; the codebase (`UniversalDatasetPipeline` + all model scripts + `statistical_analysis.py`) is plug-and-play ready to ingest it locally with zero code changes.
2. **Cohort Overlap (`archive_5` vs. `archive_6`):** `new_model.csv` is a pre-cleaned 13-feature subset of `kidney_disease.csv` (same 250 CKD / 150 non-CKD cohort), slightly upweighting renal data in aggregate means.
3. **Small Minority Classes in Multi-Class Heart Cohorts:** Switzerland Heart Disease has only 5 patients in severity grade `4`, limiting CV to $k = 5$ and causing high fold-to-fold Macro-F1 variance across all models.
4. **Domain-Encoded Missingness:** Pima Indians Diabetes retains zero-encoded biological missing values (`Glucose`, `Insulin`, `BMI`) as stored in the baseline protocol.

## 8.4 Future Work

- **Probability Calibration & Cost-Sensitive Thresholding:** Apply Platt scaling / isotonic calibration (evaluated via Brier score and reliability diagrams) and tune decision thresholds to clinical false-negative costs.
- **Model Explainability Integration:** Combine our unified statistical benchmark with per-patient SHAP waterfalls and Partial Dependence Plots (already prototyped on the `modelling` branch) to audit clinical feature plausibility.
- **Multimodal Extension for Dataset #16:** Integrate CNN/ViT image embeddings alongside tabular metadata when evaluating the 6 GB HAM10000 skin cancer archive locally.
