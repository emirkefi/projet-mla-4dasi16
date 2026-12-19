# Section 8: Conclusion, Critical Discussion & Future Work

## 8.1 Synthesis of Key Empirical Findings (16 Datasets × 11 Models)

Across **16 clinical tabular datasets** and **11 classifiers spanning 5 families** (176 benchmark evaluations under 5-fold Stratified Cross-Validation aligned with Mahajan et al., 2024), Demšar's (2006) Friedman and Iman–Davenport tests reject the null hypothesis of equal performance on **every metric** ($p < 0.0001$, Nemenyi $\text{CD} = 3.774$ at $\alpha = 0.05$):

1. **Stacking & Soft Voting Reproduce Mahajan et al. (2024)'s Headline Conclusion:**
   - **Stacking** achieves the **#1 overall Accuracy** (`86.50%`, avg rank `3.44`) and **#1 ROC-AUC rank** (`2.84`), confirming Mahajan et al.'s finding that heterogeneous stacking dominates multi-dataset disease prediction.
   - **Voting (Soft)** achieves the **#1 mean Macro-F1** (`0.8174 ± 0.1526`), **#1 mean ROC-AUC** (`0.8785 ± 0.1240`, rank `2.94`), **#1 Balanced Accuracy** (`0.8158`), and **#2 Accuracy** (`86.45%`).
2. **Close Alignment with Mahajan et al. (2024) Table 3 Accuracies:**
   - **CKD Full:** `100.0%` (Paper: `100%`) | **CKD Subset:** `99.5%` (Paper: `100%`)
   - **COVID-19 Liver:** `99.6%` (Paper: `100%`) | **Early Diabetes Risk:** `98.7%` (Paper: `99%`)
   - **Dermatology:** `98.6%` (Paper: `97%`) | **Diabetes 2019:** `96.4%` (Paper: `97%`)
   - **Heart (Switzerland):** `94.3%` | **Heart Failure:** `85.3%` | **Heart (Hungarian/Cleveland):** `84.0% / 83.8%`
   - **Pima Diabetes:** `77.6%` (Paper: `80%`) | **Diabetic Retinopathy:** `71.2%` (Paper: `72%`)
3. **Ensembles Statistically Outperform Single Learners:** The standalone **Decision Tree** baseline ranks last on every predictive metric (`81.88%` accuracy, rank `10.84`; `0.8060` ROC-AUC, rank `10.38`), and Nemenyi post-hoc testing confirms that Stacking, Soft Voting, Extra Trees, Random Forest, CatBoost, LightGBM, XGBoost, and GBM are statistically significantly superior.
4. **Accuracy–Latency Pareto Frontier:**
   - **LightGBM** (`27.3 ms` train, `86.03%` acc) and **XGBoost** (`33.4 ms` train, `9.41 ms/1k` infer) are the fastest full ensembles ($48\times\text{–}60\times$ faster to train than Stacking's `1627.9 ms`).
   - **CatBoost** (`86.22%` acc, `0.8155` F1, `8.51 ms/1k` infer) and **Extra Trees** (`86.14%` acc, #1 Macro-F1 rank `4.25`, `96.0 ms` train) offer the best single-model balance of accuracy and speed.

## 8.2 Practical Recommendation for Clinical Deployment

| Clinical Deployment Scenario | Recommended Model | Justification |
|---|---|---|
| **Maximum overall accuracy & ROC-AUC** | **Stacking** or **Voting (Soft)** | #1 Accuracy (`86.50%`) and #1 ROC-AUC (`0.8785` / rank `2.84`) via cross-family diversity. |
| **Best single-model Macro-F1 + real-time bedside latency** | **CatBoost** or **Extra Trees** | `86.22%` / `86.14%` accuracy, `0.8155` / `0.8121` F1, `8.51 ms/1k` inference (CatBoost). |
| **Resource-constrained / high-throughput retraining** | **LightGBM** or **XGBoost** | Fastest ensemble training (`27.3–33.4 ms`), `>85.5%` accuracy, low memory footprint. |

## 8.3 Limitations & Future Work

- **Dataset #16 (6 GB HAM10000 Image Archive):** Excluded from Git due to repository size limits; `UniversalDatasetPipeline` auto-ingests it locally without code changes.
- **Deduplication Sensitivity:** Preserving original Table 2 sample counts reproduces Mahajan et al.'s high accuracies on Diabetes 2019 (`96.4%`) and Early Diabetes (`98.7%`); removing exact duplicates pre-split (as in our leak-free audit) provides a stricter lower bound for real-world deployment.
- **Future Work:** Probability calibration (Brier score / reliability curves), cost-sensitive clinical thresholds, and integrating per-patient SHAP explainability with multimodal HAM10000 image embeddings.
