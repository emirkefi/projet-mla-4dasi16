# Section 4: Methodology & Section 5: Implementation

## 4. Methodology

### 4.1 Bias–Variance Decomposition & Ensemble Rationale

For any supervised classifier $\hat{f}(x)$ trained on a finite clinical sample $\mathcal{D}$, expected generalization error decomposes into irreducible noise, squared bias, and estimation variance:

$$\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \sigma_\varepsilon^2 + \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{Bias}^2} + \underbrace{\text{Var}\big(\hat{f}(x)\big)}_{\text{Variance}}$$

Each ensemble family in our benchmark targets a distinct term in this decomposition:

1. **Variance Reduction — Bagging, Random Forest & Extra Trees (Student 3):**
   - **Bootstrap Aggregating (Bagging)** draws $B$ bootstrap resamples $\mathcal{D}_1, \dots, \mathcal{D}_B$ with replacement and averages tree predictions:
     $$\hat{f}_{\text{bag}}(x) = \frac{1}{B} \sum_{b=1}^{B} \hat{f}_b(x)$$
     If base trees have variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance shrinks to $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$.
   - **Random Forest** further reduces $\rho$ by restricting each split to a random subset of $m \approx \sqrt{p}$ features.
   - **Extra Trees (Extremely Randomized Trees)** draws split thresholds randomly rather than optimizing them greedily, trading a slight increase in bias for even lower variance and faster training on small noisy cohorts.

2. **Bias Reduction — Classic & Modern Gradient Boosting (Students 4 & 5):**
   - **AdaBoost** iteratively reweights misclassified patients so successive weak decision stumps focus on hard boundary cases.
   - **Gradient Boosting (GBM)** builds an additive model $F_m(x) = F_{m-1}(x) + \nu\,h_m(x)$ where each tree $h_m$ fits the negative gradient of the log-loss with learning rate $\nu \in (0, 1]$.
   - **XGBoost, LightGBM, and CatBoost** extend GBM with second-order Taylor approximations (Newton steps), $L_1/L_2$ leaf regularization, histogram-based split finding (LightGBM), and symmetric/oblivious trees with ordered boosting (CatBoost) that strongly resist overfitting on small clinical tabular datasets.

3. **Heterogeneous Combination — Soft Voting & Stacking (Student 2):**
   - **Soft Voting** computes a weighted average of predicted class probabilities across five diverse base learners (Logistic Regression, Random Forest, Extra Trees, XGBoost, LightGBM):
     $$\hat{p}_{\text{vote}}(y = c \mid x) = \frac{\sum_{k=1}^{K} w_k \, \hat{p}_k(y = c \mid x)}{\sum_{k=1}^{K} w_k}$$
   - **Stacking** fits a regularized Level-1 meta-learner (`LogisticRegression`, tuned via `GridSearchCV`) on **out-of-fold** Level-0 probability predictions, learning dataset-specific weights that correct systematic base-learner biases without leaking training labels.

### 4.2 Leak-Free Preprocessing & Class-Imbalance Strategy

- **Pre-split hygiene:** Row identifiers (`id`, `Unnamed: 0`) and exact duplicate records are removed *before* any stratified split.
- **Fold-local fitting:** Inside every Stratified $k$-Fold split, `clone(unfitted_preprocessor)` is fit strictly on the training fold and applied to the validation fold:
  - Numeric features: `SimpleImputer(strategy="median")` + `StandardScaler` (and model-based `IterativeImputer(BayesianRidge)` + `RandomForestClassifier` categorical imputation + `IsolationForest` cleaning on the holdout pipeline).
  - Categorical features: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
- **Class imbalance handling:** Because clinical datasets exhibit imbalance ratios up to $12.62:1$ (Cleveland Heart Disease), all models apply inverse-frequency balancing—either `class_weight="balanced"` (Decision Tree, Bagging, RF, Extra Trees, LightGBM, Logistic Regression), `auto_class_weights="Balanced"` (CatBoost), or `compute_sample_weight("balanced", y_train)` (AdaBoost, GBM, XGBoost).

---

## 5. Implementation

### 5.1 End-to-End Pipeline Architecture

```mermaid
flowchart TD
    A["Raw Clinical Archives (.zip, .csv, .data, .arff, .xlsx)"] --> B["UniversalDatasetPipeline (pipeline.py)"]
    B --> C["Schema Normalization, ID Drop & Pre-Split Deduplication"]
    C --> D1["Stratified 5-Fold CV (Leak-Free Fold-Local ColumnTransformer)"]
    C --> D2["Stratified 80/20 Holdout Split (MICE/RF Imputation + IsolationForest)"]

    D1 --> E1["Student 3: bagging_models.py\n(Decision Tree, Bagging, RF, Extra Trees)"]
    D1 --> E2["Student 4: classic_boosting_models.py\n(AdaBoost, GBM + GridSearchCV)"]
    D1 --> E3["Student 5: boosting_models.py\n(XGBoost, LightGBM, CatBoost)"]
    D1 --> E4["Student 2: stacking_voting_models.py\n(Soft Voting, Stacking + GridSearchCV)"]

    D2 --> E1
    D2 --> E2
    D2 --> E3
    D2 --> E4

    E1 --> F["Unified Artifacts\nresults/*_results.csv & *_predictions.json"]
    E2 --> F
    E3 --> F
    E4 --> F

    F --> G["Students 5 & 6: statistical_analysis.py\n(Friedman, Iman-Davenport, Nemenyi CD, ROC, CM, Latency)"]
    G --> H["Final Deliverables\nsection_7_results_and_analysis.md, figures/*.png, FINAL_REPORT.md"]
```

### 5.2 Modular Codebase Structure

| Module | Owner Role | Responsibility | Standardized Outputs |
|---|---|---|---|
| [`pipeline.py`](file:///home/umbra/Projects/AML/pipeline.py) | Student 1 | Format-agnostic ingestion, deduplication, leak-free preprocessing & holdout splits | `cleaned_datasets/`, `dataset_summary.csv` |
| [`bagging_models.py`](file:///home/umbra/Projects/AML/bagging_models.py) | Student 3 | Decision Tree, Bagging, Random Forest, Extra Trees benchmark | `results/bagging_results.csv`, `bagging_predictions.json` |
| [`classic_boosting_models.py`](file:///home/umbra/Projects/AML/classic_boosting_models.py) | Student 4 | Tuned AdaBoost & GBM with balanced sample weighting | `results/classic_boosting_results.csv`, `classic_boosting_best_params.csv` |
| [`boosting_models.py`](file:///home/umbra/Projects/AML/boosting_models.py) | Student 5 | XGBoost, LightGBM, CatBoost with exact CPU timing | `results/boosting_results.csv`, `boosting_predictions.json` |
| [`stacking_voting_models.py`](file:///home/umbra/Projects/AML/stacking_voting_models.py) | Student 2 | GridSearchCV-tuned Soft Voting & Classical Stacking | `results/stacking_voting_results.csv`, `stacking_voting_best_params.csv` |
| [`statistical_analysis.py`](file:///home/umbra/Projects/AML/statistical_analysis.py) | Students 5 & 6 | Plug-and-play merge, Friedman/Nemenyi tests, CD diagrams, ROC/CM/Timing plots | `results/figures/*.png`, `section_7_results_and_analysis.md` |

### 5.3 Reproducibility & Execution Controls

- **Determinism:** Global `random_state=42` across splits, subsampling, tree construction, and inner CV.
- **Fair Runtime Benchmarking:** Every estimator executes single-threaded (`n_jobs=1` / `thread_count=1`) and wall-clock fit/inference times are measured via `time.perf_counter()`, normalized to `ms / 1,000 samples` for inference latency.
- **Software Stack:** Python 3, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `scipy`, `pandas`, `numpy`, and `matplotlib` (headless `Agg` backend).
