# Section 6: Experimental Protocol

## 6.1 Validation & Splitting Strategy

To guarantee fair, leak-free comparison across all 11 classifiers and 15 clinical datasets, every model module executes two synchronized evaluation tracks:

1. **Primary Evaluation — Leak-Free Stratified $k$-Fold Cross-Validation ($k = 5$):**
   - Uses `StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=42)` on the deduplicated raw table (`X_raw`, `y_raw`).
   - `actual_splits = max(2, min(5, min_class_count))` automatically adapts to extreme minority classes (e.g., Switzerland Heart Disease class `4` has 5 samples, so $k = 5$ leaves exactly 1 minority sample per validation fold).
   - Inside every fold, a fresh `clone(unfitted_preprocessor)` is fit strictly on the training indices and transforms the validation indices. All 11 models receive **identical** fold matrices.
2. **Holdout Evaluation — Stratified 80/20 Split:**
   - Uses the model-cleaned 80/20 stratified holdout split produced by `UniversalDatasetPipeline` (`IterativeImputer(BayesianRidge)` for numerics, `RandomForestClassifier` for categoricals, and `IsolationForest(contamination=0.05)` outlier cleaning fit strictly on the training split).
   - Generates exact out-of-sample **Confusion Matrices**, **ROC Curves** (binary and Macro-OvR), and single-threaded CPU **training/inference latency**.

## 6.2 Class Imbalance Handling

Across the 15 datasets, imbalance ratios span from `1.00:1` (Kidney Stone) to `12.62:1` (Cleveland Heart Disease). Rather than applying SMOTE globally (which can distort discrete clinical indicators and categorical one-hot encodings on tiny cohorts), we enforce exact inverse-frequency weighting during training:
- `class_weight="balanced"` for Decision Tree, Bagging base trees, Random Forest, Extra Trees, LightGBM, and Logistic Regression meta-learners.
- `auto_class_weights="Balanced"` for CatBoost.
- `compute_sample_weight("balanced", y_train)` passed to `.fit(..., sample_weight=...)` for AdaBoost, GBM, and XGBoost (supporting both binary and multi-class tasks seamlessly).

## 6.3 Model Configurations & Hyperparameter Grids

| Family | Model | Core Configuration / Search Grid | Tuning Strategy |
|---|---|---|---|
| **Baseline** | Decision Tree | `max_depth=10`, `min_samples_leaf=2`, `class_weight="balanced"` | Fixed matched baseline |
| **Bagging** | Bagging | `n_estimators=200`, `max_samples=0.8`, base `DecisionTree(max_depth=10, class_weight="balanced")` | Fixed matched capacity |
| **Bagging** | Random Forest | `n_estimators=200`, `max_depth=10`, `min_samples_leaf=2`, `class_weight="balanced"` | Fixed matched capacity |
| **Bagging** | Extra Trees | `n_estimators=200`, `max_depth=10`, `min_samples_leaf=2`, `class_weight="balanced"` | Fixed matched capacity |
| **Classic Boosting** | AdaBoost | `n_estimators ∈ {50, 100, 200}`, `learning_rate ∈ {0.1, 0.5, 1.0}`, `estimator__max_depth ∈ {1, 2}` | Inner `GridSearchCV` (`f1_macro`) |
| **Classic Boosting** | GBM | `n_estimators ∈ {100, 200}`, `learning_rate ∈ {0.05, 0.1}`, `max_depth ∈ {3, 5}`, `subsample=0.8` | Inner `GridSearchCV` (`f1_macro`) |
| **Advanced Boosting** | XGBoost | `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8` | Matched capacity + balanced sample weights |
| **Advanced Boosting** | LightGBM | `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05`, `min_child_samples=5` | Matched capacity + `class_weight="balanced"` |
| **Advanced Boosting** | CatBoost | `iterations=200`, `depth=5`, `learning_rate=0.05`, `auto_class_weights="Balanced"` | Matched capacity |
| **Voting** | Voting (Soft) | 5 heterogeneous base learners (LR, RF, ET, XGB, LGBM); `weights ∈ {[1,1,1,1,1], [1,2,2,2,2], [1,1,1,2,2]}` | Inner `GridSearchCV` (`f1_macro`) |
| **Stacking** | Stacking | Same 5 base learners + `LogisticRegression(class_weight="balanced")` meta-learner; `C ∈ {0.1, 1.0, 5.0}`, adaptive inner `StratifiedKFold` | Inner `GridSearchCV` (`f1_macro`) |

## 6.4 Evaluation Metrics & Statistical Testing Protocol

- **Classification Metrics:** 5-fold CV mean $\pm$ std for **Macro-F1** (primary metric under class imbalance), **ROC-AUC** (binary or Macro One-vs-Rest), **Balanced Accuracy**, and **Accuracy**.
- **Efficiency Metrics:** Single-threaded CPU wall-clock training time (`ms`) and normalized inference latency (`ms / 1,000 samples`).
- **Statistical Significance:** Demšar (2006) tie-corrected **Friedman $\chi^2_F$ test**, **Iman–Davenport $F_F$ correction**, and **Nemenyi post-hoc test** ($\alpha = 0.05$) visualized via Critical Difference (CD) diagrams.
