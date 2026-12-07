### What the tables show

16 cohort(s) × 15 ensemble variant(s), 5-fold stratified CV, preprocessing refitted inside every fold.

- **F1**: the variant that wins the most datasets is **Extra Trees** (4/16 datasets); highest mean is Multi-Level Stacking (0.726), lowest is Decision Tree (0.640).
- **Recall**: the variant that wins the most datasets is **Extra Trees** (4/16 datasets); highest mean is Multi-Level Stacking (0.756), lowest is Dagging (0.615).
- **Accuracy**: the variant that wins the most datasets is **Extra Trees** (6/16 datasets); highest mean is Multi-Level Stacking (0.774), lowest is Decision Tree (0.710).

**Family level.** Bagging: 6 dataset(s) won, Boosting: 5 dataset(s) won, Stacking: 5 dataset(s) won.

**This reproduces the reference paper's main finding.** Although bagging wins a few more datasets outright (ties are frequent at this sample size), stacking delivers the highest *average* F1 across the 16 cohorts — its meta-learner absorbs the complementary errors of its base learners instead of averaging them (Stacking 0.707, Boosting 0.684, Bagging 0.671).

**Per-dataset winner (F1):**
- `Indian Liver Patient Dataset (ILPD)` → **Classical Stacking** (F1 = 0.577; spread across variants 0.283)
- `bupa` → **LogitBoost** (F1 = 0.784; spread across variants 0.205)
- `covid-liver` → **Random Forest** (F1 = 0.997; spread across variants 0.054)
- `dermatology` → **CatBoost** (F1 = 0.985; spread across variants 0.419)
- `diabetes` → **Random Forest** (F1 = 0.674; spread across variants 0.116)
- `diabetes_data_upload` → **Multi-Level Stacking** (F1 = 0.948; spread across variants 0.086)
- `diabetes_dataset__2019` → **Classical Stacking** (F1 = 0.697; spread across variants 0.173)
- `heart_failure_clinical_records_dataset` → **LightGBM** (F1 = 0.742; spread across variants 0.206)
- `kidney-stone-dataset` → **Extra Trees** (F1 = 0.850; spread across variants 0.199)
- `kidney_disease` → **Extra Trees** (F1 = 1.000; spread across variants 0.051)
- `messidor_features` → **XGBoost** (F1 = 0.713; spread across variants 0.197)
- `new_model` → **Random Subspace** (F1 = 0.996; spread across variants 0.031)
- `processed.cleveland` → **Classical Stacking** (F1 = 0.337; spread across variants 0.139)
- `processed.hungarian` → **Two-Level Stacking** (F1 = 0.804; spread across variants 0.132)
- `processed.switzerland` → **LogitBoost** (F1 = 0.263; spread across variants 0.086)
- `processed.va` → **Extra Trees** (F1 = 0.322; spread across variants 0.180)

**Clinical caution.** On `Indian Liver Patient Dataset (ILPD)` the accuracy–recall gap reaches 0.47, i.e. a high-accuracy model is missing a large share of true patients. Accuracy alone would rank that model as the best one; recall and AUPRC expose it. This is why the ensemble comparison is judged on F1/recall, not accuracy.