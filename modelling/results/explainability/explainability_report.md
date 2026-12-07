### Reading of the explainability figures

Permutation importance is measured on the **hold-out test split**: a column is shuffled and the drop in weighted F1 is recorded. It therefore describes what generalises, not what was memorised during training.

**Markers the ensembles rely on most (mean over datasets):**

1. `Sg` — 0.2152
2. `calc` — 0.2142
3. `time` — 0.1769
4. `2` — 0.1546
5. `sg` — 0.1333
6. `al` — 0.1238
7. `htn_no` — 0.1182
8. `col_14` — 0.1137

**Clinical plausibility.** The top markers map onto recognised diagnostic axes: *glycaemia* (Glucose); *renal function* (Sg, sg, Hemo). This is the expected behaviour — an ensemble leaning on an artefact (a row index, a hospital identifier) would be a red flag.

**Per cohort, the strongest variant and the marker it leans on most:**
- `Indian Liver Patient Dataset (ILPD)` → Classical Stacking (F1 0.577), driven mainly by `col_4`
- `bupa` → LogitBoost (F1 0.784), driven mainly by `col_2`
- `covid-liver` → Random Forest (F1 0.997), driven mainly by `Prev_known_cirrhosis_n`
- `dermatology` → CatBoost (F1 0.985), driven mainly by `col_14`
- `diabetes` → Random Forest (F1 0.674), driven mainly by `Glucose`
- `diabetes_data_upload` → Multi-Level Stacking (F1 0.948), driven mainly by `Age`
- `diabetes_dataset__2019` → Classical Stacking (F1 0.697), driven mainly by `Age_less than 40`
- `heart_failure_clinical_records_dataset` → LightGBM (F1 0.742), driven mainly by `time`
- `kidney-stone-dataset` → Extra Trees (F1 0.850), driven mainly by `calc`
- `kidney_disease` → Extra Trees (F1 1.000), driven mainly by `sg`
- `messidor_features` → XGBoost (F1 0.713), driven mainly by `2`
- `new_model` → Random Subspace (F1 0.996), driven mainly by `Sg`
- `processed.cleveland` → Classical Stacking (F1 0.337), driven mainly by `col_11`
- `processed.hungarian` → Two-Level Stacking (F1 0.804), driven mainly by `col_10`
- `processed.switzerland` → LogitBoost (F1 0.263), driven mainly by `col_0`
- `processed.va` → Extra Trees (F1 0.322), driven mainly by `col_5`

**Where the explanation is limited.** (i) Permutation importance is computed on the *encoded* matrix, so a one-hot block can split one clinical variable across several columns; read the grouped names, not the individual indicators. (ii) SHAP values are additive on the model's output scale and do not imply causality. (iii) With 90–1 200 patients per cohort, a single patient can move a marker's mean importance; compare cohorts before drawing a population-level conclusion.