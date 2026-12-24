# Références des données et ressources

Article de référence de Mahajan et al. (2024), [Health and Technology](https://doi.org/10.1007/s12553-024-00835-w). Le PDF fourni est conservé dans `reference/`. Les identifiants ci-dessous suivent le comparatif.

| ID | Nom technique | Fichier local | Cible |
|---|---|---|---|
| D1 | Heart Comprehensive | `DATA/D1_UCI_Heart_Disease/heart_statlog_cleveland_hungary_final.csv` | `target` |
| D2 | Heart Attack | `DATA/D7_Heart_CSV/heart.csv` | `target` |
| D3 | Heart Disease Kaggle | `DATA/D7_Heart_CSV/heart_disease_1025.csv` | `target` |
| D4 | Heart Failure | `DATA/D9_Heart_Failure_Clinical_Records/heart_failure_clinical_records_dataset.csv` | `DEATH_EVENT` |
| D5 | BUPA selector benchmark | `DATA/D2_BUPA_Liver_Disorders/bupa.data` | `target` |
| D6 | Indian Liver Patient | `DATA/D14_Indian_Liver_Patient_ILPD/Indian Liver Patient Dataset (ILPD).csv` | `target` |
| D7 | COVID Liver Cancer | `DATA/D15_Covid_Liver/covid-liver.csv` | `Cancer` |
| D8 | Early Diabetes | `DATA/D5_Diabetes_Early_Stage_Upload/diabetes_data_upload.csv` | `class` |
| D9 | Pima Diabetes | `DATA/D4_Diabetes_Pima/diabetes.csv` | `Outcome` |
| D10 | Diabetes 2019 | `DATA/D6_Diabetes_2019/diabetes_dataset__2019.csv` | `Diabetic` |
| D11 | Diabetic Retinopathy | `DATA/D12_Messidor_Diabetic_Retinopathy/messidor_features.arff` | `Class` |
| D12 | Chronic Kidney Disease | `DATA/D11_Kidney_Disease_CKD/kidney_disease.csv` | `classification` |
| D13 | CKD Kaggle | `DATA/D13_New_Model/new_model.csv` | `Class` |
| D14 | Kidney Stone | `DATA/D10_Kidney_Stone/kidney-stone-dataset.csv` | `target` |
| D15 | HAM10000 Metadata | `DATA/D16_Skin_Cancer/HAM10000_metadata.csv` | `dx` |
| D16 | Dermatology | `DATA/D3_Dermatology/dermatology.data` | `target` |

## Sources et documentation

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/) et [Kaggle](https://www.kaggle.com/datasets) sont les dépôts cités par l’article.
- [UCI Liver Disorders](https://archive.ics.uci.edu/dataset/60/liver+disorders) précise la signification du champ selector de D5.
- [HAM10000, Tschandl et al. (2018)](https://arxiv.org/abs/1803.10417) décrit la collection associée aux métadonnées de D15.
- [Scikit-learn, validation croisée](https://scikit-learn.org/stable/modules/cross_validation.html).
- [Scikit-learn, imputation](https://scikit-learn.org/stable/modules/impute.html).
- [CatBoost](https://catboost.ai/docs/), [XGBoost](https://xgboost.readthedocs.io/) et [LightGBM](https://lightgbm.readthedocs.io/).

Les chemins identifient les fichiers effectivement utilisés. Les versions exactes des pages de téléchargement des copies locales ne sont pas toutes documentées. Vérifier leur provenance et leurs conditions de redistribution avant de partager les données.
