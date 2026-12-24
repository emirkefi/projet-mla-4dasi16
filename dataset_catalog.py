"""Les 16 cohortes tabulaires de Mahajan et al. (2024), tableau 2."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'DATA'


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    file: str
    target: str
    format: str = 'csv'
    drop: tuple = ()
    positive: str | None = None


COVID_DROP = ('Size','Cirrhosis','HCC_TNM_Stage','HCC_BCLC_Stage','ICC_TNM_Stage',
    'Treatment_grps','Survival_fromMDM','Alive_Dead','Time_diagnosis_1st_Tx',
    'Time_MDM_1st_treatment','Time_decisiontotreat_1st_treatment',
    'Surveillance_effectiveness','Mode_of_surveillance_detection',
    'Date_incident_surveillance_scan','Type_of_incidental_finding','PS')

CODED_CATEGORIES = {
    'D1': ('sex','chest pain type','fasting blood sugar','resting ecg','exercise angina','ST slope'),
    'D2': ('sex','cp','fbs','restecg','exang','slope','ca','thal'),
    'D3': ('sex','cp','fbs','restecg','exang','slope','ca','thal'),
    'D4': ('anaemia','diabetes','high_blood_pressure','sex','smoking'),
}

DATASETS = [
    Dataset('D1','Heart Comprehensive','D1_UCI_Heart_Disease/heart_statlog_cleveland_hungary_final.csv','target',positive='1'),
    Dataset('D2','Heart Attack','D7_Heart_CSV/heart.csv','target',positive='1'),
    Dataset('D3','Heart Disease Kaggle','D7_Heart_CSV/heart_disease_1025.csv','target',positive='1'),
    Dataset('D4','Heart Failure','D9_Heart_Failure_Clinical_Records/heart_failure_clinical_records_dataset.csv','DEATH_EVENT',positive='1'),
    Dataset('D5','BUPA selector benchmark','D2_BUPA_Liver_Disorders/bupa.data','target','no_header',positive='1'),
    Dataset('D6','Indian Liver Patient','D14_Indian_Liver_Patient_ILPD/Indian Liver Patient Dataset (ILPD).csv','target','no_header',positive='1'),
    Dataset('D7','COVID Liver Cancer','D15_Covid_Liver/covid-liver.csv','Cancer',drop=COVID_DROP,positive='Y'),
    Dataset('D8','Early Diabetes','D5_Diabetes_Early_Stage_Upload/diabetes_data_upload.csv','class',positive='Positive'),
    Dataset('D9','Pima Diabetes','D4_Diabetes_Pima/diabetes.csv','Outcome',positive='1'),
    Dataset('D10','Diabetes 2019','D6_Diabetes_2019/diabetes_dataset__2019.csv','Diabetic',positive='yes'),
    Dataset('D11','Diabetic Retinopathy','D12_Messidor_Diabetic_Retinopathy/messidor_features.arff','Class','arff',positive='1'),
    Dataset('D12','Chronic Kidney Disease','D11_Kidney_Disease_CKD/kidney_disease.csv','classification',drop=('id',),positive='ckd'),
    Dataset('D13','CKD Kaggle','D13_New_Model/new_model.csv','Class',positive='1'),
    Dataset('D14','Kidney Stone','D10_Kidney_Stone/kidney-stone-dataset.csv','target',drop=('Unnamed: 0',),positive='1'),
    Dataset('D15','HAM10000 Metadata','D16_Skin_Cancer/HAM10000_metadata.csv','dx',drop=('lesion_id','image_id')),
    Dataset('D16','Dermatology','D3_Dermatology/dermatology.data','target','no_header'),
]


def load_dataset(spec):
    """Lit une source et renvoie les variables, les classes et les groupes."""
    path = DATA / spec.file
    if spec.format == 'arff':
        records, _ = arff.loadarff(str(path))
        frame = pd.DataFrame(records)
        frame = frame.map(lambda v: v.decode('utf-8') if isinstance(v,bytes) else v)
    elif spec.format == 'no_header':
        frame = pd.read_csv(path,header=None,na_values=['?'],skipinitialspace=True)
        frame.columns = [f'feature_{i}' for i in range(frame.shape[1]-1)] + [spec.target]
    else:
        frame = pd.read_csv(path,encoding='cp1252' if spec.id=='D7' else 'utf-8-sig',
                            na_values=['?'],skipinitialspace=True)
    # Normalise les espaces et les marqueurs de valeurs manquantes.
    frame.columns = frame.columns.astype(str).str.strip()
    for col in frame.select_dtypes(exclude=np.number).columns:
        frame[col] = frame[col].map(lambda v:v.strip() if isinstance(v,str) else v)
    frame = frame.replace(r'^\s*\?\s*$',np.nan,regex=True)
    target = next((c for c in frame if c.casefold()==spec.target.casefold()),None)
    if target is None:
        raise ValueError(f'{spec.id}: target {spec.target} missing from {path.name}')
    frame = frame.loc[frame[target].notna()].copy()
    labels = frame[target].astype(str).str.strip().to_numpy()
    if spec.id == 'D15':
        groups = frame['lesion_id'].astype(str).to_numpy()
        group_type = 'lesion_id'
    else:
        groups = None
        group_type = 'identical predictor rows'
    X = frame.drop(columns=[target,*spec.drop],errors='ignore').reset_index(drop=True)
    # Convertit les colonnes numériques contenant des valeurs manquantes.
    for col in X.select_dtypes(exclude=np.number).columns:
        parsed = pd.to_numeric(X[col],errors='coerce')
        if parsed.notna().sum() == X[col].notna().sum() and parsed.notna().any():
            X[col] = parsed
    X = X.replace([np.inf,-np.inf],np.nan)
    for col in CODED_CATEGORIES.get(spec.id, ()):
        if col in X:
            X[col] = X[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
    if groups is None:
        groups = pd.util.hash_pandas_object(X,index=False).to_numpy()
    if len(np.unique(labels)) < 2:
        raise ValueError(f'{spec.id}: fewer than two classes')
    return X, labels, groups, group_type
