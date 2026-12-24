"""Extrait les six tableaux de mesures du PDF de référence."""
import re
from pathlib import Path
from pypdf import PdfReader

PDF = Path(__file__).resolve().parent/'reference/s12553-024-00835-w.pdf'
TABLES = {'accuracy':(6,3),'precision':(8,5),'recall':(9,7),'f1':(10,9),
          'roc_auc':(12,11),'auprc':(13,13)}
VARIANTS = ['Classical Bagging','Decision Tree','Dagging','Random Forest','Extra Tree',
            'Random Subspace','Classical Boosting','AdaBoost','CatBoost','XGBoost',
            'LightGBM','LogitBoost','Classical Stacking','Two-Level Stacking','Multi-Level Stacking']


def load_reference():
    reader = PdfReader(PDF)
    scores = {}
    for metric,(page,table) in TABLES.items():
        text = reader.pages[page-1].extract_text()
        if not re.search(rf'Table\s+{table}\b',text):
            raise ValueError(f'Cannot locate article table {table}')
        blocks = re.findall(r'^D(\d+)\b(.*?)(?=^D\d+\b|\Z)',text,re.M|re.S)
        for number,body in blocks:
            values = re.findall(r'(\d+(?:\.\d+)?)\s*%',body)[:len(VARIANTS)]
            if len(values)!=len(VARIANTS):
                raise ValueError(f'Incomplete article table {table}, D{number}')
            for model,value in zip(VARIANTS,values):
                scores[('D'+number,model,metric)] = float(value)/100
    if len(scores)!=16*15*6: raise ValueError('Unexpected article table dimensions')
    return scores
