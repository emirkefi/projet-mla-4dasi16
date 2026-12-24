"""Nettoyage universel par modèles et export des données nettoyées.

Chaque pli de validation ajuste son propre nettoyage. L’exécution autonome exporte une partition entraînement/test.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from dataset_catalog import DATA, DATASETS, load_dataset


def grouped_splits(y, groups, folds, seed):
    """Adapte le nombre de plis aux groupes de la classe la moins représentée."""
    counts = pd.DataFrame({'y':y,'g':groups}).groupby('y').g.nunique()
    n = min(folds,int(counts.min()))
    if n < 2:
        raise ValueError('At least two groups per class are required')
    splits = list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed)
                  .split(np.zeros(len(y)),y,groups))
    for train, test in splits:
        if np.intersect1d(groups[train],groups[test]).size:
            raise RuntimeError('A group crossed the split')
    return splits


class ModelCleaner(BaseEstimator, TransformerMixin):
    """Imputation numérique par KNN et catégorielle par forêt aléatoire.

    La cible est exclue. Chaque catégorie est imputée à partir des autres colonnes d’origine.
    """
    def __init__(self, neighbors=5, trees=40, seed=42):
        self.neighbors = neighbors
        self.trees = trees
        self.seed = seed

    def fit(self, X, y=None):
        # Étape 1. Détermine les colonnes utiles sur l’entraînement.
        X = X.replace([np.inf,-np.inf],np.nan)
        self.input_columns_ = X.columns.tolist()
        self.columns_ = [c for c in X if X[c].notna().any() and X[c].nunique(dropna=False)>1]
        if not self.columns_:
            raise ValueError('No variable training columns')
        X = X[self.columns_]
        self.numeric_ = X.select_dtypes(include=np.number).columns.tolist()
        self.categorical_ = [c for c in self.columns_ if c not in self.numeric_]

        # Étape 2. Standardise les distances numériques avant KNN.
        self.distance_scaler_ = self.knn_ = self.numeric_scaler_ = None
        numeric = np.empty((len(X),0))
        if self.numeric_:
            raw = X[self.numeric_].astype(float)
            self.distance_scaler_ = StandardScaler().fit(raw)
            scaled = self.distance_scaler_.transform(raw)
            self.knn_ = KNNImputer(n_neighbors=min(self.neighbors,len(X)),
                                   weights='distance',keep_empty_features=True).fit(scaled)
            numeric = self.knn_.transform(scaled)
            self.numeric_scaler_ = StandardScaler().fit(numeric)

        # Étape 3. Encode les prédicteurs catégoriels pour les forêts.
        self.ordinal_ = self.onehot_ = None
        self.category_models_ = {}
        if self.categorical_:
            cats = self._strings(X[self.categorical_])
            self.ordinal_ = OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)
            ordinal = self.ordinal_.fit_transform(cats)
            for j, col in enumerate(self.categorical_):
                observed = X[col].notna().to_numpy()
                others = [i for i in range(len(self.categorical_)) if i!=j]
                Z = np.column_stack([numeric,ordinal[:,others]])
                labels = X.loc[observed,col].astype(str).to_numpy()
                # Un classifieur constant traite une seule classe observée
                # ou une colonne sans prédicteur utilisable.
                if len(np.unique(labels))<2 or Z.shape[1]==0:
                    model = DummyClassifier(strategy='most_frequent')
                    model.fit(np.zeros((len(labels),1)),labels)
                    constant = True
                else:
                    model = RandomForestClassifier(n_estimators=self.trees,max_depth=12,
                        min_samples_leaf=2,n_jobs=1,random_state=self.seed)
                    model.fit(Z[observed],labels)
                    constant = False
                self.category_models_[col] = (model,others,constant)
            # Étape 4. Ajuste le codage indicateur sur les catégories complétées.
            self.onehot_ = OneHotEncoder(handle_unknown='ignore',sparse_output=False)
            self.onehot_.fit(self._complete_categories(X,numeric))
        return self

    @staticmethod
    def _strings(frame):
        return frame.astype(object).map(lambda x:'__MISSING__' if pd.isna(x) else str(x).strip())

    def _complete_categories(self,X,numeric):
        raw = X[self.categorical_].astype(object).copy()
        ordinal = self.ordinal_.transform(self._strings(raw))
        completed = raw.copy()
        for col in self.categorical_:
            missing = raw[col].isna().to_numpy()
            model,others,constant = self.category_models_[col]
            if missing.any():
                Z = np.column_stack([numeric,ordinal[:,others]])
                if constant:
                    Z = np.zeros((len(X),1))
                completed.loc[missing,col] = model.predict(Z[missing])
            completed[col] = completed[col].astype(str)
        return completed

    def transform(self,X):
        # Étape 5. Applique les modèles sans les réajuster sur les nouvelles lignes.
        check_is_fitted(self,'columns_')
        X = X[self.input_columns_].replace([np.inf,-np.inf],np.nan)
        X = X[self.columns_]
        numeric = np.empty((len(X),0))
        parts = []
        if self.numeric_:
            numeric = self.knn_.transform(self.distance_scaler_.transform(X[self.numeric_].astype(float)))
            parts.append(self.numeric_scaler_.transform(numeric))
        if self.categorical_:
            parts.append(self.onehot_.transform(self._complete_categories(X,numeric)))
        # Les indicateurs de valeurs manquantes conservent cette information.
        parts.append(X.isna().to_numpy(dtype=float))
        return np.hstack(parts)

    def get_feature_names_out(self,input_features=None):
        check_is_fitted(self,'columns_')
        names = [f'numeric__{c}' for c in self.numeric_]
        if self.categorical_:
            names.extend('categorical__'+n for n in self.onehot_.get_feature_names_out(self.categorical_))
        names.extend(f'missing__{c}' for c in self.columns_)
        return np.array(names,dtype=object)


def export_cleaned(spec,X,y,train,test,cleaner,root=DATA/'cleaned'):
    """Exporte les deux partitions transformées par le nettoyage ajusté."""
    folder = Path(root)/spec.id
    folder.mkdir(parents=True,exist_ok=True)
    names = cleaner.get_feature_names_out()
    for label,indices in [('train',train),('test',test)]:
        values = pd.DataFrame(cleaner.transform(X.iloc[indices]),columns=names)
        values['target'] = y[indices]
        values.to_csv(folder/f'{label}.csv',index=False)
    joblib.dump(cleaner,folder/'cleaner.joblib')
    (folder/'schema.json').write_text(json.dumps({
        'dataset':spec.id,'target':'target','features':names.tolist(),
        'train_row_positions':train.tolist(),'test_row_positions':test.tolist(),
        'neighbors':cleaner.neighbors,'trees':cleaner.trees,
        'note':'Nettoyage ajusté sur l’entraînement uniquement. Réajuster dans chaque pli de validation.'
    },indent=2),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='*')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--neighbors',type=int,default=5)
    parser.add_argument('--trees',type=int,default=40)
    args = parser.parse_args()
    known = {s.id for s in DATASETS}
    if args.datasets and set(args.datasets)-known: parser.error('Unknown dataset ID')
    if args.neighbors<1 or args.trees<1: parser.error('Counts must be positive')
    for spec in DATASETS:
        if args.datasets and spec.id not in args.datasets: continue
        print('Nettoyage',spec.id,spec.name,flush=True)
        X,y,groups,_ = load_dataset(spec)
        train,test = grouped_splits(y,groups,5,args.seed)[0]
        cleaner = ModelCleaner(args.neighbors,args.trees,args.seed).fit(X.iloc[train])
        export_cleaned(spec,X,y,train,test,cleaner)


if __name__ == '__main__':
    main()
