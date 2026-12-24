"""Classifieurs inspirés de l’article, avec empilement et Dagging groupés."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from scipy.special import expit

from clean_data import grouped_splits

MODEL_NAMES = ['Classical Bagging','Decision Tree','Dagging','Random Forest','Extra Tree',
    'Random Subspace','Classical Boosting','AdaBoost','CatBoost','XGBoost','LightGBM',
    'LogitBoost','Classical Stacking','Two-Level Stacking','Multi-Level Stacking']


def fit_with_groups(model,X,y,groups):
    model = clone(model)
    if isinstance(model,(GroupStack,GroupDagging)):
        return model.fit(X,y,groups=groups)
    return model.fit(X,y)


def aligned(model,X,classes):
    p = np.zeros((len(X),len(classes)))
    index = {c:i for i,c in enumerate(classes)}
    probabilities = model.predict_proba(X)
    for j,c in enumerate(model.classes_):
        p[:,index[c]] = probabilities[:,j]
    return p


class GroupDagging(ClassifierMixin,BaseEstimator):
    def __init__(self,parts=5,depth=None,seed=42):
        self.parts,self.depth,self.seed = parts,depth,seed

    def fit(self,X,y,groups=None):
        self.classes_ = np.unique(y)
        if groups is None: groups = np.arange(len(y))
        # Chaque arbre reçoit une partition de groupes distincte.
        folds = grouped_splits(y,groups,self.parts,self.seed)
        self.models_ = [DecisionTreeClassifier(max_depth=self.depth,random_state=self.seed)
                        .fit(X[part],y[part]) for _,part in folds]
        return self

    def predict_proba(self,X):
        return np.mean([aligned(m,X,self.classes_) for m in self.models_],axis=0)

    def predict(self,X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class BinaryLogitBoost(ClassifierMixin,BaseEstimator):
    """Boosting logistique additif par arbres de régression pondérés."""
    def __init__(self,iterations=60,rate=0.1,depth=1,seed=42):
        self.iterations,self.rate,self.depth,self.seed = iterations,rate,depth,seed

    def fit(self,X,y):
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2: raise ValueError('BinaryLogitBoost requires two classes')
        target = (y==self.classes_[1]).astype(float)
        score = np.zeros(len(y))
        self.trees_ = []
        for i in range(self.iterations):
            p = expit(score)
            weight = np.clip(p*(1-p),1e-4,None)
            response = np.clip((target-p)/weight,-4,4)
            tree = DecisionTreeRegressor(max_depth=self.depth,random_state=self.seed+i)
            tree.fit(X,response,sample_weight=weight)
            score += self.rate*tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict_proba(self,X):
        p = expit(sum(self.rate*t.predict(X) for t in self.trees_))
        return np.column_stack([1-p,p])

    def predict(self,X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class GroupStack(ClassifierMixin,BaseEstimator):
    def __init__(self,estimators,seed=42):
        self.estimators,self.seed = estimators,seed

    def fit(self,X,y,groups=None):
        self.classes_ = np.unique(y)
        if groups is None: groups = np.arange(len(y))
        splits = grouped_splits(y,groups,2,self.seed)
        blocks = []
        self.models_ = []
        # Les probabilités hors pli entraînent le méta-classifieur.
        for model in self.estimators:
            oof = np.zeros((len(y),len(self.classes_)))
            for train,val in splits:
                fitted = fit_with_groups(model,X[train],y[train],groups[train])
                oof[val] = aligned(fitted,X[val],self.classes_)
            blocks.append(oof)
            self.models_.append(fit_with_groups(model,X,y,groups))
        self.meta_ = LogisticRegression(max_iter=1500,random_state=self.seed)
        self.meta_.fit(np.hstack(blocks),y)
        return self

    def predict_proba(self,X):
        return self.meta_.predict_proba(np.hstack([
            aligned(m,X,self.classes_) for m in self.models_]))

    def predict(self,X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def make_model(name,variant=0,seed=42):
    """Deux réglages de capacité sont comparés en validation."""
    depth = None if variant==0 else 10
    count = 100 if variant==0 else 180
    tree = DecisionTreeClassifier(max_depth=depth,min_samples_leaf=1 if variant==0 else 2,random_state=seed)
    rf = lambda: RandomForestClassifier(n_estimators=60,max_depth=depth,n_jobs=1,random_state=seed)
    et = lambda: ExtraTreesClassifier(n_estimators=60,max_depth=depth,n_jobs=1,random_state=seed)
    if name=='Decision Tree': return tree
    if name=='Classical Bagging':
        return BaggingClassifier(estimator=tree,n_estimators=count,max_samples=.8,random_state=seed,n_jobs=1)
    if name=='Dagging': return GroupDagging(parts=5 if variant==0 else 3,depth=depth,seed=seed)
    if name=='Random Forest':
        return RandomForestClassifier(n_estimators=count,max_depth=depth,n_jobs=1,random_state=seed)
    if name=='Extra Tree':
        return ExtraTreesClassifier(n_estimators=count,max_depth=depth,n_jobs=1,random_state=seed)
    if name=='Random Subspace':
        return BaggingClassifier(estimator=tree,n_estimators=count,max_features=.7 if variant==0 else .9,
                                 bootstrap=False,random_state=seed,n_jobs=1)
    if name=='Classical Boosting':
        return GradientBoostingClassifier(n_estimators=count,learning_rate=.1 if variant==0 else .05,
                                          max_depth=3,random_state=seed)
    if name=='AdaBoost':
        return AdaBoostClassifier(n_estimators=count,learning_rate=.5 if variant==0 else 1.,random_state=seed)
    if name=='CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=count,depth=4 if variant==0 else 6,
            learning_rate=.08,random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
    if name=='XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=count,max_depth=3 if variant==0 else 5,
            learning_rate=.08,tree_method='hist',random_state=seed,n_jobs=1)
    if name=='LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=count,num_leaves=15 if variant==0 else 31,
            learning_rate=.08,verbosity=-1,n_jobs=1,random_state=seed,min_child_samples=5)
    if name=='LogitBoost':
        return OneVsRestClassifier(BinaryLogitBoost(iterations=count,rate=.1 if variant==0 else .05,seed=seed))
    if name in ['Classical Stacking','Two-Level Stacking','Multi-Level Stacking']:
        first = GroupStack([rf(),et(),LogisticRegression(max_iter=1500,random_state=seed)],seed)
        if name=='Classical Stacking': return first
        second = GroupStack([first,GradientBoostingClassifier(n_estimators=35,random_state=seed),rf()],seed)
        if name=='Two-Level Stacking': return second
        return GroupStack([second,et(),LogisticRegression(max_iter=1500,random_state=seed)],seed)
    raise ValueError(name)
