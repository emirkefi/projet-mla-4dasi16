"""
models.py
=========
The 15 ensemble variants compared in
Mahajan et al. (2024), "A comparative evaluation of machine learning ensemble
approaches for disease prediction using multiple datasets", Health and Technology 14:597-613.

Families
--------
Bagging        : Classical Bagging, Decision Tree, Dagging, Random Forest, Extra Trees,
                 Random Subspace
Boosting       : Classical Boosting, AdaBoost, CatBoost, XGBoost, LightGBM, LogitBoost
Stacking       : Classical Stacking, Two-Level Stacking, Multi-Level Stacking

Every estimator exposes `get_estimator()` (a fresh cloneable sklearn-compatible model) and
`get_param_grid()` (the small GridSearchCV grid used for the reported experiments).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    RandomForestClassifier, StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import os

SEED = 42
STACK_CV = int(os.environ.get("STACK_CV", "3"))

try:  # optional dependency
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except Exception:  # pragma: no cover
    HAS_CAT = False


# --------------------------------------------------------------------------- dagging
class DaggingClassifier(BaseEstimator, ClassifierMixin):
    """Disjoint Aggregation (Dagging): split the training set into k disjoint folds, train a
    copy of the base estimator on each, aggregate by (soft) majority vote.

    Unlike bagging, partitions do not overlap and there is no bootstrapping, which lowers
    correlation between members (the property the paper credits for dagging's accuracy).
    """

    def __init__(self, base_estimator=None, n_partitions: int = 10, random_state: int = SEED):
        self.base_estimator = base_estimator
        self.n_partitions = n_partitions
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        base = self.base_estimator if self.base_estimator is not None else DecisionTreeClassifier(random_state=SEED, class_weight="balanced")

        n = len(X)
        k = max(2, min(self.n_partitions, n // 10))
        order = rng.permutation(n)
        chunks = np.array_split(order, k)

        self.classes_ = np.unique(y)
        self.models_ = []
        for chunk in chunks:
            if len(np.unique(y[chunk])) < 2 and len(self.classes_) > 1:
                # a partition missing a class: fall back to a full-data model for that member
                m = clone(base).fit(X, y)
            else:
                m = clone(base).fit(X[chunk], y[chunk])
            self.models_.append(m)
        return self

    def _proba(self, X):
        X = np.asarray(X)
        acc = np.zeros((len(X), len(self.classes_)))
        for m in self.models_:
            p = m.predict_proba(X)
            # map model classes onto the global class order
            for j, c in enumerate(m.classes_):
                acc[:, np.where(self.classes_ == c)[0][0]] += p[:, j]
        return acc / len(self.models_)

    def predict_proba(self, X):
        return self._proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self._proba(X), axis=1)]


# --------------------------------------------------------------------------- logitboost
class LogitBoostClassifier(BaseEstimator, ClassifierMixin):
    """Binary forward-stagewise additive logistic model (LogitBoost).

    At every round a regression tree is fitted to the *working response*
        z = (y* - p) / (p (1 - p)),  weights w = p (1 - p)
    which is Newton's step on the logistic loss. This is the LogitBoost variant the
    reference paper reports as the weakest boosting member.

    For K > 2 classes, one-vs-rest binary models are combined by normalised probability.
    """

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3, random_state: int = SEED):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def _fit_binary(self, X, y):
        y = np.asarray(y, dtype=float)
        F = np.zeros(len(y))
        trees = []
        for _ in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-F))
            p = np.clip(p, 1e-6, 1 - 1e-6)
            w = p * (1 - p)
            z = (y - p) / w
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(X, z, sample_weight=w)
            F += self.learning_rate * tree.predict(X)
            trees.append(tree)
        return trees

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) == 2:
            self.binary_ = True
            self.trees_ = self._fit_binary(X, (y == self.classes_[1]).astype(float))
        else:
            self.binary_ = False
            self.trees_ = [self._fit_binary(X, (y == c).astype(float)) for c in self.classes_]
        return self

    def _decision(self, X, trees):
        F = np.zeros(len(X))
        for t in trees:
            F += self.learning_rate * t.predict(X)
        return F

    def predict_proba(self, X):
        X = np.asarray(X)
        if self.binary_:
            p1 = 1.0 / (1.0 + np.exp(-self._decision(X, self.trees_)))
            return np.column_stack([1 - p1, p1])
        raw = np.column_stack([self._decision(X, t) for t in self.trees_])
        raw = np.exp(raw - raw.max(axis=1, keepdims=True))
        return raw / raw.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# --------------------------------------------------------------------------- registry
def _stacking_level1():
    return [
        ("rf", RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced", n_jobs=-1)),
        ("svm", SVC(kernel="rbf", random_state=SEED, class_weight="balanced")),
        ("knn", KNeighborsClassifier(n_neighbors=7)),
    ]


class EnsembleRegistry:
    """Name -> (factory, param grid). Names follow the reference paper's Table 1."""

    def __init__(self, n_jobs: int = -1):
        self.n_jobs = n_jobs

    # -- bagging ------------------------------------------------------------
    def classical_bagging(self):
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
            n_estimators=100, max_samples=0.8, bootstrap=True, random_state=SEED, n_jobs=self.n_jobs,
        )

    def decision_tree(self):
        return DecisionTreeClassifier(random_state=SEED, class_weight="balanced")

    def dagging(self):
        return DaggingClassifier(DecisionTreeClassifier(random_state=SEED, class_weight="balanced"), n_partitions=10,
                                 random_state=SEED)

    def random_forest(self):
        return RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced", n_jobs=self.n_jobs)

    def extra_trees(self):
        return ExtraTreesClassifier(n_estimators=100, random_state=SEED, class_weight="balanced", n_jobs=self.n_jobs)

    def random_subspace(self):
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
            n_estimators=100, max_features=0.6, bootstrap=False, random_state=SEED, n_jobs=self.n_jobs,
        )

    # -- boosting -----------------------------------------------------------
    def classical_boosting(self):
        return GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                          max_depth=3, random_state=SEED)

    def adaboost(self):
        # AdaBoost has no class_weight argument: rebalance through a weighted depth-1 stump.
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=SEED),
            n_estimators=100, learning_rate=0.1, random_state=SEED)

    def catboost(self):
        if not HAS_CAT:
            raise ImportError("catboost not installed")
        return CatBoostClassifier(iterations=200, learning_rate=0.1, verbose=0,
                                  random_seed=SEED, thread_count=-1)

    def xgboost(self):
        if not HAS_XGB:
            raise ImportError("xgboost not installed")
        return XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4,
                             subsample=0.9, colsample_bytree=0.9, random_state=SEED,
                             n_jobs=self.n_jobs, eval_metric="logloss", verbosity=0)

    def lightgbm(self):
        if not HAS_LGBM:
            raise ImportError("lightgbm not installed")
        return LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31,
                              random_state=SEED, n_jobs=self.n_jobs, verbose=-1)

    def logitboost(self):
        return LogitBoostClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED)

    # -- stacking -----------------------------------------------------------
    def classical_stacking(self):
        return StackingClassifier(
            estimators=_stacking_level1(),
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
            cv=STACK_CV, passthrough=False, n_jobs=self.n_jobs,
        )

    def two_level_stacking(self):
        level1 = [
            ("rf", RandomForestClassifier(n_estimators=60, random_state=SEED, class_weight="balanced", n_jobs=self.n_jobs)),
            ("xgb", XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=3,
                                  random_state=SEED, n_jobs=self.n_jobs, eval_metric="logloss",
                                  verbosity=0)) if HAS_XGB else
            ("gb", GradientBoostingClassifier(random_state=SEED)),
        ]
        inner = StackingClassifier(
            estimators=[("svm", SVC(random_state=SEED, class_weight="balanced")),
                        ("knn", KNeighborsClassifier(n_neighbors=7)),
                        ("nb", GaussianNB())],
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"), cv=STACK_CV, n_jobs=self.n_jobs,
        )
        return StackingClassifier(
            estimators=level1 + [("inner", inner)],
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"), cv=STACK_CV, n_jobs=self.n_jobs,
        )

    def multi_level_stacking(self):
        """Three levels: a bagging sub-stack and a boosting sub-stack feed a meta logistic regression."""
        bag_block = StackingClassifier(
            estimators=[("rf", RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced", n_jobs=self.n_jobs)),
                        ("et", ExtraTreesClassifier(n_estimators=60, random_state=SEED, class_weight="balanced", n_jobs=self.n_jobs)),
                        ("bag", BaggingClassifier(DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
                                                  n_estimators=50, random_state=SEED, n_jobs=self.n_jobs))],
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"), cv=STACK_CV, n_jobs=self.n_jobs,
        )
        boost_block = StackingClassifier(
            estimators=[("ada", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=SEED), n_estimators=50, random_state=SEED)),
                        ("gb", GradientBoostingClassifier(n_estimators=100, random_state=SEED)),
                        ("xgb", XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                              random_state=SEED, n_jobs=self.n_jobs,
                                              eval_metric="logloss", verbosity=0))
                        if HAS_XGB else
                        ("hgb", GradientBoostingClassifier(n_estimators=100, random_state=SEED))],
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"), cv=STACK_CV, n_jobs=self.n_jobs,
        )
        return StackingClassifier(
            estimators=[("bag_block", bag_block), ("boost_block", boost_block)],
            final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"), cv=STACK_CV, n_jobs=self.n_jobs,
        )

    # ---------------------------------------------------------------- metadata
    def families(self) -> dict[str, list[str]]:
        return {
            "Bagging": ["classical_bagging", "decision_tree", "dagging",
                        "random_forest", "extra_trees", "random_subspace"],
            "Boosting": ["classical_boosting", "adaboost", "catboost",
                         "xgboost", "lightgbm", "logitboost"],
            "Stacking": ["classical_stacking", "two_level_stacking", "multi_level_stacking"],
        }

    def display_names(self) -> dict[str, str]:
        return {
            "classical_bagging": "Classical Bagging",
            "decision_tree": "Decision Tree",
            "dagging": "Dagging",
            "random_forest": "Random Forest",
            "extra_trees": "Extra Trees",
            "random_subspace": "Random Subspace",
            "classical_boosting": "Classical Boosting",
            "adaboost": "AdaBoost",
            "catboost": "CatBoost",
            "xgboost": "XGBoost",
            "lightgbm": "LightGBM",
            "logitboost": "LogitBoost",
            "classical_stacking": "Classical Stacking",
            "two_level_stacking": "Two-Level Stacking",
            "multi_level_stacking": "Multi-Level Stacking",
        }

    def available(self) -> dict[str, object]:
        """Instantiate every variant that can run in the current environment."""
        out = {}
        for name in [n for fam in self.families().values() for n in fam]:
            try:
                out[name] = getattr(self, name)()
            except Exception as exc:  # noqa: BLE001
                print(f"[SKIP] {name}: {exc}")
        return out


# --- grids (kept small: 5-fold CV x 16 datasets must stay tractable) -----------------
GRIDS: dict[str, dict] = {
    "classical_bagging": {"n_estimators": [50, 100], "max_samples": [0.7, 0.9]},
    "decision_tree": {"max_depth": [None, 5, 10]},
    "dagging": {"n_partitions": [5, 10]},
    "random_forest": {"n_estimators": [100, 200], "max_depth": [None, 10]},
    "extra_trees": {"n_estimators": [100, 200], "max_depth": [None, 10]},
    "random_subspace": {"n_estimators": [50, 100], "max_features": [0.4, 0.6]},
    "classical_boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
    "adaboost": {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]},
    "catboost": {"iterations": [100, 200], "learning_rate": [0.05, 0.1]},
    "xgboost": {"n_estimators": [100, 200], "max_depth": [3, 5]},
    "lightgbm": {"n_estimators": [100, 200], "num_leaves": [15, 31]},
    "logitboost": {"n_estimators": [50, 100], "max_depth": [2, 3]},
    "classical_stacking": {"final_estimator__C": [0.1, 1.0]},
    "two_level_stacking": {"final_estimator__C": [0.1, 1.0]},
    "multi_level_stacking": {"final_estimator__C": [0.1, 1.0]},
}


def fast_variants() -> list[str]:
    """Reduced set for smoke tests / quick notebook runs."""
    # multi_level_stacking is deliberately excluded: nested stacking costs ~9x a flat stack
    # and would dominate a smoke-test run. It is part of the full report profile.
    return ["classical_bagging", "random_forest", "adaboost", "xgboost", "classical_stacking"]
