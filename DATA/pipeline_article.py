"""Run an article-style ensemble comparison over the project's 16 benchmark datasets.

Usage:
    python pipeline_article.py
    python pipeline_article.py --cv-folds 5 --seed 42
    python pipeline_article.py --max-datasets 2 --models "Random Forest,AdaBoost"

The runner reads the original source files, not cleaned_datasets/. It makes an
approximately stratified 60/20/20 group split, keeps identical feature rows
together in outer, tuning, and stacking CV, fits the project KNN + Random Forest
cleaner inside each CV fold, tunes by accuracy, refits on train+validation, and
reports untouched test scores. CatBoost, XGBoost and LightGBM must be installed;
use --install-boosters to install missing packages before a run.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Recent Windows versions no longer ship WMIC; keep joblib's CPU discovery from
# invoking that removed utility on user machines.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.io import arff
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.multiclass import unique_labels

# Reuse the project's requested KNN + Random Forest cleaning models. The
# transformer below fits them separately inside every GridSearchCV fold.
from pipeline import ModelBasedDataCleaner


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "article_results_model_cleaned_v3"
ARTICLE_URL = "https://doi.org/10.1007/s12553-024-00835-w"


@dataclass(frozen=True)
class DatasetSpec:
    article_id: str
    name: str
    path: str
    target: str
    reader: str = "header_csv"
    drop_columns: tuple[str, ...] = ()
    positive_label: str | None = None
    encoding: str = "utf-8"


# Table 2 in the reference article gives 16 datasets and their row counts.
DATASETS = [
    DatasetSpec("D1", "Heart Disease Comprehensive", "D1_UCI_Heart_Disease/heart_statlog_cleveland_hungary_final.csv", "target", positive_label="1"),
    DatasetSpec("D2", "Heart Attack Possibility", "D7_Heart_CSV/heart.csv", "target", positive_label="1"),
    DatasetSpec("D3", "Heart Disease Kaggle", "D7_Heart_CSV/heart_disease_1025.csv", "target", positive_label="1"),
    DatasetSpec("D4", "Heart Failure Prediction", "D9_Heart_Failure_Clinical_Records/heart_failure_clinical_records_dataset.csv", "DEATH_EVENT", positive_label="1"),
    DatasetSpec("D5", "Liver Disorders", "D2_BUPA_Liver_Disorders/bupa.data", "target", "comma_no_header", positive_label="1"),
    DatasetSpec("D6", "Indian Liver Patient", "D14_Indian_Liver_Patient_ILPD/Indian Liver Patient Dataset (ILPD).csv", "target", "csv_no_header", positive_label="2"),
    DatasetSpec(
        "D7", "COVID Effect on Liver Cancer", "D15_Covid_Liver/covid-liver.csv", "Cancer",
        drop_columns=(
            "Size", "Cirrhosis", "HCC_TNM_Stage", "HCC_BCLC_Stage", "ICC_TNM_Stage",
            "Treatment_grps", "Survival_fromMDM", "Alive_Dead",
            "Time_diagnosis_1st_Tx", "Time_MDM_1st_treatment",
            "Time_decisiontotreat_1st_treatment",
            "Surveillance_effectiveness", "Mode_of_surveillance_detection",
            "Date_incident_surveillance_scan", "Type_of_incidental_finding", "PS",
        ),
        positive_label="Y", encoding="cp1252",
    ),
    DatasetSpec("D8", "Early Stage Diabetes", "D5_Diabetes_Early_Stage_Upload/diabetes_data_upload.csv", "class", positive_label="Positive"),
    DatasetSpec("D9", "Diabetes Pima", "D4_Diabetes_Pima/diabetes.csv", "Outcome", positive_label="1"),
    DatasetSpec("D10", "Diabetes 2019", "D6_Diabetes_2019/diabetes_dataset__2019.csv", "Diabetic", positive_label="yes"),
    DatasetSpec("D11", "Diabetic Retinopathy Debrecen", "D12_Messidor_Diabetic_Retinopathy/messidor_features.arff", "Class", "arff", positive_label="1"),
    DatasetSpec("D12", "Chronic Kidney Disease", "D11_Kidney_Disease_CKD/kidney_disease.csv", "classification", "header_csv", ("id",), "ckd"),
    DatasetSpec("D13", "Chronic Kidney Disease Kaggle", "D13_New_Model/new_model.csv", "Class", positive_label="1"),
    DatasetSpec("D14", "Kidney Stone", "D10_Kidney_Stone/kidney-stone-dataset.csv", "target", positive_label="1"),
    # Exclude lesion/image identifiers to avoid learning identifiers as disease predictors.
    DatasetSpec("D15", "HAM10000 Skin Cancer", "D16_Skin_Cancer/HAM10000_metadata.csv", "dx", "header_csv", ("lesion_id", "image_id")),
    DatasetSpec("D16", "Dermatology UCI", "D3_Dermatology/dermatology.data", "target", "comma_no_header"),
]

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]
MODEL_NAMES = [
    "Bagging", "Decision Tree", "Dagging", "Random Forest", "Extra Trees",
    "Random Subspace", "Classical Boosting", "AdaBoost", "CatBoost", "XGBoost",
    "LightGBM", "LogitBoost", "Classical Stacking", "Two-Level Stacking",
    "Multi-Level Stacking",
]


class DaggingClassifier(ClassifierMixin, BaseEstimator):
    """Disjoint aggregation: fit base classifiers on non-overlapping row blocks."""

    def __init__(self, base_estimator=None, n_estimators: int = 5, random_state: int = 42):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = unique_labels(y)
        rng = np.random.RandomState(self.random_state)
        order = rng.permutation(len(y))
        blocks = np.array_split(order, min(int(self.n_estimators), len(y)))
        base = self.base_estimator or DecisionTreeClassifier(random_state=self.random_state)
        self.estimators_ = []
        for block in blocks:
            if len(block):
                estimator = clone(base)
                estimator.fit(X[block], y[block])
                self.estimators_.append(estimator)
        return self

    def predict_proba(self, X):
        total = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for estimator in self.estimators_:
            probs = estimator.predict_proba(X)
            for j, cls in enumerate(estimator.classes_):
                total[:, np.flatnonzero(self.classes_ == cls)[0]] += probs[:, j]
        return total / max(len(self.estimators_), 1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _group_stratified_splits(y, groups, n_splits: int, seed: int):
    """Create stratified folds without splitting identical feature rows."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    group_counts = pd.DataFrame({"target": y, "group": groups}).groupby("target")["group"].nunique()
    folds = min(int(n_splits), int(group_counts.min()))
    if folds < 2:
        raise ValueError("At least two distinct feature groups per class are required for grouped CV")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros((len(y), 1)), y, groups=groups))


def _align_probabilities(estimator, probabilities, classes):
    aligned = np.zeros((len(probabilities), len(classes)), dtype=float)
    for source_index, label in enumerate(estimator.classes_):
        target_index = np.flatnonzero(classes == label)
        if len(target_index):
            aligned[:, int(target_index[0])] = probabilities[:, source_index]
    return aligned


def _fit_with_groups(estimator, X, y, groups):
    if isinstance(estimator, GroupAwareStackingClassifier):
        return estimator.fit(X, y, groups=groups)
    return estimator.fit(X, y)


class GroupAwareStackingClassifier(ClassifierMixin, BaseEstimator):
    """Stacking classifier whose out-of-fold predictions respect duplicate groups."""

    def __init__(self, estimators, final_estimator, cv: int = 2, random_state: int = 42):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        X = np.asarray(X)
        y = np.asarray(y)
        groups = np.arange(len(y)) if groups is None else np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError("groups must have one entry per training row")

        self.classes_ = unique_labels(y)
        splits = _group_stratified_splits(y, groups, self.cv, self.random_state)
        self.estimators_ = []
        oof_blocks = []

        for name, base_estimator in self.estimators:
            oof = np.zeros((len(y), len(self.classes_)), dtype=float)
            assigned = np.zeros(len(y), dtype=bool)
            for train_indices, holdout_indices in splits:
                fold_estimator = clone(base_estimator)
                _fit_with_groups(
                    fold_estimator,
                    X[train_indices],
                    y[train_indices],
                    groups[train_indices],
                )
                oof[holdout_indices] = _align_probabilities(
                    fold_estimator,
                    fold_estimator.predict_proba(X[holdout_indices]),
                    self.classes_,
                )
                assigned[holdout_indices] = True
            if not assigned.all():
                raise RuntimeError("Grouped stacking CV did not produce predictions for every row")

            fitted_estimator = clone(base_estimator)
            _fit_with_groups(fitted_estimator, X, y, groups)
            self.estimators_.append((name, fitted_estimator))
            oof_blocks.append(oof)

        meta_features = np.hstack(oof_blocks)
        self.final_estimator_ = clone(self.final_estimator)
        self.final_estimator_.fit(meta_features, y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        meta_features = np.hstack([
            _align_probabilities(estimator, estimator.predict_proba(X), self.classes_)
            for _, estimator in self.estimators_
        ])
        return _align_probabilities(
            self.final_estimator_,
            self.final_estimator_.predict_proba(meta_features),
            self.classes_,
        )

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def load_dataset(spec: DatasetSpec) -> pd.DataFrame:
    path = BASE_DIR / spec.path
    if not path.exists():
        raise FileNotFoundError(path)

    if spec.reader == "arff":
        # scipy's ARFF reader in some versions expects text input even though
        # its public examples also accept binary streams.
        records, _ = arff.loadarff(io.StringIO(path.read_text(encoding=spec.encoding)))
        frame = pd.DataFrame(records)
        for col in frame.select_dtypes(include=["object", "string"]).columns:
            frame[col] = frame[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
    elif spec.reader == "whitespace_no_header":
        frame = pd.read_csv(path, sep=r"\s+", header=None, na_values=["?", "NA", "na"], encoding=spec.encoding)
        frame.columns = ["mcv", "alkphos", "sgpt", "sgot", "gammagt", "drinks", "target"]
    elif spec.reader == "csv_no_header":
        frame = pd.read_csv(path, header=None, na_values=["?", "NA", "na"], encoding=spec.encoding)
        frame.columns = [f"feature_{i}" for i in range(frame.shape[1] - 1)] + ["target"]
    elif spec.reader == "comma_no_header":
        frame = pd.read_csv(path, header=None, na_values=["?", "NA", "na"], encoding=spec.encoding)
        frame.columns = [f"feature_{i}" for i in range(frame.shape[1] - 1)] + ["target"]
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path, na_values=["?", "NA", "na"])
    else:
        frame = pd.read_csv(path, na_values=["?", "NA", "na"], encoding=spec.encoding)

    source_rows = len(frame)
    frame.columns = [str(c).strip() for c in frame.columns]
    # Trim inconsistent whitespace in string data and target labels.
    for col in frame.select_dtypes(include=["object", "string"]).columns:
        frame[col] = frame[col].map(lambda x: x.strip() if isinstance(x, str) else x)

    target = next((c for c in frame.columns if c.casefold() == spec.target.casefold()), None)
    if target is None and spec.target == "target" and spec.reader in {"whitespace_no_header", "csv_no_header", "comma_no_header"}:
        target = frame.columns[-1]
    if target is None:
        raise ValueError(f"Target column {spec.target!r} not found in {path.name}; columns={list(frame.columns)}")
    if target != spec.target:
        frame = frame.rename(columns={target: spec.target})
    rows_excluded_missing_target = int(frame[spec.target].isna().sum())
    frame = frame.dropna(subset=[spec.target]).copy()

    drop_cols = {c.casefold() for c in spec.drop_columns}
    drop_cols.update({"unnamed: 0", "patient_id", "record_id"})
    drop_cols.discard(spec.target)
    dropped_columns = [c for c in frame.columns if c.casefold() in drop_cols]
    frame = frame.drop(columns=dropped_columns, errors="ignore")
    frame.attrs["source_rows"] = source_rows
    frame.attrs["rows_excluded_missing_target"] = rows_excluded_missing_target
    frame.attrs["dropped_features"] = dropped_columns
    return frame


class ArticleCleaningTransformer(BaseEstimator, TransformerMixin):
    """Fold-local project cleaner (KNN numeric, RF categorical) + encoding/scaling."""

    def __init__(self, random_state: int = 42, categorical_n_estimators: int = 25):
        self.random_state = random_state
        self.categorical_n_estimators = categorical_n_estimators

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        self.cleaner_ = ModelBasedDataCleaner(
            aberrant_action="flag", prune_low_importance=False,
            random_state=self.random_state,
            categorical_n_estimators=self.categorical_n_estimators,
        )
        self.cleaner_.fit(X, y)
        cleaned = self.cleaner_.transform(X)
        self.numeric_columns_ = cleaned.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns_ = [c for c in cleaned.columns if c not in self.numeric_columns_]
        if not self.numeric_columns_ and not self.categorical_columns_:
            raise ValueError("Cleaning removed all predictor columns")
        self.scaler_ = StandardScaler() if self.numeric_columns_ else None
        if self.scaler_ is not None:
            self.scaler_.fit(cleaned[self.numeric_columns_].astype(float))
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False) if self.categorical_columns_ else None
        if self.encoder_ is not None:
            self.encoder_.fit(cleaned[self.categorical_columns_].astype(str))
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)
        cleaned = self.cleaner_.transform(X)
        parts = []
        if self.scaler_ is not None:
            parts.append(self.scaler_.transform(cleaned[self.numeric_columns_].astype(float)))
        if self.encoder_ is not None:
            parts.append(self.encoder_.transform(cleaned[self.categorical_columns_].astype(str)))
        return np.hstack(parts) if len(parts) > 1 else parts[0]


def make_preprocessor(X: pd.DataFrame, seed: int) -> ArticleCleaningTransformer:
    # All learned cleaning/normalization is cloned and fitted within each CV fold.
    return ArticleCleaningTransformer(random_state=seed)


def _optional_booster(name: str, n_classes: int, seed: int):
    """Return an installed implementation or a marked sklearn proxy and grid."""
    if name == "CatBoost":
        try:
            from catboost import CatBoostClassifier
            loss = "Logloss" if n_classes == 2 else "MultiClass"
            return CatBoostClassifier(loss_function=loss, verbose=False, allow_writing_files=False,
                                      thread_count=1, random_seed=seed), {
                "model__iterations": [100, 200], "model__depth": [4, 6]
            }, "catboost"
        except ImportError as exc:
            raise ImportError("CatBoost is required for article-faithful runs. Install with: python -m pip install catboost") from exc
    if name == "XGBoost":
        try:
            from xgboost import XGBClassifier
            objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
            kwargs = {"objective": objective, "eval_metric": "logloss" if n_classes == 2 else "mlogloss",
                      "n_jobs": 1, "random_state": seed, "verbosity": 0}
            if n_classes > 2:
                kwargs["num_class"] = n_classes
            return XGBClassifier(**kwargs), {"model__n_estimators": [100, 200], "model__max_depth": [3, 5]}, "xgboost"
        except ImportError as exc:
            raise ImportError("XGBoost is required for article-faithful runs. Install with: python -m pip install xgboost") from exc
    if name == "LightGBM":
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(objective="binary" if n_classes == 2 else "multiclass",
                                  n_estimators=100, n_jobs=1, random_state=seed, verbosity=-1), {
                "model__n_estimators": [100, 200], "model__num_leaves": [15, 31]
            }, "lightgbm"
        except ImportError as exc:
            raise ImportError("LightGBM is required for article-faithful runs. Install with: python -m pip install lightgbm") from exc
    raise ValueError(name)


def make_model(name: str, n_classes: int, seed: int):
    tree = DecisionTreeClassifier(random_state=seed)
    if name == "Bagging":
        return BaggingClassifier(estimator=tree, n_estimators=100, max_samples=0.8,
                                 random_state=seed, n_jobs=1), {
            "model__n_estimators": [50, 100], "model__max_samples": [0.7, 1.0],
            "model__estimator__max_depth": [None, 8]
        }, "scikit-learn"
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=seed), {
            "model__max_depth": [None, 6, 12], "model__min_samples_leaf": [1, 3]
        }, "scikit-learn"
    if name == "Dagging":
        return DaggingClassifier(base_estimator=tree, n_estimators=5, random_state=seed), {
            "model__n_estimators": [5, 10], "model__base_estimator__max_depth": [None, 8]
        }, "custom disjoint aggregation"
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1), {
            "model__n_estimators": [100, 200], "model__max_features": ["sqrt", 0.7]
        }, "scikit-learn"
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=150, random_state=seed, n_jobs=1), {
            "model__n_estimators": [100, 200], "model__max_features": ["sqrt", 0.7]
        }, "scikit-learn"
    if name == "Random Subspace":
        return BaggingClassifier(estimator=tree, n_estimators=100, max_samples=1.0,
                                 max_features=0.7, bootstrap=False,
                                 random_state=seed, n_jobs=1), {
            "model__n_estimators": [50, 100], "model__max_features": [0.5, 0.8]
        }, "scikit-learn feature-subspace ensemble"
    if name == "Classical Boosting":
        return GradientBoostingClassifier(random_state=seed), {
            "model__n_estimators": [50, 100], "model__learning_rate": [0.05, 0.1]
        }, "scikit-learn"
    if name == "AdaBoost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
                                  random_state=seed), {
            "model__n_estimators": [50, 100], "model__learning_rate": [0.5, 1.0]
        }, "scikit-learn"
    if name in {"CatBoost", "XGBoost", "LightGBM"}:
        return _optional_booster(name, n_classes, seed)
    if name == "LogitBoost":
        # scikit-learn's gradient boosting optimises logistic deviance. This is
        # a documented stand-in because a dedicated LogitBoost package is absent.
        return GradientBoostingClassifier(loss="log_loss", random_state=seed), {
            "model__n_estimators": [50, 100], "model__learning_rate": [0.03, 0.1]
        }, "sklearn logistic-deviance boosting proxy"

    base_estimators = [
        ("tree", DecisionTreeClassifier(max_depth=6, random_state=seed)),
        ("rf", RandomForestClassifier(n_estimators=30, max_features="sqrt", random_state=seed, n_jobs=1)),
        ("extra", ExtraTreesClassifier(n_estimators=30, max_features="sqrt", random_state=seed, n_jobs=1)),
        ("ada", AdaBoostClassifier(n_estimators=30, random_state=seed)),
    ]
    lr = LogisticRegression(max_iter=1000, random_state=seed)
    level1 = GroupAwareStackingClassifier(
        estimators=base_estimators, final_estimator=clone(lr), cv=2, random_state=seed
    )
    if name == "Classical Stacking":
        return level1, {"model__final_estimator__C": [0.1, 1.0]}, "scikit-learn stacking"
    level2 = GroupAwareStackingClassifier(
        estimators=[("level1", level1),
                    ("boost", GradientBoostingClassifier(n_estimators=30, random_state=seed)),
                    ("rf", RandomForestClassifier(n_estimators=30, random_state=seed, n_jobs=1))],
        final_estimator=clone(lr), cv=2, random_state=seed,
    )
    if name == "Two-Level Stacking":
        return level2, {"model__final_estimator__C": [0.1, 1.0]}, "nested two-level scikit-learn stacking"
    level3 = GroupAwareStackingClassifier(
        estimators=[("level2", level2),
                    ("extra", ExtraTreesClassifier(n_estimators=30, random_state=seed, n_jobs=1))],
        final_estimator=clone(lr), cv=2, random_state=seed,
    )
    return level3, {"model__final_estimator__C": [0.1, 1.0]}, "nested multi-level scikit-learn stacking"


def metric_values(y_true, y_pred, y_proba, classes, positive_index: int | None = None) -> dict[str, float]:
    if positive_index is None:
        positive_index = len(classes) - 1
    if len(classes) == 2:
        binary_true = (y_true == positive_index).astype(int)
        binary_pred = (y_pred == positive_index).astype(int)
        positive_proba = y_proba[:, positive_index]
        precision = precision_score(binary_true, binary_pred, zero_division=0)
        recall = recall_score(binary_true, binary_pred, zero_division=0)
        f1 = f1_score(binary_true, binary_pred, zero_division=0)
    else:
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
    try:
        if len(classes) == 2:
            result["roc_auc"] = float(roc_auc_score(binary_true, positive_proba))
            result["auprc"] = float(average_precision_score(binary_true, positive_proba))
        else:
            result["roc_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
            result["auprc"] = float(average_precision_score(
                np.eye(len(classes))[y_true], y_proba, average="macro"
            ))
    except (ValueError, IndexError):
        result["roc_auc"] = float("nan")
        result["auprc"] = float("nan")
    return result


def evaluate_dataset(spec: DatasetSpec, model_names: list[str], seed: int, cv_folds: int):
    frame = load_dataset(spec)
    source_rows = int(frame.attrs.get("source_rows", len(frame)))
    rows_excluded_missing_target = int(frame.attrs.get("rows_excluded_missing_target", 0))
    dropped_features = list(frame.attrs.get("dropped_features", []))
    X = frame.drop(columns=[spec.target])
    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(frame[spec.target].astype(str).str.strip())
    if len(y_encoder.classes_) < 2:
        raise ValueError("Classification requires at least two target classes")
    positive_index = None
    if spec.positive_label is not None:
        matches = np.flatnonzero(y_encoder.classes_ == str(spec.positive_label))
        if len(matches) != 1:
            raise ValueError(f"Configured positive label {spec.positive_label!r} not in {list(y_encoder.classes_)}")
        positive_index = int(matches[0])

    # Use the feature row (not the label) as the group key so identical
    # predictors, including any duplicate records with conflicting labels,
    # cannot straddle train/validation/test or CV folds.
    groups = pd.util.hash_pandas_object(X.reset_index(drop=True), index=False).to_numpy()
    outer_splits = _group_stratified_splits(y, groups, 5, seed)
    trainval_idx, test_idx = outer_splits[0]
    X_trainval, X_test = X.iloc[trainval_idx], X.iloc[test_idx]
    y_trainval, y_test = y[trainval_idx], y[test_idx]
    groups_trainval, groups_test = groups[trainval_idx], groups[test_idx]

    validation_splits = _group_stratified_splits(y_trainval, groups_trainval, 4, seed + 1)
    train_idx, val_idx = validation_splits[0]
    X_train, X_val = X_trainval.iloc[train_idx], X_trainval.iloc[val_idx]
    y_train, y_val = y_trainval[train_idx], y_trainval[val_idx]
    groups_train, groups_val = groups_trainval[train_idx], groups_trainval[val_idx]

    group_counts = pd.DataFrame({"target": y_train, "group": groups_train})
    min_class_groups = int(group_counts.groupby("target")["group"].nunique().min())
    folds = min(cv_folds, min_class_groups)
    if folds < 2:
        raise ValueError(f"Too few distinct training groups per class for CV: {min_class_groups}")
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    preprocessor = make_preprocessor(X_train, seed)
    rows = []

    for name in model_names:
        started = time.time()
        estimator, param_grid, implementation = make_model(name, len(y_encoder.classes_), seed)
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", estimator)])
        search = GridSearchCV(pipe, param_grid=param_grid, scoring="accuracy", cv=cv,
                              n_jobs=1, refit=True, error_score="raise", return_train_score=False)
        fit_kwargs = {"groups": groups_train}
        if isinstance(estimator, GroupAwareStackingClassifier):
            fit_kwargs["model__groups"] = groups_train
        search.fit(X_train, y_train, **fit_kwargs)

        val_proba = search.best_estimator_.predict_proba(X_val)
        val_pred = search.best_estimator_.predict(X_val)
        val_metrics = metric_values(y_val, val_pred, val_proba, y_encoder.classes_, positive_index)

        final_model = clone(search.best_estimator_)
        X_trainval_final = pd.concat([X_train, X_val])
        y_trainval_final = np.concatenate([y_train, y_val])
        groups_trainval_final = np.concatenate([groups_train, groups_val])
        final_fit_kwargs = {}
        if isinstance(estimator, GroupAwareStackingClassifier):
            final_fit_kwargs["model__groups"] = groups_trainval_final
        final_model.fit(X_trainval_final, y_trainval_final, **final_fit_kwargs)
        test_proba = final_model.predict_proba(X_test)
        test_pred = final_model.predict(X_test)
        test_metrics = metric_values(y_test, test_pred, test_proba, y_encoder.classes_, positive_index)

        rows.append({
            "article_dataset_id": spec.article_id,
            "dataset": spec.name,
            "source_file": spec.path,
            "target": spec.target,
            "raw_rows": source_rows,
            "rows_used_for_modeling": len(frame),
            "rows_excluded_missing_target": rows_excluded_missing_target,
            "features": X.shape[1],
            "dropped_features": json.dumps(dropped_features),
            "duplicate_feature_groups": int(pd.Series(groups).nunique()),
            "duplicate_feature_rows_kept": int(len(groups) - pd.Series(groups).nunique()),
            "train_rows": len(X_train),
            "validation_rows": len(X_val),
            "test_rows": len(X_test),
            "train_feature_groups": int(pd.Series(groups_train).nunique()),
            "validation_feature_groups": int(pd.Series(groups_val).nunique()),
            "test_feature_groups": int(pd.Series(groups_test).nunique()),
            "classes": json.dumps([str(x) for x in y_encoder.classes_]),
            "positive_label": spec.positive_label or (str(y_encoder.classes_[-1]) if len(y_encoder.classes_) == 2 else "multiclass"),
            "method": name,
            "implementation": implementation,
            "cv_folds": folds,
            "best_cv_accuracy": float(search.best_score_),
            "best_params": json.dumps(search.best_params_, default=str, sort_keys=True),
            "validation_accuracy": val_metrics["accuracy"],
            **test_metrics,
            "test_confusion_matrix": json.dumps(
                confusion_matrix(y_test, test_pred, labels=np.arange(len(y_encoder.classes_))).tolist()
            ),
            "seconds": round(time.time() - started, 3),
        })
    return rows


def build_summaries(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mean_scores = results.groupby("method", as_index=False)[METRICS].mean()
    rpi_rows = []
    best_rows = []
    n_datasets = results["article_dataset_id"].nunique()
    for metric in METRICS:
        table = results.pivot(index="article_dataset_id", columns="method", values=metric)
        minima = table.min(axis=1)
        rpi = (table.sub(minima, axis=0).sum(axis=0) / n_datasets) * 100.0
        rpi_rows.append({"metric": metric, **rpi.to_dict()})
        winners = table.eq(table.max(axis=1), axis=0).sum(axis=0)
        best_rows.append({"metric": metric, **winners.to_dict()})
    return mean_scores, pd.DataFrame(rpi_rows), pd.DataFrame(best_rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the 15-model, 16-dataset article-informed ensemble comparison.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-datasets", type=int, default=None, help="Optional limit for a preview run")
    parser.add_argument("--dataset-ids", default=None, help="Comma-separated article dataset IDs to run, e.g. D7,D11")
    parser.add_argument("--models", default=None, help="Comma-separated subset of method names")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--install-boosters", action="store_true",
                        help="Install missing CatBoost, XGBoost and LightGBM packages before running")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=FutureWarning)
    selected_models = MODEL_NAMES if not args.models else [x.strip() for x in args.models.split(",") if x.strip()]
    unknown = sorted(set(selected_models) - set(MODEL_NAMES))
    if unknown:
        parser.error(f"Unknown models: {unknown}. Available: {MODEL_NAMES}")
    if args.dataset_ids:
        requested_ids = {x.strip().upper() for x in args.dataset_ids.split(",") if x.strip()}
        known_ids = {spec.article_id for spec in DATASETS}
        unknown_ids = sorted(requested_ids - known_ids)
        if unknown_ids:
            parser.error(f"Unknown dataset IDs: {unknown_ids}. Available: {sorted(known_ids)}")
        selected_datasets = [spec for spec in DATASETS if spec.article_id in requested_ids]
    else:
        selected_datasets = DATASETS if args.max_datasets is None else DATASETS[:max(0, args.max_datasets)]
    if not selected_datasets:
        parser.error("No datasets selected")

    booster_modules = {"CatBoost": ("catboost", "catboost"),
                       "XGBoost": ("xgboost", "xgboost"),
                       "LightGBM": ("lightgbm", "lightgbm")}
    needed_boosters = [booster_modules[name] for name in selected_models if name in booster_modules]
    missing_boosters = []
    for module, package in needed_boosters:
        try:
            __import__(module)
        except ImportError:
            missing_boosters.append(package)
    if missing_boosters and args.install_boosters:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing_boosters], check=True)
        missing_boosters = []
        for package in needed_boosters:
            try:
                __import__(package[0])
            except ImportError:
                missing_boosters.append(package[1])
    if missing_boosters:
        parser.error("Required implementations are missing: " + ", ".join(missing_boosters) +
                     ". Run with --install-boosters or install requirements_article.txt. Proxy models are disabled.")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    errors = []
    for index, spec in enumerate(selected_datasets, start=1):
        print(f"[{index}/{len(selected_datasets)}] {spec.article_id} — {spec.name}", flush=True)
        try:
            rows = evaluate_dataset(spec, selected_models, args.seed, args.cv_folds)
            all_rows.extend(rows)
            print(f"  completed {len(rows)} methods", flush=True)
        except Exception as exc:
            errors.append({"article_dataset_id": spec.article_id, "dataset": spec.name,
                           "source_file": spec.path, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)

        # Keep completed dataset rows on disk so long full runs remain recoverable.
        if all_rows:
            pd.DataFrame(all_rows).to_csv(out_dir / "results_by_dataset.csv", index=False)
        pd.DataFrame(errors, columns=["article_dataset_id", "dataset", "source_file", "error"]).to_csv(
            out_dir / "dataset_errors.csv", index=False
        )

    if all_rows:
        results = pd.DataFrame(all_rows)
        results.to_csv(out_dir / "results_by_dataset.csv", index=False)
        means, rpi, best = build_summaries(results)
        means.to_csv(out_dir / "mean_metrics_by_method.csv", index=False)
        rpi.to_csv(out_dir / "relative_performance_index.csv", index=False)
        best.to_csv(out_dir / "best_method_counts.csv", index=False)

    pd.DataFrame(errors, columns=["article_dataset_id", "dataset", "source_file", "error"]).to_csv(
        out_dir / "dataset_errors.csv", index=False
    )
    manifest = {
        "article": ARTICLE_URL,
        "run_seed": args.seed,
        "cv_folds_requested": args.cv_folds,
        "datasets_requested": [x.article_id for x in selected_datasets],
        "models_requested": selected_models,
        "datasets_completed": sorted({r["article_dataset_id"] for r in all_rows}),
        "dataset_errors": errors,
        "split": "stratified group split; approximately 60% train / 20% validation / 20% test; exact feature duplicates stay in one partition",
        "cleaning": "project ModelBasedDataCleaner (KNN numeric imputation, RF categorical imputation) fit inside each CV fold; one-hot encoding and standard scaling fit on fold training rows",
        "rows_excluded_missing_target": {
            r["article_dataset_id"]: r["rows_excluded_missing_target"] for r in all_rows
        },
        "dropped_features_by_dataset": {
            r["article_dataset_id"]: json.loads(r["dropped_features"]) for r in all_rows
        },
        "metrics": METRICS,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                     "scipy": scipy.__version__},
        "notes": [
            "The article does not publish complete split seeds, preprocessing code, or hyperparameter grids; results are a reproducible comparison, not guaranteed exact table replication.",
            "The project KNN numeric and Random Forest categorical imputers are fitted inside each CV fold; columns with no fit-fold missing values use a fold-trained DummyClassifier fallback. Encoding and scaling are fit on that fold's training partition.",
            "The custom nested stackers use two internal group-aware folds and 30-tree base ensembles; RF categorical imputation uses 25 trees. The article does not specify these settings.",
            "This run uses duplicate-group-safe partitions and excludes D7 post-diagnosis predictors, so its scores are not a bit-for-bit reproduction of the article's experiment.",
            "CatBoost, XGBoost and LightGBM must be installed and run as their real implementations; proxy models are disabled.",
            "Binary precision/recall/F1 use the configured positive label; multiclass precision/recall/F1 are weighted. Multiclass ROC-AUC and AUPRC use macro one-vs-rest.",
            "D7 is treated as a pre-diagnosis cancer-risk task; tumor/diagnostic findings, stage, treatment, prognosis, and post-diagnosis timing fields are excluded.",
            "Exact feature duplicates are grouped by predictor values and kept within one split, including the internal folds used by stacking estimators.",
        ],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed {len(manifest['datasets_completed'])}/{len(selected_datasets)} datasets; outputs: {out_dir}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
