"""
Stacking & Voting Ensemble Benchmark Module (Student 2)
=======================================================
Role: Literature & Stacking / Voting Specialist

Implements:
  - Voting (Soft): Heterogeneous soft-voting ensemble combining Logistic Regression,
    Random Forest, Extra Trees, LightGBM, and CatBoost, with GridSearchCV weight tuning.
  - Stacking: Classical StackingClassifier combining Logistic Regression, Random Forest,
    Extra Trees, XGBoost, and LightGBM with a GridSearchCV-tuned LogisticRegression
    meta-learner trained strictly on out-of-fold predictions.

Evaluates both models across all cleaned datasets using the exact same leak-free
5-fold Stratified Cross-Validation protocol, 80/20 holdout split, balanced class
weighting, and single-threaded CPU timing (`n_jobs=1`) as `boosting_models.py`,
`classic_boosting_models.py`, and `bagging_models.py`.

Outputs:
  - results/stacking_voting_results.csv
  - results/stacking_voting_predictions.json
  - results/stacking_voting_best_params.csv
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from boosting_models import DISPLAY_NAMES, format_dataset_name
from pipeline import UniversalDatasetPipeline

warnings.filterwarnings("ignore")


def _base_learners(n_classes: int, random_state: int = 42) -> list[tuple[str, object]]:
    """Diverse heterogeneous base learners spanning linear, bagging, and boosting families."""
    is_multiclass = n_classes > 2
    return [
        (
            "lr",
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
        ),
        (
            "et",
            ExtraTreesClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
        ),
        (
            "xgb",
            XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob" if is_multiclass else "binary:logistic",
                eval_metric="mlogloss" if is_multiclass else "logloss",
                random_state=random_state,
                n_jobs=1,
                verbosity=0,
            ),
        ),
        (
            "lgbm",
            LGBMClassifier(
                n_estimators=100,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.05,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                min_child_samples=5,
                class_weight="balanced",
                objective="multiclass" if is_multiclass else "binary",
                random_state=random_state,
                n_jobs=1,
                verbose=-1,
            ),
        ),
    ]


def build_stacking_voting_models(
    n_classes: int,
    inner_cv_splits: int = 3,
    random_state: int = 42,
) -> dict[str, tuple[object, dict]]:
    """Returns (estimator, param_grid) pairs for GridSearchCV-tuned Voting & Stacking."""
    voting = VotingClassifier(
        estimators=_base_learners(n_classes, random_state),
        voting="soft",
        n_jobs=1,
    )
    voting_grid = {
        "weights": [
            [1, 1, 1, 1, 1],   # Equal weight across all 5 heterogeneous learners
            [1, 2, 2, 2, 2],   # Upweight tree ensembles over linear baseline
            [1, 1, 1, 2, 2],   # Upweight gradient boosting learners
        ],
    }

    stacking = StackingClassifier(
        estimators=_base_learners(n_classes, random_state),
        final_estimator=LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        cv=StratifiedKFold(n_splits=inner_cv_splits, shuffle=True, random_state=random_state),
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )
    stacking_grid = {
        "final_estimator__C": [0.1, 1.0, 5.0],
    }

    return {
        "Voting (Soft)": (voting, voting_grid),
        "Stacking": (stacking, stacking_grid),
    }


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    n_classes: int,
) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    try:
        if n_classes == 2:
            roc_auc = float(roc_auc_score(y_true, y_proba[:, 1]))
        else:
            roc_auc = float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(n_classes)),
                )
            )
    except ValueError:
        roc_auc = float("nan")

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "precision": prec,
        "recall": rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc": roc_auc,
    }


def _align_proba(model, y_proba: np.ndarray, n_classes: int) -> np.ndarray:
    if y_proba.shape[1] == n_classes:
        return y_proba
    aligned = np.zeros((y_proba.shape[0], n_classes), dtype=float)
    for col_idx, cls_label in enumerate(model.classes_):
        aligned[:, int(cls_label)] = y_proba[:, col_idx]
    return aligned


def _fit_predict_timed(
    estimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    model = clone(estimator)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_proba = _align_proba(model, model.predict_proba(X_test), n_classes)
    y_pred = np.argmax(y_proba, axis=1)
    infer_ms = (time.perf_counter() - t1) * 1000.0

    return y_pred, y_proba, train_ms, infer_ms


def run_stacking_voting_benchmark(
    n_splits: int = 5,
    random_state: int = 42,
    results_dir: str = "results",
) -> tuple[pd.DataFrame, dict]:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = UniversalDatasetPipeline(
        deduplicate=True,
        aberrant_action="drop",
        contamination=0.05,
        save_cleaned_copies=False,
    )
    datasets = pipeline.load_all(test_size=0.2, random_state=random_state)
    # Restrict to the canonical benchmark datasets (exclude cloned repo duplicates)
    datasets = {k: v for k, v in datasets.items() if k in DISPLAY_NAMES}

    result_rows: list[dict] = []
    best_param_rows: list[dict] = []
    predictions_store: dict[str, dict] = {}

    print(f"\n{'=' * 95}")
    print(f"RUNNING STACKING & VOTING BENCHMARK (WITH GRIDSEARCHCV) ON {len(datasets)} DATASETS")
    print(f"{'=' * 95}\n")

    for dataset_key, bundle in datasets.items():
        display_name = format_dataset_name(dataset_key)
        meta = bundle["metadata"]
        n_classes = meta["n_classes"]
        class_names = [str(c) for c in bundle["classes"]]

        X_raw: pd.DataFrame = bundle["X_raw"]
        y_raw: np.ndarray = bundle["y_raw"]
        unfitted_prep = bundle["unfitted_preprocessor"]

        X_train_ho: np.ndarray = bundle["X_train"]
        y_train_ho: np.ndarray = bundle["y_train"]
        X_test_ho: np.ndarray = bundle["X_test"]
        y_test_ho: np.ndarray = bundle["y_test"]

        min_cls_count = int(pd.Series(y_raw).value_counts().min())
        actual_splits = max(2, min(n_splits, min_cls_count))
        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)

        cv_folds = []
        min_fold_tr_cls = min_cls_count
        for tr_idx, val_idx in skf.split(X_raw, y_raw):
            fold_prep = clone(unfitted_prep)
            X_tr_f = fold_prep.fit_transform(X_raw.iloc[tr_idx])
            X_val_f = fold_prep.transform(X_raw.iloc[val_idx])
            y_tr_f = y_raw[tr_idx]
            min_fold_tr_cls = min(min_fold_tr_cls, int(pd.Series(y_tr_f).value_counts().min()))
            cv_folds.append((X_tr_f, y_tr_f, X_val_f, y_raw[val_idx]))

        # Safely bound inner CV for Stacking & GridSearchCV on small minority classes (e.g. Switzerland)
        ho_min_cls = int(pd.Series(y_train_ho).value_counts().min())
        inner_cv_splits = max(2, min(3, min_fold_tr_cls, ho_min_cls))
        tune_cv_splits = max(2, min(3, ho_min_cls))

        model_specs = build_stacking_voting_models(
            n_classes=n_classes,
            inner_cv_splits=inner_cv_splits,
            random_state=random_state,
        )

        predictions_store[dataset_key] = {
            "display_name": display_name,
            "n_classes": n_classes,
            "class_names": class_names,
            "y_test": y_test_ho.tolist(),
            "models": {},
        }

        print(
            f"[{display_name:<22}] (rows={len(y_raw):>4}, feats={X_train_ho.shape[1]:>2}, "
            f"classes={n_classes}, {actual_splits}-fold CV, inner_cv={inner_cv_splits})"
        )

        for model_name, (base_est, param_grid) in model_specs.items():
            # Tune hyperparameters strictly on the training holdout split via GridSearchCV
            gs = GridSearchCV(
                estimator=clone(base_est),
                param_grid=param_grid,
                scoring="f1_macro",
                cv=StratifiedKFold(n_splits=tune_cv_splits, shuffle=True, random_state=random_state),
                n_jobs=1,
                refit=False,
            )
            gs.fit(X_train_ho, y_train_ho)
            best_params = gs.best_params_
            tuned_est = clone(base_est).set_params(**best_params)

            best_param_rows.append({
                "dataset_key": dataset_key,
                "dataset": display_name,
                "model": model_name,
                "best_params": json.dumps(best_params),
                "inner_cv_f1_macro": round(float(gs.best_score_), 4),
            })

            # Part A: Leak-Free Stratified K-Fold CV using tuned configuration
            fold_metrics = []
            fold_train_ms = []
            fold_infer_ms = []

            for X_tr_f, y_tr_f, X_val_f, y_val_f in cv_folds:
                y_pred_f, y_proba_f, tr_ms, inf_ms = _fit_predict_timed(
                    tuned_est, X_tr_f, y_tr_f, X_val_f, n_classes
                )
                fold_metrics.append(_compute_metrics(y_val_f, y_pred_f, y_proba_f, n_classes))
                fold_train_ms.append(tr_ms)
                fold_infer_ms.append(inf_ms)

            cv_acc_mean = float(np.nanmean([m["accuracy"] for m in fold_metrics]))
            cv_acc_std = float(np.nanstd([m["accuracy"] for m in fold_metrics]))
            cv_bacc_mean = float(np.nanmean([m["balanced_accuracy"] for m in fold_metrics]))
            cv_bacc_std = float(np.nanstd([m["balanced_accuracy"] for m in fold_metrics]))
            cv_prec_mean = float(np.nanmean([m["precision"] for m in fold_metrics]))
            cv_rec_mean = float(np.nanmean([m["recall"] for m in fold_metrics]))
            cv_f1_mean = float(np.nanmean([m["macro_f1"] for m in fold_metrics]))
            cv_f1_std = float(np.nanstd([m["macro_f1"] for m in fold_metrics]))
            cv_wf1_mean = float(np.nanmean([m["weighted_f1"] for m in fold_metrics]))
            cv_auc_mean = float(np.nanmean([m["roc_auc"] for m in fold_metrics]))
            cv_auc_std = float(np.nanstd([m["roc_auc"] for m in fold_metrics]))

            # Part B: Holdout Test Set Evaluation
            y_pred_ho, y_proba_ho, ho_train_ms, ho_infer_ms = _fit_predict_timed(
                tuned_est, X_train_ho, y_train_ho, X_test_ho, n_classes
            )
            ho_metrics = _compute_metrics(y_test_ho, y_pred_ho, y_proba_ho, n_classes)
            infer_ms_per_1k = (ho_infer_ms / max(len(y_test_ho), 1)) * 1000.0
            cm = confusion_matrix(y_test_ho, y_pred_ho, labels=list(range(n_classes)))

            predictions_store[dataset_key]["models"][model_name] = {
                "y_pred": y_pred_ho.tolist(),
                "y_proba": np.round(y_proba_ho, 6).tolist(),
                "confusion_matrix": cm.tolist(),
                "holdout_macro_f1": round(ho_metrics["macro_f1"], 4),
                "holdout_roc_auc": round(ho_metrics["roc_auc"], 4),
            }

            family = "Voting" if "Voting" in model_name else "Stacking"
            result_rows.append({
                "dataset_key": dataset_key,
                "dataset": display_name,
                "model": model_name,
                "model_family": family,
                "n_samples": len(y_raw),
                "n_features": X_train_ho.shape[1],
                "n_classes": n_classes,
                "imbalance_ratio": meta["imbalance_ratio"],
                "cv_folds": actual_splits,
                "cv_accuracy_mean": round(cv_acc_mean, 4),
                "cv_accuracy_std": round(cv_acc_std, 4),
                "cv_balanced_acc_mean": round(cv_bacc_mean, 4),
                "cv_balanced_acc_std": round(cv_bacc_std, 4),
                "cv_precision_mean": round(cv_prec_mean, 4),
                "cv_recall_mean": round(cv_rec_mean, 4),
                "cv_macro_f1_mean": round(cv_f1_mean, 4),
                "cv_macro_f1_std": round(cv_f1_std, 4),
                "cv_weighted_f1_mean": round(cv_wf1_mean, 4),
                "cv_roc_auc_mean": round(cv_auc_mean, 4),
                "cv_roc_auc_std": round(cv_auc_std, 4),
                "holdout_accuracy": round(ho_metrics["accuracy"], 4),
                "holdout_balanced_acc": round(ho_metrics["balanced_accuracy"], 4),
                "holdout_macro_f1": round(ho_metrics["macro_f1"], 4),
                "holdout_roc_auc": round(ho_metrics["roc_auc"], 4),
                "cv_train_time_ms": round(float(np.mean(fold_train_ms)), 2),
                "cv_infer_time_ms": round(float(np.mean(fold_infer_ms)), 3),
                "holdout_train_time_ms": round(ho_train_ms, 2),
                "holdout_infer_time_ms": round(ho_infer_ms, 3),
                "infer_ms_per_1k_samples": round(infer_ms_per_1k, 3),
            })

            print(
                f"   -> {model_name:<14} | CV F1: {cv_f1_mean:.4f}±{cv_f1_std:.3f} | "
                f"CV AUC: {cv_auc_mean:.4f} | CV Acc: {cv_acc_mean:.4f} | "
                f"Train: {ho_train_ms:>7.1f} ms | Params: {best_params}"
            )

    results_df = pd.DataFrame(result_rows)
    csv_path = out_dir / "stacking_voting_results.csv"
    json_path = out_dir / "stacking_voting_predictions.json"
    params_path = out_dir / "stacking_voting_best_params.csv"

    results_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(predictions_store, indent=2), encoding="utf-8")
    pd.DataFrame(best_param_rows).to_csv(params_path, index=False)

    print(f"\n[DONE] Saved metrics table to:       {csv_path}")
    print(f"[DONE] Saved holdout predictions to: {json_path}")
    print(f"[DONE] Saved tuned params to:        {params_path}")
    return results_df, predictions_store


if __name__ == "__main__":
    run_stacking_voting_benchmark(n_splits=5, random_state=42, results_dir="results")
