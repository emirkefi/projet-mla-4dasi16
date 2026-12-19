"""
Bagging & Random Forest Benchmark Module (Student 3)
====================================================
Role: Bagging & Random Forest Specialist

Implements:
  - Decision Tree (baseline single learner)
  - Bagging Classifier (Bootstrap Aggregating)
  - Random Forest
  - Extra Trees (Extremely Randomized Trees)

Evaluates all 4 models across all cleaned datasets using the exact same
leak-free 5-fold Stratified Cross-Validation protocol, 80/20 holdout split,
balanced class weighting, and single-threaded CPU timing (`n_jobs=1`) as
`boosting_models.py` and `classic_boosting_models.py`.

Outputs:
  - results/bagging_results.csv
  - results/bagging_predictions.json
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from boosting_models import DISPLAY_NAMES, format_dataset_name
from pipeline import UniversalDatasetPipeline

warnings.filterwarnings("ignore")


def build_bagging_models(random_state: int = 42) -> dict:
    """
    Constructs Decision Tree baseline and variance-reducing Bagging ensembles
    with matched ensemble capacity (200 trees) and balanced class weighting.
    """
    dt = DecisionTreeClassifier(
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
    )

    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
        ),
        n_estimators=200,
        max_samples=0.8,
        max_features=1.0,
        bootstrap=True,
        random_state=random_state,
        n_jobs=1,
    )

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )

    et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )

    return {
        "Decision Tree": dt,
        "Bagging": bagging,
        "Random Forest": rf,
        "Extra Trees": et,
    }


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    n_classes: int,
) -> dict:
    """Computes unified classification metrics (binary and multi-class safe)."""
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
    """Ensures predicted probabilities always have shape (n_samples, n_classes)."""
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
    """Fits a cloned estimator and measures exact wall-clock train & inference ms."""
    model = clone(estimator)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_proba = _align_proba(model, model.predict_proba(X_test), n_classes)
    y_pred = np.argmax(y_proba, axis=1)
    infer_ms = (time.perf_counter() - t1) * 1000.0

    return y_pred, y_proba, train_ms, infer_ms


def run_bagging_benchmark(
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
    predictions_store: dict[str, dict] = {}

    print(f"\n{'=' * 95}")
    print(f"RUNNING BAGGING & RANDOM FOREST BENCHMARK ON {len(datasets)} DATASETS")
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
        for tr_idx, val_idx in skf.split(X_raw, y_raw):
            fold_prep = clone(unfitted_prep)
            X_tr_f = fold_prep.fit_transform(X_raw.iloc[tr_idx])
            X_val_f = fold_prep.transform(X_raw.iloc[val_idx])
            cv_folds.append((X_tr_f, y_raw[tr_idx], X_val_f, y_raw[val_idx]))

        models = build_bagging_models(random_state=random_state)

        predictions_store[dataset_key] = {
            "display_name": display_name,
            "n_classes": n_classes,
            "class_names": class_names,
            "y_test": y_test_ho.tolist(),
            "models": {},
        }

        print(
            f"[{display_name:<22}] (rows={len(y_raw):>4}, feats={X_train_ho.shape[1]:>2}, "
            f"classes={n_classes}, {actual_splits}-fold CV)"
        )

        for model_name, estimator in models.items():
            fold_metrics = []
            fold_train_ms = []
            fold_infer_ms = []

            for X_tr_f, y_tr_f, X_val_f, y_val_f in cv_folds:
                y_pred_f, y_proba_f, tr_ms, inf_ms = _fit_predict_timed(
                    estimator, X_tr_f, y_tr_f, X_val_f, n_classes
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

            y_pred_ho, y_proba_ho, ho_train_ms, ho_infer_ms = _fit_predict_timed(
                estimator, X_train_ho, y_train_ho, X_test_ho, n_classes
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

            family = "Baseline Tree" if model_name == "Decision Tree" else "Bagging"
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
                f"Train: {ho_train_ms:>7.1f} ms | Infer: {ho_infer_ms:>6.2f} ms"
            )

    results_df = pd.DataFrame(result_rows)
    csv_path = out_dir / "bagging_results.csv"
    json_path = out_dir / "bagging_predictions.json"
    results_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(predictions_store, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved metrics table to:       {csv_path}")
    print(f"[DONE] Saved holdout predictions to: {json_path}")
    return results_df, predictions_store


if __name__ == "__main__":
    run_bagging_benchmark(n_splits=5, random_state=42, results_dir="results")
