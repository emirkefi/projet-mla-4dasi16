"""
Advanced Gradient Boosting Benchmark Module (XGBoost, LightGBM, CatBoost)
=========================================================================
Role: Advanced Boosting Specialist

What this module does:
1. Loads all cleaned & preprocessed datasets via `UniversalDatasetPipeline`.
2. Instantiates XGBoost (required), LightGBM, and CatBoost with matched,
   reproducible hyperparameters and balanced class weighting for both binary
   and multi-class clinical tasks.
3. Evaluates every model using:
   - 5-Fold Stratified Cross-Validation (with fold-local preprocessing to guarantee
     zero data leakage across folds) for robust performance estimates & statistical
     rank testing (Friedman / Nemenyi).
   - Holdout Test Evaluation (on the pipeline's cleaned 80/20 split) for exact
     Confusion Matrices, ROC curves, and per-sample inference latency.
4. Tracks exact CPU wall-clock training and inference execution times (in ms) under
   single-threaded execution (`n_jobs=1` / `thread_count=1`) for fair benchmarking.
5. Exports standardized CSV & JSON artifacts into `./results/` so teammates' model
   results (e.g., Logistic Regression, SVM, Random Forest, MLP) can be merged directly
   into `statistical_analysis.py` for Section 7.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from pipeline import UniversalDatasetPipeline

# Silence verbose internal convergence/deprecations while keeping our own status logs clean
warnings.filterwarnings("ignore")


# =============================================================================
# 1. HUMAN-READABLE DISPLAY NAMES FOR CLEAN TABLES & FIGURES
# =============================================================================
DISPLAY_NAMES = {
    "archive_3__diabetes": "Pima Diabetes",
    "archive_4__diabetes_dataset__2019": "Diabetes (2019)",
    "archive_5__kidney_disease": "CKD (Full)",
    "archive_6__new_model": "CKD (Subset)",
    "archive_7__kidney-stone-dataset": "Kidney Stone",
    "dermatology__dermatology": "Dermatology",
    "diabetic+retinopathy+debrecen__messidor_features": "Diabetic Retinopathy",
    "early+stage+diabetes+risk+prediction+dataset__diabetes_data_upload": "Early Diabetes Risk",
    "heart+disease__processed.cleveland": "Heart (Cleveland)",
    "heart+disease__processed.hungarian": "Heart (Hungarian)",
    "heart+disease__processed.switzerland": "Heart (Switzerland)",
    "heart+disease__processed.va": "Heart (VA)",
    "heart+failure+clinical+records__heart_failure_clinical_records_dataset": "Heart Failure",
    "ilpd+indian+liver+patient+dataset__Indian Liver Patient Dataset (ILPD)": "ILPD Liver",
    "liver+disorders__bupa": "BUPA Liver",
}


def format_dataset_name(dataset_key: str) -> str:
    """Maps a pipeline dataset key to a compact label for plots & tables (auto-formats new datasets)."""
    if dataset_key in DISPLAY_NAMES:
        return DISPLAY_NAMES[dataset_key]
    # Clean fallback for any newly dropped-in dataset (e.g. Dataset #16)
    return dataset_key.split("__")[-1].replace("_", " ").replace("-", " ").title()


# =============================================================================
# 2. MATCHED BOOSTING MODEL FACTORY (BINARY & MULTI-CLASS SAFE)
# =============================================================================
def build_boosting_models(n_classes: int, random_state: int = 42) -> dict:
    """
    Constructs XGBoost, LightGBM, and CatBoost classifiers with matched core capacity
    (200 trees, depth 5, learning rate 0.05) and balanced class weighting so comparisons
    of accuracy, F1, AUC, and runtime are fair across binary and multi-class tasks.
    """
    is_multiclass = n_classes > 2

    # --- 1. XGBoost (Required) ---
    # Class imbalance is handled via `compute_sample_weight("balanced", y_train)` at fit time
    # so both binary AND multi-class tasks receive exact inverse-frequency weighting.
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob" if is_multiclass else "binary:logistic",
        eval_metric="mlogloss" if is_multiclass else "logloss",
        random_state=random_state,
        n_jobs=1,          # Single-threaded for fair, deterministic CPU timing
        verbosity=0,
    )

    # --- 2. LightGBM ---
    # `min_child_samples=5` prevents under-splitting on small clinical datasets (e.g., 68-row Kidney Stone).
    lgbm = LGBMClassifier(
        n_estimators=200,
        max_depth=5,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=5,
        objective="multiclass" if is_multiclass else "binary",
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,          # Single-threaded for fair, deterministic CPU timing
        verbosity=-1,
    )

    # --- 3. CatBoost ---
    # `allow_writing_files=False` prevents CatBoost from creating a clutter `catboost_info/` folder.
    cat = CatBoostClassifier(
        iterations=200,
        depth=5,
        learning_rate=0.05,
        loss_function="MultiClass" if is_multiclass else "Logloss",
        auto_class_weights="Balanced",
        random_seed=random_state,
        thread_count=1,    # Single-threaded for fair, deterministic CPU timing
        verbose=0,
        allow_writing_files=False,
    )

    return {
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "CatBoost": cat,
    }


# =============================================================================
# 3. SAFE METRIC & PROBABILITY HELPERS
# =============================================================================
def _fit_predict_timed(
    model_name: str,
    estimator,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Fits a fresh clone of `estimator` on (X_tr, y_tr), predicts labels & probabilities on X_ev,
    and returns (y_pred, y_proba, train_time_ms, infer_time_ms).
    """
    clf = clone(estimator)

    # Compute balanced sample weights for XGBoost (LightGBM & CatBoost handle class weights natively)
    fit_kwargs = {}
    if model_name == "XGBoost":
        fit_kwargs["sample_weight"] = compute_sample_weight(class_weight="balanced", y=y_tr)

    # --- Measure wall-clock training time ---
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr, **fit_kwargs)
    train_time_ms = (time.perf_counter() - t0) * 1000.0

    # --- Measure wall-clock inference time (probability prediction + class argmax) ---
    t1 = time.perf_counter()
    y_proba = np.asarray(clf.predict_proba(X_ev), dtype=float)
    # Derive predicted class directly from probabilities (consistent across all 3 libraries
    # and avoids CatBoost returning a (N, 1) 2D array from `.predict()`).
    y_pred = np.argmax(y_proba, axis=1).astype(int)
    infer_time_ms = (time.perf_counter() - t1) * 1000.0

    return y_pred, y_proba, train_time_ms, infer_time_ms


def _compute_roc_auc_safe(y_true: np.ndarray, y_proba: np.ndarray, n_classes: int) -> float:
    """Computes binary ROC-AUC or Macro One-vs-Rest ROC-AUC safely across folds."""
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, y_proba[:, 1]))
        return float(
            roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="macro",
                labels=list(range(n_classes)),
            )
        )
    except ValueError:
        # Rare fallback if an evaluation fold is missing one class
        return float("nan")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, n_classes: int) -> dict:
    """Computes a comprehensive classification metric suite aligned with imbalanced clinical benchmarks."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": _compute_roc_auc_safe(y_true, y_proba, n_classes),
    }


# =============================================================================
# 4. FULL BENCHMARK RUNNER (STRATIFIED K-FOLD CV + HOLDOUT EVALUATION)
# =============================================================================
def run_boosting_benchmark(
    n_splits: int = 5,
    random_state: int = 42,
    results_dir: str = "results",
) -> tuple[pd.DataFrame, dict]:
    """
    Runs XGBoost, LightGBM, and CatBoost across every dataset discovered by
    `UniversalDatasetPipeline`, saving standardized metrics and holdout predictions.
    """
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all datasets (reuse existing cleaned_datasets/ without overwriting unless desired)
    pipeline = UniversalDatasetPipeline(
        deduplicate=True,
        aberrant_action="drop",
        contamination=0.05,
        save_cleaned_copies=False,   # Copies already generated by pipeline.py
    )
    datasets = pipeline.load_all(test_size=0.2, random_state=random_state)

    result_rows: list[dict] = []
    predictions_store: dict[str, dict] = {}

    print(f"\n{'=' * 95}")
    print(f"RUNNING ADVANCED BOOSTING BENCHMARK (XGBoost, LightGBM, CatBoost) ON {len(datasets)} DATASETS")
    print(f"{'=' * 95}\n")

    for dataset_key, bundle in datasets.items():
        display_name = format_dataset_name(dataset_key)
        meta = bundle["metadata"]
        n_classes = meta["n_classes"]
        class_names = [str(c) for c in bundle["classes"]]

        # Unfitted pre-split clean DataFrame & preprocessor for leak-free Stratified K-Fold CV
        X_raw: pd.DataFrame = bundle["X_raw"]
        y_raw: np.ndarray = bundle["y_raw"]
        unfitted_prep = bundle["unfitted_preprocessor"]

        # Holdout split (already model-cleaned, imputed, scaled & encoded by pipeline.py)
        X_train_ho: np.ndarray = bundle["X_train"]
        y_train_ho: np.ndarray = bundle["y_train"]
        X_test_ho: np.ndarray = bundle["X_test"]
        y_test_ho: np.ndarray = bundle["y_test"]

        # Bound CV folds to the smallest class count (e.g., Switzerland class 4 has 5 samples -> 5 folds)
        min_cls_count = int(pd.Series(y_raw).value_counts().min())
        actual_splits = max(2, min(n_splits, min_cls_count))
        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)

        # Precompute leak-free fold matrices once so all 3 boosting models see IDENTICAL fold features
        cv_folds = []
        for tr_idx, val_idx in skf.split(X_raw, y_raw):
            fold_prep = clone(unfitted_prep)
            X_tr_f = fold_prep.fit_transform(X_raw.iloc[tr_idx])
            X_val_f = fold_prep.transform(X_raw.iloc[val_idx])
            cv_folds.append((X_tr_f, y_raw[tr_idx], X_val_f, y_raw[val_idx]))

        models = build_boosting_models(n_classes=n_classes, random_state=random_state)

        # Prepare per-dataset prediction container for Confusion Matrices & ROC curves
        predictions_store[dataset_key] = {
            "display_name": display_name,
            "n_classes": n_classes,
            "class_names": class_names,
            "y_test": y_test_ho.tolist(),
            "models": {},
        }

        print(f"[{display_name:<22}] (rows={len(y_raw):>4}, feats={X_train_ho.shape[1]:>2}, "
              f"classes={n_classes}, {actual_splits}-fold CV)")

        for model_name, estimator in models.items():
            # --- Part A: Leak-Free Stratified K-Fold Cross-Validation ---
            fold_metrics = []
            fold_train_ms = []
            fold_infer_ms = []

            for X_tr_f, y_tr_f, X_val_f, y_val_f in cv_folds:
                y_pred_f, y_proba_f, tr_ms, inf_ms = _fit_predict_timed(
                    model_name, estimator, X_tr_f, y_tr_f, X_val_f
                )
                fold_metrics.append(_compute_metrics(y_val_f, y_pred_f, y_proba_f, n_classes))
                fold_train_ms.append(tr_ms)
                fold_infer_ms.append(inf_ms)

            # Aggregate CV means and standard deviations across folds
            cv_acc_mean = float(np.nanmean([m["accuracy"] for m in fold_metrics]))
            cv_acc_std = float(np.nanstd([m["accuracy"] for m in fold_metrics]))
            cv_bacc_mean = float(np.nanmean([m["balanced_accuracy"] for m in fold_metrics]))
            cv_bacc_std = float(np.nanstd([m["balanced_accuracy"] for m in fold_metrics]))
            cv_f1_mean = float(np.nanmean([m["macro_f1"] for m in fold_metrics]))
            cv_f1_std = float(np.nanstd([m["macro_f1"] for m in fold_metrics]))
            cv_wf1_mean = float(np.nanmean([m["weighted_f1"] for m in fold_metrics]))
            cv_auc_mean = float(np.nanmean([m["roc_auc"] for m in fold_metrics]))
            cv_auc_std = float(np.nanstd([m["roc_auc"] for m in fold_metrics]))

            # --- Part B: Holdout Test Set Evaluation (for Confusion Matrices, ROC, & Timing) ---
            y_pred_ho, y_proba_ho, ho_train_ms, ho_infer_ms = _fit_predict_timed(
                model_name, estimator, X_train_ho, y_train_ho, X_test_ho
            )
            ho_metrics = _compute_metrics(y_test_ho, y_pred_ho, y_proba_ho, n_classes)
            infer_ms_per_1k = (ho_infer_ms / max(len(y_test_ho), 1)) * 1000.0
            cm = confusion_matrix(y_test_ho, y_pred_ho, labels=list(range(n_classes)))

            # Store holdout predictions & probabilities for plotting
            predictions_store[dataset_key]["models"][model_name] = {
                "y_pred": y_pred_ho.tolist(),
                "y_proba": np.round(y_proba_ho, 6).tolist(),
                "confusion_matrix": cm.tolist(),
                "holdout_macro_f1": round(ho_metrics["macro_f1"], 4),
                "holdout_roc_auc": round(ho_metrics["roc_auc"], 4),
            }

            # Append standardized benchmark row (schema compatible with teammate result CSVs)
            result_rows.append({
                "dataset_key": dataset_key,
                "dataset": display_name,
                "model": model_name,
                "model_family": "Gradient Boosting",
                "n_samples": len(y_raw),
                "n_features": X_train_ho.shape[1],
                "n_classes": n_classes,
                "imbalance_ratio": meta["imbalance_ratio"],
                "cv_folds": actual_splits,
                "cv_accuracy_mean": round(cv_acc_mean, 4),
                "cv_accuracy_std": round(cv_acc_std, 4),
                "cv_balanced_acc_mean": round(cv_bacc_mean, 4),
                "cv_balanced_acc_std": round(cv_bacc_std, 4),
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
                f"   -> {model_name:<9} | CV F1: {cv_f1_mean:.4f}±{cv_f1_std:.3f} | "
                f"CV AUC: {cv_auc_mean:.4f} | CV Acc: {cv_acc_mean:.4f} | "
                f"Train: {ho_train_ms:>7.1f} ms | Infer: {ho_infer_ms:>6.2f} ms"
            )

    # Save standardized benchmark table & predictions artifact
    results_df = pd.DataFrame(result_rows)
    csv_path = out_dir / "boosting_results.csv"
    json_path = out_dir / "boosting_predictions.json"
    results_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(predictions_store, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved metrics table to:      {csv_path}")
    print(f"[DONE] Saved holdout predictions to: {json_path}")
    return results_df, predictions_store


if __name__ == "__main__":
    run_boosting_benchmark(n_splits=5, random_state=42, results_dir="results")
