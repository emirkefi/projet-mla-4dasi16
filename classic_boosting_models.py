"""
Classic Boosting Benchmark Module (AdaBoost & Gradient Boosting / GBM)
======================================================================
Role: Boosting Specialist (AdaBoost & Gradient Boosting)

What this module does:
1. Loads all cleaned & preprocessed datasets via `UniversalDatasetPipeline`.
2. Implements a zero-dependency, multi-class-safe, adaptive-k SMOTE oversampler
   (`AdaptiveSMOTE`) alongside inverse-frequency balanced class weights so every
   imbalanced clinical dataset is handled strictly inside training folds (zero
   synthetic leakage into validation or test partitions).
3. Tunes AdaBoost (`AdaBoostClassifier`) and standard Gradient Boosting
   (`GradientBoostingClassifier`, i.e., GBM) over documented hyperparameter grids
   using inner 3-fold Stratified Cross-Validation (optimizing Macro-F1), including
   selecting between SMOTE oversampling and balanced class weighting per dataset.
4. Evaluates each tuned model using:
   - 5-Fold Stratified Cross-Validation (with fold-local preprocessing AND fold-local
     SMOTE / class weighting to guarantee zero data leakage).
   - Holdout Test Evaluation (on the pipeline's cleaned 80/20 split) with exact
     single-threaded wall-clock training and inference timing (`time.perf_counter()`).
5. Saves standardized outputs to:
   - `results/classic_boosting_results.csv`      (auto-merged by `statistical_analysis.py`)
   - `results/classic_boosting_predictions.json` (auto-merged for ROC & Confusion Matrices)
   - `results/classic_boosting_best_params.csv`  (per-dataset selected hyperparameters)
"""

import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from pipeline import UniversalDatasetPipeline
from boosting_models import format_dataset_name

warnings.filterwarnings("ignore")


# =============================================================================
# 1. MULTI-CLASS ADAPTIVE-K SMOTE (ZERO EXTERNAL DEPENDENCIES, LEAK-FREE)
# =============================================================================
class AdaptiveSMOTE:
    """
    Pure-NumPy + scikit-learn implementation of Synthetic Minority Over-sampling
    Technique (Chawla et al., 2002) with automatic neighbor adaptation:

    - Works for both binary and multi-class classification (oversamples every
      minority class up to the majority class count).
    - Automatically sets `k_neighbors = min(k_max, n_minority - 1)` per class so
      tiny minority classes (e.g., Switzerland class 4 with 4 training samples)
      never trigger a k-NN ValueError.
    - MUST be called strictly on training folds only (never on validation/test).
    """

    def __init__(self, k_max: int = 5, random_state: int = 42):
        self.k_max = k_max
        self.random_state = random_state

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Generates synthetic minority samples along k-NN line segments in feature space."""
        rng = np.random.default_rng(self.random_state)
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)

        classes, counts = np.unique(y_arr, return_counts=True)
        target_count = int(counts.max())

        X_parts = [X_arr]
        y_parts = [y_arr]

        for cls, cnt in zip(classes, counts):
            n_needed = target_count - int(cnt)
            if n_needed <= 0 or cnt < 2:
                # Skip majority class or degenerate 1-sample classes
                continue

            X_min = X_arr[y_arr == cls]
            # Adapt neighborhood size k safely to the available minority samples
            k_eff = min(self.k_max, int(cnt) - 1)
            nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean")
            nn.fit(X_min)
            # First neighbor (index 0) is the point itself; take indices 1..k_eff
            neighbors = nn.kneighbors(X_min, return_distance=False)[:, 1:]

            # Randomly pick base minority points, one of their k neighbors, and interpolation alpha ~ U(0, 1)
            base_idx = rng.integers(0, int(cnt), size=n_needed)
            nbr_choice = rng.integers(0, k_eff, size=n_needed)
            nbr_idx = neighbors[base_idx, nbr_choice]
            alphas = rng.uniform(0.0, 1.0, size=(n_needed, 1))

            # Linear interpolation: x_syn = x_i + alpha * (x_neighbor - x_i)
            X_syn = X_min[base_idx] + alphas * (X_min[nbr_idx] - X_min[base_idx])
            y_syn = np.full(n_needed, cls, dtype=int)

            X_parts.append(X_syn)
            y_parts.append(y_syn)

        return np.vstack(X_parts), np.concatenate(y_parts)


# =============================================================================
# 2. HYPERPARAMETER GRIDS FOR ADABOOST & STANDARD GRADIENT BOOSTING (GBM)
# =============================================================================
ADABOOST_PARAM_GRID = {
    "max_depth": [1, 2],                      # Decision stumps (depth=1) vs. 2-level interaction trees
    "n_estimators": [100, 200],               # Number of sequential boosting rounds
    "learning_rate": [0.1, 0.5],              # Shrinkage weight applied to each weak learner
    "imbalance_strategy": ["class_weights", "smote"],  # Balanced sample weights vs. fold-local SMOTE
}

GBM_PARAM_GRID = {
    "max_depth": [3, 5],                      # Shallow vs. medium regression trees per stage
    "n_estimators": [100, 200],               # Number of boosting stages
    "learning_rate": [0.05, 0.1],             # Gradient descent step size (shrinkage)
    "subsample": [0.8],                       # Stochastic GBM subsampling (reduces variance)
    "imbalance_strategy": ["class_weights", "smote"],  # Balanced sample weights vs. fold-local SMOTE
}


def _expand_grid(param_grid: dict) -> list[dict]:
    """Expands a dictionary of hyperparameter lists into a list of concrete parameter configs."""
    keys = list(param_grid.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*[param_grid[k] for k in keys])]


def _build_estimator(model_name: str, params: dict, random_state: int = 42):
    """Instantiates AdaBoostClassifier or GradientBoostingClassifier from a parameter dictionary."""
    if model_name == "AdaBoost":
        # Note: scikit-learn >= 1.6 uses `estimator=` (replacing deprecated `base_estimator=`)
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=params["max_depth"], random_state=random_state),
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=random_state,
        )
    if model_name == "GBM":
        return GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params.get("subsample", 0.8),
            min_samples_leaf=3,               # Prevents leaf overfitting on small clinical cohorts
            random_state=random_state,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


# =============================================================================
# 3. IMBALANCE-AWARE FIT/PREDICT WITH WALL-CLOCK TIMING
# =============================================================================
def _fit_predict_with_imbalance(
    model_name: str,
    params: dict,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Applies the chosen imbalance strategy strictly to (X_tr, y_tr), fits the model,
    predicts labels & probabilities on X_ev, and records exact CPU wall-clock timings.
    """
    clf = _build_estimator(model_name, params, random_state=random_state)
    strategy = params.get("imbalance_strategy", "class_weights")

    # Measure full training time INCLUDING fold-local resampling / sample weighting
    t0 = time.perf_counter()
    if strategy == "smote":
        smote = AdaptiveSMOTE(k_max=5, random_state=random_state)
        X_fit, y_fit = smote.fit_resample(X_tr, y_tr)
        clf.fit(X_fit, y_fit)
    elif strategy == "class_weights":
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        clf.fit(X_tr, y_tr, sample_weight=sw)
    else:
        clf.fit(X_tr, y_tr)
    train_time_ms = (time.perf_counter() - t0) * 1000.0

    # Measure inference time (predict_proba + argmax)
    t1 = time.perf_counter()
    y_proba = np.asarray(clf.predict_proba(X_ev), dtype=float)
    y_pred = np.argmax(y_proba, axis=1).astype(int)
    infer_time_ms = (time.perf_counter() - t1) * 1000.0

    return y_pred, y_proba, train_time_ms, infer_time_ms


def _compute_roc_auc_safe(y_true: np.ndarray, y_proba: np.ndarray, n_classes: int) -> float:
    """Computes binary ROC-AUC or Macro One-vs-Rest ROC-AUC safely."""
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
        return float("nan")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, n_classes: int) -> dict:
    """Computes the full imbalanced-aware classification metric suite."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": _compute_roc_auc_safe(y_true, y_proba, n_classes),
    }


def _tune_on_train_split(
    model_name: str,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> tuple[dict, float]:
    """
    Selects the best hyperparameter + imbalance-handling configuration using inner
    3-fold Stratified Cross-Validation strictly on the training split (optimizing Macro-F1).
    """
    min_cls = int(pd.Series(y_train).value_counts().min())
    inner_splits = max(2, min(3, min_cls))
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
    inner_folds = list(inner_cv.split(X_train, y_train))

    best_params = None
    best_score = -1.0

    for params in _expand_grid(param_grid):
        fold_f1s = []
        for tr_i, va_i in inner_folds:
            y_pred, _, _, _ = _fit_predict_with_imbalance(
                model_name, params, X_train[tr_i], y_train[tr_i], X_train[va_i], random_state=random_state
            )
            fold_f1s.append(f1_score(y_train[va_i], y_pred, average="macro", zero_division=0))

        mean_f1 = float(np.mean(fold_f1s))
        if mean_f1 > best_score:
            best_score = mean_f1
            best_params = params

    return best_params, best_score


# =============================================================================
# 4. FULL BENCHMARK RUNNER (INNER-CV TUNING + 5-FOLD CV + HOLDOUT EVALUATION)
# =============================================================================
def run_classic_boosting_benchmark(
    n_splits: int = 5,
    random_state: int = 42,
    results_dir: str = "results",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tunes and benchmarks AdaBoost and Standard Gradient Boosting (GBM) across all
    datasets discovered by `UniversalDatasetPipeline`, saving outputs in the exact
    schema consumed by `statistical_analysis.py`.
    """
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all datasets via our unified pipeline (same splits & seed as advanced boosting!)
    pipeline = UniversalDatasetPipeline(
        deduplicate=True,
        aberrant_action="drop",
        contamination=0.05,
        save_cleaned_copies=False,
    )
    datasets = pipeline.load_all(test_size=0.2, random_state=random_state)

    model_specs = [
        ("AdaBoost", ADABOOST_PARAM_GRID),
        ("GBM", GBM_PARAM_GRID),
    ]

    result_rows: list[dict] = []
    best_param_rows: list[dict] = []
    predictions_store: dict[str, dict] = {}

    print(f"\n{'=' * 95}")
    print(f"RUNNING CLASSIC BOOSTING BENCHMARK (AdaBoost & GBM + SMOTE/Weights) ON {len(datasets)} DATASETS")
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

        # Identical outer StratifiedKFold split to `boosting_models.py` (exact apples-to-apples comparison)
        min_cls_count = int(pd.Series(y_raw).value_counts().min())
        actual_splits = max(2, min(n_splits, min_cls_count))
        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)

        cv_folds = []
        for tr_idx, val_idx in skf.split(X_raw, y_raw):
            fold_prep = clone(unfitted_prep)
            X_tr_f = fold_prep.fit_transform(X_raw.iloc[tr_idx])
            X_val_f = fold_prep.transform(X_raw.iloc[val_idx])
            cv_folds.append((X_tr_f, y_raw[tr_idx], X_val_f, y_raw[val_idx]))

        predictions_store[dataset_key] = {
            "display_name": display_name,
            "n_classes": n_classes,
            "class_names": class_names,
            "y_test": y_test_ho.tolist(),
            "models": {},
        }

        print(f"[{display_name:<22}] (rows={len(y_raw):>4}, feats={X_train_ho.shape[1]:>2}, "
              f"classes={n_classes}, IR={meta['imbalance_ratio']:.2f}:1)")

        for model_name, param_grid in model_specs:
            # --- Step 1: Tune hyperparameters + imbalance handling strictly on X_train_ho ---
            best_params, inner_f1 = _tune_on_train_split(
                model_name, param_grid, X_train_ho, y_train_ho, random_state=random_state
            )

            best_param_rows.append({
                "dataset_key": dataset_key,
                "dataset": display_name,
                "model": model_name,
                "imbalance_ratio": meta["imbalance_ratio"],
                "inner_cv_macro_f1": round(inner_f1, 4),
                **best_params,
            })

            # --- Step 2: Outer 5-Fold Stratified CV (with fold-local preprocessing & SMOTE/weights) ---
            fold_metrics = []
            fold_train_ms = []
            fold_infer_ms = []
            for X_tr_f, y_tr_f, X_val_f, y_val_f in cv_folds:
                y_pred_f, y_proba_f, tr_ms, inf_ms = _fit_predict_with_imbalance(
                    model_name, best_params, X_tr_f, y_tr_f, X_val_f, random_state=random_state
                )
                fold_metrics.append(_compute_metrics(y_val_f, y_pred_f, y_proba_f, n_classes))
                fold_train_ms.append(tr_ms)
                fold_infer_ms.append(inf_ms)

            cv_acc_mean = float(np.nanmean([m["accuracy"] for m in fold_metrics]))
            cv_acc_std = float(np.nanstd([m["accuracy"] for m in fold_metrics]))
            cv_bacc_mean = float(np.nanmean([m["balanced_accuracy"] for m in fold_metrics]))
            cv_bacc_std = float(np.nanstd([m["balanced_accuracy"] for m in fold_metrics]))
            cv_f1_mean = float(np.nanmean([m["macro_f1"] for m in fold_metrics]))
            cv_f1_std = float(np.nanstd([m["macro_f1"] for m in fold_metrics]))
            cv_wf1_mean = float(np.nanmean([m["weighted_f1"] for m in fold_metrics]))
            cv_auc_mean = float(np.nanmean([m["roc_auc"] for m in fold_metrics]))
            cv_auc_std = float(np.nanstd([m["roc_auc"] for m in fold_metrics]))

            # --- Step 3: Holdout Test Set Evaluation ---
            y_pred_ho, y_proba_ho, ho_train_ms, ho_infer_ms = _fit_predict_with_imbalance(
                model_name, best_params, X_train_ho, y_train_ho, X_test_ho, random_state=random_state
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

            result_rows.append({
                "dataset_key": dataset_key,
                "dataset": display_name,
                "model": model_name,
                "model_family": "Classic Boosting",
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
                f"   -> {model_name:<9} [{best_params['imbalance_strategy']:<13}, d={best_params['max_depth']}, "
                f"n={best_params['n_estimators']}, lr={best_params['learning_rate']}] | "
                f"CV F1: {cv_f1_mean:.4f}±{cv_f1_std:.3f} | CV AUC: {cv_auc_mean:.4f} | "
                f"Train: {ho_train_ms:>7.1f} ms"
            )

    # Save standardized outputs for Section 6 & Section 7
    results_df = pd.DataFrame(result_rows)
    best_params_df = pd.DataFrame(best_param_rows)

    csv_path = out_dir / "classic_boosting_results.csv"
    params_path = out_dir / "classic_boosting_best_params.csv"
    json_path = out_dir / "classic_boosting_predictions.json"

    results_df.to_csv(csv_path, index=False)
    best_params_df.to_csv(params_path, index=False)
    json_path.write_text(json.dumps(predictions_store, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved classic boosting metrics to:     {csv_path}")
    print(f"[DONE] Saved tuned hyperparameter table to:   {params_path}")
    print(f"[DONE] Saved holdout predictions to:          {json_path}")
    return results_df, best_params_df


if __name__ == "__main__":
    run_classic_boosting_benchmark(n_splits=5, random_state=42, results_dir="results")
