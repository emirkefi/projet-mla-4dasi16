"""
Mahajan et al. (2024) Protocol-Aligned Ensemble Benchmark
=========================================================
Aligns dataset target encoding and cohort inclusion with Mahajan et al. (2024)
("A comparative evaluation of machine learning ensemble approaches for disease
prediction using multiple datasets", Health and Technology 14:597-613):
  - Binarizes UCI Heart Disease targets (0 = healthy, >0 = disease present),
    matching Table 2 and standard clinical binary classification.
  - Preserves original Table 2 row counts (no pre-split deduplication) to match
    the paper's reported sample sizes (e.g. Diabetes 2019 = 951, Early Diabetes = 520).
  - Includes `covid-liver.csv` (450 rows) from the team repository alongside the
    15 core tabular cohorts (16 tabular cohorts total; 6 GB HAM10000 excluded).
  - Evaluates all 11 models (Baseline Tree, Bagging, RF, Extra Trees, AdaBoost,
    GBM, XGBoost, LightGBM, CatBoost, Soft Voting, Stacking) with 5-fold Stratified
    CV (fold-local preprocessing), exact timing, and standardized results export.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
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
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from boosting_models import DISPLAY_NAMES, format_dataset_name
from pipeline import UniversalDatasetPipeline

warnings.filterwarnings("ignore")

HEART_BINARY_KEYS = {
    "heart+disease__processed.cleveland",
    "heart+disease__processed.hungarian",
    "heart+disease__processed.switzerland",
    "heart+disease__processed.va",
}

EXTRA_DISPLAY_NAMES = {
    **DISPLAY_NAMES,
    "D15_Covid_Liver__covid-liver": "COVID-19 Liver",
    "covid-liver": "COVID-19 Liver",
}


def build_all_models(n_classes: int, random_state: int = 42) -> dict[str, tuple[str, object]]:
    """Returns {model_name: (family, estimator)} for all 11 benchmark models."""
    is_mc = n_classes > 2

    dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=2, random_state=random_state)
    bag = BaggingClassifier(
        estimator=DecisionTreeClassifier(max_depth=10, random_state=random_state),
        n_estimators=150,
        random_state=random_state,
        n_jobs=1,
    )
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=random_state,
        n_jobs=1,
    )
    et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=random_state,
        n_jobs=1,
    )
    ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, random_state=random_state),
        n_estimators=150,
        learning_rate=0.5,
        random_state=random_state,
    )
    gbm = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=random_state,
    )
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob" if is_mc else "binary:logistic",
        eval_metric="mlogloss" if is_mc else "logloss",
        random_state=random_state,
        n_jobs=1,
        verbosity=0,
    )
    lgbm = LGBMClassifier(
        n_estimators=200,
        max_depth=5,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=5,
        objective="multiclass" if is_mc else "binary",
        random_state=random_state,
        n_jobs=1,
        verbose=-1,
    )
    cat = CatBoostClassifier(
        iterations=200,
        depth=5,
        learning_rate=0.05,
        loss_function="MultiClass" if is_mc else "Logloss",
        random_seed=random_state,
        thread_count=1,
        verbose=0,
    )

    def _bases():
        return [
            ("rf", RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=150, random_state=random_state, n_jobs=1)),
            (
                "xgb",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="multi:softprob" if is_mc else "binary:logistic",
                    eval_metric="mlogloss" if is_mc else "logloss",
                    random_state=random_state,
                    n_jobs=1,
                    verbosity=0,
                ),
            ),
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=150,
                    max_depth=5,
                    num_leaves=31,
                    learning_rate=0.05,
                    min_child_samples=5,
                    objective="multiclass" if is_mc else "binary",
                    random_state=random_state,
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
            (
                "cat",
                CatBoostClassifier(
                    iterations=150,
                    depth=5,
                    learning_rate=0.05,
                    loss_function="MultiClass" if is_mc else "Logloss",
                    random_seed=random_state,
                    thread_count=1,
                    verbose=0,
                ),
            ),
        ]

    voting = VotingClassifier(estimators=_bases(), voting="soft", n_jobs=1)
    stacking = StackingClassifier(
        estimators=_bases(),
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state),
        stack_method="predict_proba",
        n_jobs=1,
    )

    return {
        "Decision Tree": ("Baseline Tree", dt),
        "Bagging": ("Bagging", bag),
        "Random Forest": ("Bagging", rf),
        "Extra Trees": ("Bagging", et),
        "AdaBoost": ("Classic Boosting", ada),
        "GBM": ("Classic Boosting", gbm),
        "XGBoost": ("Gradient Boosting", xgb),
        "LightGBM": ("Gradient Boosting", lgbm),
        "CatBoost": ("Gradient Boosting", cat),
        "Voting (Soft)": ("Voting", voting),
        "Stacking": ("Stacking", stacking),
    }


def _compute_metrics(y_true, y_pred, y_proba, n_classes):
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


def _fit_predict_timed(estimator, X_train, y_train, X_test, n_classes):
    model = clone(estimator)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_proba = model.predict_proba(X_test)
    if y_proba.shape[1] != n_classes:
        aligned = np.zeros((y_proba.shape[0], n_classes), dtype=float)
        for idx, c in enumerate(model.classes_):
            aligned[:, int(c)] = y_proba[:, idx]
        y_proba = aligned
    y_pred = np.argmax(y_proba, axis=1)
    infer_ms = (time.perf_counter() - t1) * 1000.0
    return y_pred, y_proba, train_ms, infer_ms


def run_mahajan_benchmark(n_splits: int = 5, random_state: int = 42, results_dir: str = "results"):
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Align with Mahajan et al. (2024): preserve Table 2 sample sizes (no pre-split dedup)
    pipeline = UniversalDatasetPipeline(
        deduplicate=False,
        aberrant_action="flag",
        contamination=0.05,
        save_cleaned_copies=False,
    )
    all_loaded = pipeline.load_all(test_size=0.2, random_state=random_state)

    # Select the 15 canonical datasets + covid-liver.csv (16 tabular cohorts total)
    datasets = {}
    for k, v in all_loaded.items():
        if k in DISPLAY_NAMES:
            datasets[k] = v
        elif "covid-liver" in k and "covid-liver" not in datasets:
            datasets["covid-liver"] = v

    print(f"\n{'=' * 95}")
    print(f"RUNNING MAHAJAN ET AL. (2024) ALIGNED BENCHMARK ON {len(datasets)} DATASETS x 11 MODELS")
    print(f"{'=' * 95}\n")

    rows = []
    predictions = {}

    for ds_key, bundle in datasets.items():
        display_name = EXTRA_DISPLAY_NAMES.get(ds_key, format_dataset_name(ds_key))
        X_raw: pd.DataFrame = bundle["X_raw"]
        y_raw: np.ndarray = bundle["y_raw"].copy()
        unfitted_prep = bundle["unfitted_preprocessor"]

        # Binarize UCI Heart Disease cohorts (0 vs >0) to match Mahajan et al. (2024)
        if ds_key in HEART_BINARY_KEYS:
            y_raw = (y_raw > 0).astype(int)
            n_classes = 2
            class_names = ["0", "1"]
        else:
            n_classes = int(len(np.unique(y_raw)))
            class_names = [str(c) for c in bundle["classes"]]

        # Compute clean IR on current y_raw
        vc = pd.Series(y_raw).value_counts()
        ir = round(float(vc.max() / vc.min()), 2)

        # Stratified 5-fold CV (leak-free fold-local preprocessing)
        actual_splits = max(2, min(n_splits, int(vc.min())))
        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)

        cv_folds = []
        for tr_idx, val_idx in skf.split(X_raw, y_raw):
            fp = clone(unfitted_prep)
            X_tr_f = fp.fit_transform(X_raw.iloc[tr_idx])
            X_val_f = fp.transform(X_raw.iloc[val_idx])
            cv_folds.append((X_tr_f, y_raw[tr_idx], X_val_f, y_raw[val_idx]))

        # First fold doubles as holdout visualization split (80/20 stratified)
        X_tr_ho, y_tr_ho, X_te_ho, y_te_ho = cv_folds[0]

        models = build_all_models(n_classes=n_classes, random_state=random_state)
        predictions[ds_key] = {
            "display_name": display_name,
            "n_classes": n_classes,
            "class_names": class_names,
            "y_test": y_te_ho.tolist(),
            "models": {},
        }

        print(f"[{display_name:<22}] (rows={len(y_raw):>4}, feats={X_tr_ho.shape[1]:>2}, classes={n_classes}, IR={ir:.2f}:1)")

        for model_name, (family, est) in models.items():
            f_metrics, f_tr, f_inf = [], [], []
            for X_tr_f, y_tr_f, X_val_f, y_val_f in cv_folds:
                yp, ypr, tr_ms, inf_ms = _fit_predict_timed(est, X_tr_f, y_tr_f, X_val_f, n_classes)
                f_metrics.append(_compute_metrics(y_val_f, yp, ypr, n_classes))
                f_tr.append(tr_ms)
                f_inf.append(inf_ms)

            # Holdout split (fold 0) for Confusion Matrix & ROC
            yp_ho, ypr_ho, ho_tr, ho_inf = _fit_predict_timed(est, X_tr_ho, y_tr_ho, X_te_ho, n_classes)
            ho_m = _compute_metrics(y_te_ho, yp_ho, ypr_ho, n_classes)
            cm = confusion_matrix(y_te_ho, yp_ho, labels=list(range(n_classes)))

            predictions[ds_key]["models"][model_name] = {
                "y_pred": yp_ho.tolist(),
                "y_proba": np.round(ypr_ho, 6).tolist(),
                "confusion_matrix": cm.tolist(),
                "holdout_macro_f1": round(ho_m["macro_f1"], 4),
                "holdout_roc_auc": round(ho_m["roc_auc"], 4),
            }

            cv_acc = float(np.nanmean([m["accuracy"] for m in f_metrics]))
            cv_f1 = float(np.nanmean([m["macro_f1"] for m in f_metrics]))
            cv_auc = float(np.nanmean([m["roc_auc"] for m in f_metrics]))
            cv_bacc = float(np.nanmean([m["balanced_accuracy"] for m in f_metrics]))
            infer_1k = (ho_inf / max(len(y_te_ho), 1)) * 1000.0

            rows.append({
                "dataset_key": ds_key,
                "dataset": display_name,
                "model": model_name,
                "model_family": family,
                "n_samples": len(y_raw),
                "n_features": X_tr_ho.shape[1],
                "n_classes": n_classes,
                "imbalance_ratio": ir,
                "cv_folds": actual_splits,
                "cv_accuracy_mean": round(cv_acc, 4),
                "cv_accuracy_std": round(float(np.nanstd([m["accuracy"] for m in f_metrics])), 4),
                "cv_balanced_acc_mean": round(cv_bacc, 4),
                "cv_balanced_acc_std": round(float(np.nanstd([m["balanced_accuracy"] for m in f_metrics])), 4),
                "cv_precision_mean": round(float(np.nanmean([m["precision"] for m in f_metrics])), 4),
                "cv_recall_mean": round(float(np.nanmean([m["recall"] for m in f_metrics])), 4),
                "cv_macro_f1_mean": round(cv_f1, 4),
                "cv_macro_f1_std": round(float(np.nanstd([m["macro_f1"] for m in f_metrics])), 4),
                "cv_weighted_f1_mean": round(float(np.nanmean([m["weighted_f1"] for m in f_metrics])), 4),
                "cv_roc_auc_mean": round(cv_auc, 4),
                "cv_roc_auc_std": round(float(np.nanstd([m["roc_auc"] for m in f_metrics])), 4),
                "holdout_accuracy": round(ho_m["accuracy"], 4),
                "holdout_balanced_acc": round(ho_m["balanced_accuracy"], 4),
                "holdout_macro_f1": round(ho_m["macro_f1"], 4),
                "holdout_roc_auc": round(ho_m["roc_auc"], 4),
                "cv_train_time_ms": round(float(np.mean(f_tr)), 2),
                "cv_infer_time_ms": round(float(np.mean(f_inf)), 3),
                "holdout_train_time_ms": round(ho_tr, 2),
                "holdout_infer_time_ms": round(ho_inf, 3),
                "infer_ms_per_1k_samples": round(infer_1k, 3),
            })

            print(f"   -> {model_name:<14} | Acc: {cv_acc*100:>5.1f}% | F1: {cv_f1:.4f} | AUC: {cv_auc:.4f} | Train: {ho_tr:>6.1f} ms")

    df = pd.DataFrame(rows)

    # Save family-split CSVs + unified predictions so statistical_analysis.py works plug-and-play
    family_files = {
        "bagging_results.csv": ["Decision Tree", "Bagging", "Random Forest", "Extra Trees"],
        "classic_boosting_results.csv": ["AdaBoost", "GBM"],
        "boosting_results.csv": ["XGBoost", "LightGBM", "CatBoost"],
        "stacking_voting_results.csv": ["Voting (Soft)", "Stacking"],
    }
    for fname, mlist in family_files.items():
        df[df["model"].isin(mlist)].to_csv(out_dir / fname, index=False)

    # Save unified predictions JSON and clear stale per-family prediction JSONs
    for old_json in out_dir.glob("*_predictions.json"):
        old_json.unlink()
    (out_dir / "unified_predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved Mahajan-aligned results ({len(df)} rows across {len(datasets)} datasets x 11 models).")
    return df


if __name__ == "__main__":
    run_mahajan_benchmark()
