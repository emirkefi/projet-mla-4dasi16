"""
pipeline.py
===========
Data-preparation layer for the AML ensemble-learning project
(Project 2 - Ensemble Learning for Disease Prediction).

Design decisions that matter for the report
-------------------------------------------
1. Missing values are NEVER filled with a global mean/median as the primary strategy.
   - Numeric features   -> IterativeImputer (MICE, BayesianRidge) : each missing cell is
                           regressed on every other feature of the SAME patient.
   - Categorical feats  -> per-column RandomForestClassifier trained on observed rows.
   - `imputation="knn"` and `imputation="median"` exist only as ablation baselines.
2. Aberrant (outlier) values are NOT removed and NOT clipped by default.
   In medicine an extreme value (glucose 450 mg/dL, troponin high) IS the disease.
   - IsolationForest *flags* suspicious rows (`is_aberrant`, `anomaly_score` columns)
     and they stay in the data so the model can learn from them.
   - `aberrant_action="drop"|"clip"` exist only as sensitivity ablations.
3. Scaling uses RobustScaler (median / IQR): it rescales without letting an extreme
   biomarker crush the healthy population, and without erasing the extreme value.
   `scaler="standard"` is kept for ablation.
4. Leak-free: every fitted object (imputer, detector, scaler, encoder) is fit on the
   TRAINING split only; the test split is transformed with those same objects.
5. Deduplication happens BEFORE splitting so identical patient profiles cannot appear
   in both train and test.

Output of `load_all()` is a dict: dataset_key -> entry with
    X_train, X_test, y_train, y_test          (scaled + one-hot encoded matrices)
    X_train_clean, X_test_clean               (imputed, human-readable frames)
    X_raw, y_raw, unfitted_preprocessor       (for leak-free Stratified k-Fold CV)
    cleaner, preprocessor, label_encoder, classes, feature_names_*, metadata
"""

from __future__ import annotations

import io
import warnings
import zipfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from charset_normalizer import from_bytes
from scipy.io import arff
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, LabelEncoder, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler,
)

warnings.filterwarnings("ignore")

GLOBAL_SEED = 42


def _writable_float(X) -> np.ndarray:
    """Writeable float64 copy (pandas 3.x copy-on-write buffers are read-only)."""
    return np.array(X, dtype=float, copy=True)


class ModelBasedDataCleaner:
    """Model-driven imputation + multivariate aberration *flagging* (never destructive by default)."""

    def __init__(
        self,
        aberrant_action: str = "flag",          # "flag" (keep) | "drop" | "clip"  [ablation only]
        contamination: Union[str, float] = 0.05,
        min_class_samples: int = 2,
        imputation: str = "mice",              # "mice" | "knn" | "median"
        random_state: int = GLOBAL_SEED,
    ):
        if aberrant_action not in {"flag", "drop", "clip"}:
            raise ValueError("aberrant_action must be one of {'flag','drop','clip'}")
        if imputation not in {"mice", "knn", "median"}:
            raise ValueError("imputation must be one of {'mice','knn','median'}")
        self.aberrant_action = aberrant_action
        self.contamination = contamination
        self.min_class_samples = min_class_samples
        self.imputation = imputation
        self.random_state = random_state

        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.num_imputer = None
        self.cat_mode_fill_: dict[str, str] = {}
        self.cat_models_: dict[str, tuple] = {}
        self.anomaly_encoder_ = None
        self.anomaly_scaler_ = None
        self.anomaly_detector_ = None
        self.clip_bounds_: dict[str, tuple[float, float]] = {}

    # ---------------------------------------------------------------- helpers
    def _build_anomaly_matrix(self, X_imputed: pd.DataFrame, fit: bool = False) -> np.ndarray:
        parts = []
        if self.numeric_cols:
            parts.append(X_imputed[self.numeric_cols].to_numpy(dtype=float, copy=True))
        if self.categorical_cols:
            cat_df = X_imputed[self.categorical_cols].astype(str)
            if fit:
                self.anomaly_encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                cat_encoded = self.anomaly_encoder_.fit_transform(cat_df)
            else:
                cat_encoded = self.anomaly_encoder_.transform(cat_df)
            parts.append(np.array(cat_encoded, dtype=float, copy=True))
        matrix = np.hstack(parts)
        if fit:
            self.anomaly_scaler_ = StandardScaler()
            return self.anomaly_scaler_.fit_transform(matrix)
        return self.anomaly_scaler_.transform(matrix)

    # ------------------------------------------------------------------- fit
    def fit(self, X_train: pd.DataFrame) -> "ModelBasedDataCleaner":
        X = X_train.copy()
        self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        # --- numeric imputation -------------------------------------------------
        if self.numeric_cols:
            if self.imputation == "mice":
                self.num_imputer = IterativeImputer(
                    estimator=BayesianRidge(),
                    initial_strategy="median",
                    max_iter=15,
                    random_state=self.random_state,
                    keep_empty_features=True,
                )
            elif self.imputation == "knn":
                self.num_imputer = KNNImputer(n_neighbors=5, keep_empty_features=True)
            else:
                self.num_imputer = SimpleImputer(strategy="median", keep_empty_features=True)

            X_num = X[self.numeric_cols].to_numpy(dtype=float, copy=True)
            X_num_imp = pd.DataFrame(self.num_imputer.fit_transform(X_num),
                                     columns=self.numeric_cols, index=X.index)
            for col in self.numeric_cols:
                low, high = np.percentile(X_num_imp[col], [1, 99])
                self.clip_bounds_[col] = (float(low), float(high))
        else:
            X_num_imp = pd.DataFrame(index=X.index)

        # --- categorical imputation (model based) -------------------------------
        self.cat_mode_fill_, self.cat_models_ = {}, {}
        for col in self.categorical_cols:
            non_null = X[col].dropna()
            self.cat_mode_fill_[col] = str(non_null.mode().iloc[0]) if len(non_null) else "missing"
            obs_mask = X[col].notna()
            other_cats = [c for c in self.categorical_cols if c != col]
            if (self.numeric_cols or other_cats) and obs_mask.sum() >= 10 and X.loc[obs_mask, col].nunique() >= 2:
                pred_parts = []
                if self.numeric_cols:
                    pred_parts.append(X_num_imp.loc[obs_mask].to_numpy(dtype=float, copy=True))
                ord_enc = None
                if other_cats:
                    other_df = X.loc[obs_mask, other_cats].copy()
                    for oc in other_cats:
                        oc_mode = str(X[oc].dropna().mode().iloc[0]) if X[oc].notna().any() else "missing"
                        other_df[oc] = other_df[oc].fillna(oc_mode).astype(str)
                    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                    pred_parts.append(ord_enc.fit_transform(other_df))
                clf = RandomForestClassifier(n_estimators=50, max_depth=8,
                                             random_state=self.random_state, n_jobs=1)
                clf.fit(np.hstack(pred_parts), X.loc[obs_mask, col].astype(str).to_numpy(copy=True))
                self.cat_models_[col] = (clf, other_cats, ord_enc)

        # --- aberration detector on complete records ----------------------------
        X_train_imp = self.impute(X)
        self.anomaly_detector_ = IsolationForest(
            n_estimators=100, contamination=self.contamination,
            random_state=self.random_state, n_jobs=1,
        )
        self.anomaly_detector_.fit(self._build_anomaly_matrix(X_train_imp, fit=True))
        return self

    # ---------------------------------------------------------------- impute
    def impute(self, X_df: pd.DataFrame) -> pd.DataFrame:
        X = X_df.copy()
        if self.numeric_cols and self.num_imputer is not None:
            X_num_imp = pd.DataFrame(
                self.num_imputer.transform(X[self.numeric_cols].to_numpy(dtype=float, copy=True)),
                columns=self.numeric_cols, index=X.index,
            )
            X[self.numeric_cols] = X_num_imp
        else:
            X_num_imp = pd.DataFrame(index=X.index)

        if self.categorical_cols:
            cat_temp = pd.DataFrame(index=X.index)
            for col in self.categorical_cols:
                cat_temp[col] = X[col].fillna(self.cat_mode_fill_[col]).astype(str)
            for col in self.categorical_cols:
                miss = X[col].isna()
                if not miss.any():
                    X[col] = X[col].astype(str)
                    continue
                if col in self.cat_models_:
                    clf, other_cats, ord_enc = self.cat_models_[col]
                    parts = []
                    if self.numeric_cols:
                        parts.append(X_num_imp.loc[miss].to_numpy(dtype=float, copy=True))
                    if other_cats and ord_enc is not None:
                        parts.append(ord_enc.transform(cat_temp.loc[miss, other_cats]))
                    X.loc[miss, col] = clf.predict(np.hstack(parts))
                else:
                    X.loc[miss, col] = self.cat_mode_fill_[col]
                X[col] = X[col].astype(str)
        return X

    # -------------------------------------------------------------- aberrant
    def detect_aberrant(self, X_imputed: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Z = self._build_anomaly_matrix(X_imputed, fit=False)
        return (self.anomaly_detector_.predict(Z) == -1), self.anomaly_detector_.decision_function(Z)

    def clean_train(self, X_train, y_train):
        X_imp = self.impute(X_train)
        is_aberrant, scores = self.detect_aberrant(X_imp)
        removed = 0
        if self.aberrant_action == "drop" and is_aberrant.any():
            counts = pd.Series(y_train).value_counts().to_dict()
            keep = np.ones(len(X_imp), dtype=bool)
            order = np.where(is_aberrant)[0]
            order = order[np.argsort(scores[order])]
            for pos in order:
                cls = y_train[pos]
                if counts[cls] > self.min_class_samples:
                    keep[pos] = False
                    counts[cls] -= 1
                    removed += 1
            X_imp, y_train = X_imp.iloc[keep].reset_index(drop=True), y_train[keep]
            is_aberrant, scores = is_aberrant[keep], scores[keep]
        elif self.aberrant_action == "clip" and is_aberrant.any():
            for col in self.numeric_cols:
                low, high = self.clip_bounds_[col]
                X_imp.loc[is_aberrant, col] = X_imp.loc[is_aberrant, col].clip(low, high)
        return X_imp.reset_index(drop=True), y_train, is_aberrant, scores, removed

    def clean_test(self, X_test):
        X_imp = self.impute(X_test)
        is_aberrant, scores = self.detect_aberrant(X_imp)
        return X_imp.reset_index(drop=True), is_aberrant, scores


class UniversalDatasetPipeline:
    """Ingestion + leak-free model-based cleaning for tabular clinical datasets."""

    DATA_EXTENSIONS = {
        ".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl", ".arff", ".data", ".txt",
    }
    IGNORED_EXTENSIONS = {
        ".py", ".pyc", ".md", ".rst", ".names", ".readme", ".cost", ".delay", ".expense",
        ".group", ".mod", ".bak", ".yaml", ".yml", ".toml", ".lock", ".cfg", ".ini", ".sh",
        ".ipynb", ".pdf", ".png", ".jpg", ".svg",
    }
    IGNORED_FILENAMES = {
        "index", "warning", "ask-detrano", "readme", "license", "notedup",
        "noteduplicates.txt", "requirements.txt", "dataset_summary.csv", "cleaning_report.csv",
    }
    IGNORED_PATH_PARTS = {"costs", "__pycache__", ".git", ".venv", "venv", "cleaned_datasets"}

    # dataset_key (stem, case-insensitive substring) -> explicit target column
    # Longest matching pattern wins (so "processed.cleveland" beats "processed.").
    DEFAULT_TARGET_OVERRIDES = {
        "diabetes_dataset__2019": "Diabetic",
        "diabetes_data_upload": "class",
        "diabetes": "Outcome",                        # Pima
        "kidney_disease": "classification",
        "new_model": "Class",
        "kidney-stone-dataset": "target",
        "dermatology": "col_34",
        "messidor_features": "Class",
        "processed.cleveland": "col_13",
        "processed.hungarian": "col_13",
        "processed.switzerland": "col_13",
        "processed.va": "col_13",
        "heart_failure_clinical_records_dataset": "DEATH_EVENT",
        "indian liver patient": "col_10",
        "bupa": "col_6",
        "covid-liver": "Cancer",
    }

    def __init__(
        self,
        data_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        max_categories: int = 25,
        deduplicate: bool = True,
        normalize_case: bool = True,
        aberrant_action: str = "flag",
        contamination: Union[str, float] = 0.05,
        imputation: str = "mice",
        scaler: str = "robust",
        save_cleaned_copies: bool = True,
        target_overrides: Optional[dict[str, str]] = None,
        test_size: float = 0.2,
        random_state: int = GLOBAL_SEED,
    ):
        base_dir = Path(__file__).resolve().parent
        if data_dir is None:
            sub = base_dir / "datasets"
            self.data_dir = sub if sub.is_dir() else base_dir
        else:
            self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir) if output_dir else (base_dir / "cleaned_datasets")
        self.ignored_path_parts = set(self.IGNORED_PATH_PARTS) | {self.output_dir.name.lower()}

        self.max_categories = max_categories
        self.deduplicate = deduplicate
        self.normalize_case = normalize_case
        self.aberrant_action = aberrant_action
        self.contamination = contamination
        self.imputation = imputation
        self.scaler = scaler
        self.save_cleaned_copies = save_cleaned_copies
        self.target_overrides = {**self.DEFAULT_TARGET_OVERRIDES, **(target_overrides or {})}
        self.test_size = test_size
        self.random_state = random_state

        self.exact_target_keywords = {
            "target", "class", "outcome", "diagnosis", "status", "label", "y", "num",
            "result", "classification", "stage", "survived", "mortality", "deathevent",
            "diabetic", "ckd", "selector", "cancer",
        }
        self.substring_target_keywords = {
            "target", "class", "outcome", "diagnosis", "label", "classification",
            "deathevent", "survived", "mortality", "diabetic", "cancer",
        }
        self.missing_tokens = {
            "?", "NA", "N/A", "na", "n/a", "nan", "NaN", "null", "NULL",
            "-", "--", ".", "unknown", "Unknown", "",
        }
        self.id_column_names = {"id", "patient_id", "patientid", "index", "unnamed: 0", "case_id", ""}

    # ---------------------------------------------------------------- utils
    @staticmethod
    def _lookup(mapping: dict, key: str):
        key_l = key.lower()
        hits = [p for p in mapping if p.lower() in key_l]
        return mapping[max(hits, key=len)] if hits else None

    # ------------------------------------------------------------ discovery
    def _is_valid_data_member(self, member_path: str) -> bool:
        p = Path(member_path)
        name_lower, ext_lower = p.name.lower(), p.suffix.lower()
        if name_lower.startswith(".") or name_lower in self.IGNORED_FILENAMES:
            return False
        if any(part.startswith(".") or part.lower() in self.ignored_path_parts for part in p.parts[:-1]):
            return False
        if ext_lower in self.IGNORED_EXTENSIONS:
            return False
        return ext_lower in self.DATA_EXTENSIONS

    def _discover_files(self) -> list[tuple[str, bytes]]:
        discovered: list[tuple[str, bytes]] = []
        for path in sorted(self.data_dir.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel = path.relative_to(self.data_dir).parts[:-1]
            if any(part.startswith(".") or part.lower() in self.ignored_path_parts for part in rel):
                continue
            raw = path.read_bytes()
            if not raw:
                continue
            if raw[:4] == b"PK\x03\x04" and path.suffix.lower() == ".zip":
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    members = [m for m in sorted(zf.namelist())
                               if not m.endswith("/") and self._is_valid_data_member(m)]
                    processed = [m for m in members if Path(m).name.lower().startswith("processed.")]
                    for inner in (processed or members):
                        data = zf.read(inner)
                        if data:
                            discovered.append((f"{path.stem}__{Path(inner).name}", data))
            elif self._is_valid_data_member(path.name):
                discovered.append((path.name, raw))
        return discovered

    def _read_bytes_to_df(self, filename: str, raw: bytes) -> pd.DataFrame:
        ext = Path(filename).suffix.lower()
        na_vals = list(self.missing_tokens)

        if raw[:4] == b"PAR1" or ext == ".parquet":
            return pd.read_parquet(io.BytesIO(raw))

        if (raw[:4] == b"PK\x03\x04" or raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
                or ext in {".xlsx", ".xls"}):
            return pd.read_excel(io.BytesIO(raw), na_values=na_vals, keep_default_na=False)

        detection = from_bytes(raw).best()
        text = str(detection) if detection is not None else raw.decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            raise ValueError("Empty file.")

        if text.lstrip().startswith(("[", "{")) or ext in {".json", ".jsonl"}:
            try:
                return pd.read_json(io.StringIO(text))
            except ValueError:
                return pd.read_json(io.StringIO(text), lines=True)

        if any(ln.lower().startswith("@relation") for ln in lines[:15]) or ext == ".arff":
            data, _ = arff.loadarff(io.StringIO(text))
            df = pd.DataFrame(data)
            for col in df.select_dtypes(include=["object", "string"]).columns:
                df[col] = df[col].map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
            return df

        sample = "\n".join(lines[:20])
        best_sep = max([",", ";", "\t", "|", " "], key=lambda d: sample.count(d))
        sep = r"\s+" if best_sep == " " else best_sep
        df = pd.read_csv(io.StringIO(text), sep=sep, engine="python",
                         na_values=na_vals, keep_default_na=False)
        if self._header_is_actually_data(df.columns):
            df = pd.read_csv(io.StringIO(text), sep=sep, engine="python", header=None,
                             na_values=na_vals, keep_default_na=False)
            df.columns = [f"col_{i}" for i in range(df.shape[1])]
        return df

    @staticmethod
    def _header_is_actually_data(columns) -> bool:
        numeric = 0
        for col in columns:
            try:
                float(str(col).strip())
                numeric += 1
            except ValueError:
                pass
        return (numeric / max(len(columns), 1)) > 0.5

    # --------------------------------------------------------------- cleaning
    def _clean_raw_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)

        for col in df.select_dtypes(include=["object", "string", "category"]).columns:
            s = df[col].astype("object")
            s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            s = s.map(lambda v: np.nan if (isinstance(v, str) and v in self.missing_tokens) else v)
            non_null = s.dropna()
            if len(non_null) == 0:
                df[col] = s
                continue
            cand = pd.to_numeric(
                non_null.astype(str).str.replace(",", ".", regex=False).str.rstrip("%"),
                errors="coerce",
            )
            if cand.notna().all():
                coerced = pd.Series(np.nan, index=df.index, dtype="float64")
                coerced.loc[non_null.index] = cand.values
                df[col] = coerced
            else:
                if self.normalize_case:
                    s = s.map(lambda v: v.lower() if isinstance(v, str) else v)
                df[col] = s
        return df

    def _infer_target_column(self, df: pd.DataFrame, dataset_key: str) -> str:
        override = self._lookup(self.target_overrides, dataset_key)
        if override is not None:
            if override in df.columns:
                return override
            print(f"[WARN] {dataset_key}: override '{override}' absent -> inference fallback")

        n_rows = len(df)
        best_col, best_score = df.columns[-1], -999
        for idx, col in enumerate(df.columns):
            score = 0
            c = col.lower().replace("_", "").replace(" ", "").replace("-", "")
            n_unique = df[col].nunique(dropna=True)
            if n_unique < 2 or n_unique == n_rows or n_unique > min(30, int(0.2 * n_rows)):
                score -= 100
            if pd.api.types.is_float_dtype(df[col]):
                nn = df[col].dropna()
                if len(nn) and not np.all(nn % 1 == 0):
                    score -= 50
            if c in self.exact_target_keywords:
                score += 60
            elif any(kw in c for kw in self.substring_target_keywords):
                score += 35
            if idx == len(df.columns) - 1:
                score += 25
            elif idx == 0:
                score += 5
            if 2 <= n_unique <= 10:
                score += 15
            if score > best_score:
                best_score, best_col = score, col
        return best_col

    def _filter_features(self, X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        keep, dropped, n_rows = [], [], len(X)
        for col in X.columns:
            cl = col.lower().strip()
            if cl in self.id_column_names or cl.startswith("unnamed:"):
                dropped.append(col)
                continue
            if (pd.api.types.is_integer_dtype(X[col]) and X[col].nunique(dropna=True) == n_rows
                    and X[col].is_monotonic_increasing):
                dropped.append(col)
                continue
            if not pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique(dropna=True) > self.max_categories:
                dropped.append(col)
                continue
            keep.append(col)
        return X[keep].copy(), dropped

    # ----------------------------------------------------------- preprocessor
    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """Median/MICE + Robust|Standard scaler for numerics, mode + one-hot for categoricals."""
        numeric = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()

        if self.imputation == "mice":
            num_imputer = IterativeImputer(
                estimator=BayesianRidge(), initial_strategy="median", max_iter=15,
                random_state=self.random_state, keep_empty_features=True,
            )
        elif self.imputation == "knn":
            num_imputer = KNNImputer(n_neighbors=5, keep_empty_features=True)
        else:
            num_imputer = SimpleImputer(strategy="median", keep_empty_features=True)

        num_scaler = RobustScaler() if self.scaler == "robust" else StandardScaler()
        transformers = []
        if numeric:
            transformers.append(("num", Pipeline([
                ("writable", FunctionTransformer(_writable_float, feature_names_out="one-to-one")),
                ("imputer", num_imputer),
                ("scaler", num_scaler),
            ]), numeric))
        if categorical:
            transformers.append(("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical))
        return ColumnTransformer(transformers=transformers, remainder="drop")

    # ------------------------------------------------------------------ export
    def _save_cleaned_copy(self, dataset_key, target_col, le, X_tr, y_tr, ab_tr, sc_tr,
                           X_te, y_te, ab_te, sc_te) -> dict[str, str]:
        splits = self.output_dir / "splits"
        splits.mkdir(parents=True, exist_ok=True)

        tr = X_tr.copy()
        tr[target_col] = le.inverse_transform(y_tr)
        tr["is_aberrant"], tr["anomaly_score"] = ab_tr, np.round(sc_tr, 5)
        te = X_te.copy()
        te[target_col] = le.inverse_transform(y_te)
        te["is_aberrant"], te["anomaly_score"] = ab_te, np.round(sc_te, 5)

        tr_path, te_path = splits / f"{dataset_key}_train.csv", splits / f"{dataset_key}_test.csv"
        tr.to_csv(tr_path, index=False)
        te.to_csv(te_path, index=False)
        comb = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
        comb_path = self.output_dir / f"{dataset_key}_cleaned.csv"
        comb.to_csv(comb_path, index=False)
        return {"combined_csv": str(comb_path), "train_csv": str(tr_path), "test_csv": str(te_path)}

    # -------------------------------------------------------------- main entry
    def load_all(self, test_size: Optional[float] = None, random_state: Optional[int] = None) -> dict:
        test_size = self.test_size if test_size is None else test_size
        random_state = self.random_state if random_state is None else random_state
        datasets: dict = {}

        for filename, raw in self._discover_files():
            key = Path(filename).stem
            try:
                df = self._read_bytes_to_df(filename, raw)
                raw_rows = len(df)
                df = self._clean_raw_dataframe(df)
                if df.shape[0] < 20 or df.shape[1] < 2:
                    print(f"[SKIPPED] {filename}: too few rows/cols {df.shape}")
                    continue

                target = self._infer_target_column(df, key)
                before = len(df)
                df = df.dropna(subset=[target]).copy()
                dropped_missing_target = before - len(df)

                X_all = df.drop(columns=[target])
                y_series = df[target]
                X_filt, dropped_ids = self._filter_features(X_all)
                raw_feature_count = X_filt.shape[1]

                dup = 0
                if self.deduplicate:
                    comb = X_filt.copy()
                    comb["__t__"] = y_series.values
                    n0 = len(comb)
                    comb = comb.drop_duplicates().reset_index(drop=True)
                    dup = n0 - len(comb)
                    y_series = comb.pop("__t__")
                    X_filt = comb
                else:
                    X_filt = X_filt.reset_index(drop=True)
                    y_series = y_series.reset_index(drop=True)

                nunique = X_filt.nunique(dropna=True)
                dropped_const = nunique[nunique <= 1].index.tolist()
                X_clean = X_filt.loc[:, nunique > 1].copy()

                counts = y_series.value_counts()
                rare = counts[counts < 2].index.tolist()
                mask = ~y_series.isin(rare)
                rare_rows = int((~mask).sum())
                X_clean = X_clean.loc[mask].reset_index(drop=True)
                y_series = y_series.loc[mask].reset_index(drop=True)

                if X_clean.shape[0] < 20 or X_clean.shape[1] < 1 or y_series.nunique() < 2:
                    print(f"[SKIPPED] {filename}: insufficient data after cleaning")
                    continue

                le = LabelEncoder()
                y = le.fit_transform(y_series.astype(str))

                numeric = X_clean.select_dtypes(include=[np.number]).columns.tolist()
                categorical = X_clean.select_dtypes(exclude=[np.number]).columns.tolist()
                missing_cells = int(X_clean.isna().sum().sum())
                missing_pct = float(missing_cells / X_clean.size * 100.0)
                dist = y_series.astype(str).value_counts().to_dict()
                ir = round(max(dist.values()) / min(dist.values()), 2)
                min_class = int(min(dist.values()))

                X_tr_raw, X_te_raw, y_tr_raw, y_te = train_test_split(
                    X_clean, y, test_size=test_size, random_state=random_state, stratify=y,
                )

                cleaner = ModelBasedDataCleaner(
                    aberrant_action=self.aberrant_action, contamination=self.contamination,
                    min_class_samples=2, imputation=self.imputation, random_state=random_state,
                ).fit(X_tr_raw)

                X_tr_clean, y_tr, ab_tr, sc_tr, ab_removed = cleaner.clean_train(X_tr_raw, y_tr_raw)
                X_te_clean, ab_te, sc_te = cleaner.clean_test(X_te_raw)

                saved = {}
                if self.save_cleaned_copies:
                    saved = self._save_cleaned_copy(key, target, le, X_tr_clean, y_tr, ab_tr, sc_tr,
                                                    X_te_clean, y_te, ab_te, sc_te)

                unfitted = self.build_preprocessor(X_tr_clean)
                pre = clone(unfitted)
                X_train = pre.fit_transform(X_tr_clean)
                X_test = pre.transform(X_te_clean)
                try:
                    feat_out = pre.get_feature_names_out().tolist()
                except Exception:
                    feat_out = [f"f_{i}" for i in range(X_train.shape[1])]

                metadata = {
                    "dataset_key": key, "source_file": filename, "inferred_target": target,
                    "raw_rows": raw_rows, "dropped_missing_target": dropped_missing_target,
                    "duplicates_removed": dup, "rare_class_rows_removed": rare_rows,
                    "clean_rows_pre_split": len(y),
                    "aberrant_train_removed": int(ab_removed),
                    "aberrant_train_flagged": int(ab_tr.sum()),
                    "aberrant_test_flagged": int(ab_te.sum()),
                    "final_train_rows": int(len(y_tr)), "final_test_rows": int(len(y_te)),
                    "raw_features": raw_feature_count, "clean_features": X_clean.shape[1],
                    "numeric_features": len(numeric), "categorical_features": len(categorical),
                    "encoded_features": X_train.shape[1],
                    "dropped_id_cols": dropped_ids, "dropped_const_cols": dropped_const,
                    "missing_cells_imputed": missing_cells, "missing_pct": round(missing_pct, 2),
                    "n_classes": len(le.classes_), "classes": le.classes_.tolist(),
                    "class_distribution": dist, "imbalance_ratio": ir,
                    "min_class_count": min_class,
                    "cv_k": int(max(2, min(5, min_class))),
                    "imputation": self.imputation, "scaler": self.scaler,
                    "aberrant_action": self.aberrant_action,
                    "saved_paths": saved,
                }

                datasets[key] = {
                    "X_train": X_train, "X_test": X_test, "y_train": y_tr, "y_test": y_te,
                    "X_train_clean": X_tr_clean, "X_test_clean": X_te_clean,
                    "X_raw": X_clean, "y_raw": y,
                    "cleaner": cleaner, "preprocessor": pre, "unfitted_preprocessor": unfitted,
                    "label_encoder": le, "classes": le.classes_.tolist(),
                    "feature_names_raw": X_clean.columns.tolist(),
                    "feature_names_out": feat_out,
                    "inferred_target": target,
                    "shape_after_prep": (X_train.shape[0] + X_test.shape[0], X_train.shape[1]),
                    "metadata": metadata,
                }

                print(f"[READY] {key:<44} target={target:<14} "
                      f"{len(y_tr):>4}tr/{len(y_te):>3}te nodes {X_clean.shape[1]:>2}->{X_train.shape[1]:>2} "
                      f"miss={missing_pct:>5.2f}% IR={ir:>5.2f}:1 k={metadata['cv_k']} "
                      f"aberrant(kept)={int(ab_tr.sum())}")
            except Exception as exc:  # noqa: BLE001
                print(f"[FAILED] {filename}: {exc}")

        return datasets

    # ----------------------------------------------------------------- reports
    @staticmethod
    def build_summary_dataframe(datasets: dict) -> pd.DataFrame:
        rows = []
        for entry in datasets.values():
            m = entry["metadata"]
            rows.append({
                "Dataset": m["dataset_key"], "Source File": m["source_file"],
                "Target": m["inferred_target"], "Raw Rows": m["raw_rows"],
                "Duplicates Removed": m["duplicates_removed"],
                "Aberrant Flagged (train)": m["aberrant_train_flagged"],
                "Aberrant Flagged (test)": m["aberrant_test_flagged"],
                "Train Rows": m["final_train_rows"], "Test Rows": m["final_test_rows"],
                "Clean Features": m["clean_features"], "Encoded Dim": m["encoded_features"],
                "Missing Imputed (%)": m["missing_pct"], "Classes": m["n_classes"],
                "Imbalance Ratio (Maj:Min)": f"{m['imbalance_ratio']:.2f}:1",
                "CV k": m["cv_k"],
            })
        return pd.DataFrame(rows)

    @classmethod
    def export_summary_table(cls, datasets: dict, csv_path: Optional[str] = None,
                             markdown_path: Optional[str] = None) -> pd.DataFrame:
        summary = cls.build_summary_dataframe(datasets)
        if csv_path:
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            summary.to_csv(csv_path, index=False)
        if markdown_path:
            headers = summary.columns.tolist()
            lines = ["| " + " | ".join(headers) + " |",
                     "| " + " | ".join(["---"] * len(headers)) + " |"]
            for _, row in summary.iterrows():
                lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
            Path(markdown_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return summary


if __name__ == "__main__":
    pipe = UniversalDatasetPipeline(
        deduplicate=True,
        aberrant_action="flag",   # keep outliers: they are the pathology
        contamination=0.05,
        imputation="mice",        # model-based, not mean/median
        scaler="robust",          # preserves extreme biomarkers
        save_cleaned_copies=True,
    )
    data = pipe.load_all()
    print(f"\nLoaded {len(data)} dataset(s) from {pipe.data_dir}")
    if data:
        out = pipe.output_dir
        out.mkdir(parents=True, exist_ok=True)
        summary = pipe.export_summary_table(
            data, csv_path=str(out / "cleaning_report.csv"),
            markdown_path=str(out / "cleaning_report.md"),
        )
        print(summary.drop(columns=["Source File"], errors="ignore").to_string(index=False))
