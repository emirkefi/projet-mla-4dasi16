import io
import zipfile
import warnings
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy.io import arff
from charset_normalizer import from_bytes

# Required by scikit-learn to unlock IterativeImputer (MICE model-based imputation)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

# Suppress non-critical library deprecation/convergence warnings during batch ingestion
warnings.filterwarnings("ignore")


def _to_writable_float_array(X) -> np.ndarray:
    """Returns a writeable float64 NumPy copy (prevents pandas 3.x read-only CoW buffer errors)."""
    return np.array(X, dtype=float, copy=True)


# =============================================================================
# MODEL-BASED DATA CLEANER (ML Imputation + ML Aberrant/Outlier Detection)
# =============================================================================
class ModelBasedDataCleaner:
    """
    Leak-free, model-driven data cleaner that learns strictly from training data:

    1. Missing Value Imputation:
       - Numeric features     -> IterativeImputer with BayesianRidge regression
                                 (MICE: predicts each missing feature from all others).
       - Categorical features -> RandomForestClassifier trained on observed rows
                                 (falls back to most-frequent mode if a column has
                                 too few observed samples or only one unique class).
    2. Aberrant / Outlier Data Detection:
       - Fits an IsolationForest on the imputed & standardized multivariate feature
         space of the training split to flag anomalous/aberrant records.
       - On the training split, aberrant records can be dropped (with a class-safety
         guard so no rare class drops below `min_class_samples`), clipped to normal
         quantile bounds, or only flagged.
       - On the test split, aberrant records are ONLY flagged (never dropped) so
         downstream test evaluation remains unbiased.
    """

    def __init__(
        self,
        aberrant_action: str = "drop",
        contamination: Union[str, float] = 0.05,
        min_class_samples: int = 2,
        random_state: int = 42,
    ):
        # How to handle aberrant rows in TRAIN: "drop", "clip", or "flag"
        if aberrant_action not in {"drop", "clip", "flag"}:
            raise ValueError("aberrant_action must be one of {'drop', 'clip', 'flag'}")
        self.aberrant_action = aberrant_action
        # Expected proportion of aberrant records for IsolationForest (0.05 = top 5% most anomalous;
        # safer than "auto", which can aggressively flag 20–35% of rows on small/categorical clinical tables)
        self.contamination = contamination
        # Safety floor: never drop aberrant training rows if doing so leaves a class < this count
        self.min_class_samples = min_class_samples
        # Fixed random seed for 100% reproducible imputation and outlier detection
        self.random_state = random_state

        # Attributes populated during fit()
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.num_imputer: Optional[IterativeImputer] = None
        self.cat_mode_fill_: dict[str, str] = {}
        self.cat_models_: dict[str, tuple[RandomForestClassifier, list[str], Optional[OrdinalEncoder]]] = {}
        self.anomaly_encoder_: Optional[OrdinalEncoder] = None
        self.anomaly_scaler_: Optional[StandardScaler] = None
        self.anomaly_detector_: Optional[IsolationForest] = None
        self.clip_bounds_: dict[str, tuple[float, float]] = {}

    def _build_anomaly_matrix(self, X_imputed: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """Converts imputed mixed-type features into a scaled numeric matrix for IsolationForest."""
        parts = []

        # 1. Include numeric features (copy=True ensures writeable NumPy arrays under pandas 3.x CoW)
        if self.numeric_cols:
            parts.append(X_imputed[self.numeric_cols].to_numpy(dtype=float, copy=True))

        # 2. Convert categorical features into numeric codes so IsolationForest can score them too
        if self.categorical_cols:
            cat_df = X_imputed[self.categorical_cols].astype(str)
            if fit:
                self.anomaly_encoder_ = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )
                cat_encoded = self.anomaly_encoder_.fit_transform(cat_df)
            else:
                cat_encoded = self.anomaly_encoder_.transform(cat_df)
            parts.append(np.array(cat_encoded, dtype=float, copy=True))

        # Horizontally stack numeric and encoded categorical features
        matrix = np.hstack(parts)

        # Standardize features so high-magnitude columns (e.g., platelets) do not dominate isolation splits
        if fit:
            self.anomaly_scaler_ = StandardScaler()
            return self.anomaly_scaler_.fit_transform(matrix)
        return self.anomaly_scaler_.transform(matrix)

    def fit(self, X_train: pd.DataFrame) -> "ModelBasedDataCleaner":
        """Fits ML imputers and the IsolationForest anomaly detector strictly on training data."""
        X = X_train.copy()
        self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        # --- STEP A: Fit model-based numeric imputer (MICE with BayesianRidge) ---
        if self.numeric_cols:
            self.num_imputer = IterativeImputer(
                estimator=BayesianRidge(),       # Regularized Bayesian linear model for each feature
                initial_strategy="median",       # Robust starting fill before iterative regression
                max_iter=15,                     # Chained equation rounds to reach convergence
                random_state=self.random_state,
                keep_empty_features=True,        # Never silently drop an all-NaN column
            )
            # Extract a writeable float64 NumPy copy (avoids pandas 3.x read-only buffer errors)
            X_num_arr = X[self.numeric_cols].to_numpy(dtype=float, copy=True)
            X_num_imp = pd.DataFrame(
                self.num_imputer.fit_transform(X_num_arr),
                columns=self.numeric_cols,
                index=X.index,
            )
            # Store 1st and 99th percentile bounds in case aberrant_action == "clip"
            for col in self.numeric_cols:
                low, high = np.percentile(X_num_imp[col], [1, 99])
                self.clip_bounds_[col] = (float(low), float(high))
        else:
            X_num_imp = pd.DataFrame(index=X.index)

        # --- STEP B: Fit model-based categorical imputers (RandomForestClassifier per column) ---
        self.cat_mode_fill_ = {}
        self.cat_models_ = {}
        for col in self.categorical_cols:
            non_null = X[col].dropna()
            # Always store the most-frequent category as a safe fallback
            self.cat_mode_fill_[col] = str(non_null.mode().iloc[0]) if len(non_null) > 0 else "missing"

            # Only train a classifier if this column has enough observed rows & >= 2 distinct classes
            obs_mask = X[col].notna()
            other_cats = [c for c in self.categorical_cols if c != col]
            has_predictors = bool(self.numeric_cols or other_cats)

            if has_predictors and obs_mask.sum() >= 10 and X.loc[obs_mask, col].nunique() >= 2:
                # Build predictor features from imputed numerics + temporarily mode-filled other categoricals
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

                Z_obs = np.hstack(pred_parts)
                y_obs = X.loc[obs_mask, col].astype(str).to_numpy(copy=True)

                # Train a compact RandomForestClassifier to predict missing values of this categorical feature
                clf = RandomForestClassifier(
                    n_estimators=50,
                    max_depth=8,
                    random_state=self.random_state,
                    n_jobs=1,
                )
                clf.fit(Z_obs, y_obs)
                self.cat_models_[col] = (clf, other_cats, ord_enc)

        # --- STEP C: Impute training data so we can fit IsolationForest on complete records ---
        X_train_imputed = self.impute(X)
        Z_anom = self._build_anomaly_matrix(X_train_imputed, fit=True)

        # Fit IsolationForest to learn the multivariate region of normal patient profiles
        self.anomaly_detector_ = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.anomaly_detector_.fit(Z_anom)
        return self

    def impute(self, X_df: pd.DataFrame) -> pd.DataFrame:
        """Applies the trained ML imputers (BayesianRidge MICE + RandomForest) without refitting."""
        X = X_df.copy()

        # 1. Impute numeric features using the fitted IterativeImputer (copy=True for pandas 3.x CoW)
        if self.numeric_cols and self.num_imputer is not None:
            X_num_arr = X[self.numeric_cols].to_numpy(dtype=float, copy=True)
            X_num_imp = pd.DataFrame(
                self.num_imputer.transform(X_num_arr),
                columns=self.numeric_cols,
                index=X.index,
            )
            X[self.numeric_cols] = X_num_imp
        else:
            X_num_imp = pd.DataFrame(index=X.index)

        # 2. Impute categorical features using each column's trained RandomForestClassifier (or mode fallback)
        if self.categorical_cols:
            # Prepare mode-filled helper copies of all categorical columns for cross-column prediction
            cat_temp_filled = pd.DataFrame(index=X.index)
            for col in self.categorical_cols:
                cat_temp_filled[col] = X[col].fillna(self.cat_mode_fill_[col]).astype(str)

            for col in self.categorical_cols:
                miss_mask = X[col].isna()
                if not miss_mask.any():
                    # Still cast cleanly to string so output dtypes stay consistent
                    X[col] = X[col].astype(str)
                    continue

                if col in self.cat_models_:
                    clf, other_cats, ord_enc = self.cat_models_[col]
                    pred_parts = []
                    if self.numeric_cols:
                        pred_parts.append(X_num_imp.loc[miss_mask].to_numpy(dtype=float, copy=True))
                    if other_cats and ord_enc is not None:
                        pred_parts.append(ord_enc.transform(cat_temp_filled.loc[miss_mask, other_cats]))
                    Z_miss = np.hstack(pred_parts)
                    # Fill only the missing entries with model predictions
                    X.loc[miss_mask, col] = clf.predict(Z_miss)
                else:
                    # Safe fallback to training mode
                    X.loc[miss_mask, col] = self.cat_mode_fill_[col]

                X[col] = X[col].astype(str)

        return X

    def detect_aberrant(self, X_imputed: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Scores imputed rows using the fitted IsolationForest.
        Returns:
            is_aberrant (bool ndarray): True where IsolationForest predicts -1 (outlier/aberrant).
            anomaly_scores (float ndarray): Continuous normality score (lower / negative = more aberrant).
        """
        Z_anom = self._build_anomaly_matrix(X_imputed, fit=False)
        preds = self.anomaly_detector_.predict(Z_anom)
        scores = self.anomaly_detector_.decision_function(Z_anom)
        return (preds == -1), scores

    def clean_train(
        self, X_train: pd.DataFrame, y_train: np.ndarray
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, int]:
        """
        Imputes missing values and handles aberrant rows on the training split.
        Returns: (X_train_clean, y_train_clean, is_aberrant_kept, anomaly_scores_kept, n_removed)
        """
        X_imp = self.impute(X_train)
        is_aberrant, scores = self.detect_aberrant(X_imp)
        n_removed = 0

        if self.aberrant_action == "drop" and is_aberrant.any():
            # Class-safety guard: drop the most anomalous rows first, but never drop a row
            # if its class would fall below `self.min_class_samples` (protects rare classes).
            class_counts = pd.Series(y_train).value_counts().to_dict()
            keep_mask = np.ones(len(X_imp), dtype=bool)

            # Process aberrant rows from lowest (most anomalous) score to highest
            aberrant_positions = np.where(is_aberrant)[0]
            aberrant_positions = aberrant_positions[np.argsort(scores[aberrant_positions])]

            for pos in aberrant_positions:
                cls = y_train[pos]
                if class_counts[cls] > self.min_class_samples:
                    keep_mask[pos] = False
                    class_counts[cls] -= 1
                    n_removed += 1

            X_imp = X_imp.iloc[keep_mask].reset_index(drop=True)
            y_train = y_train[keep_mask]
            is_aberrant = is_aberrant[keep_mask]
            scores = scores[keep_mask]

        elif self.aberrant_action == "clip" and is_aberrant.any():
            # Winsorize numeric values of aberrant rows to training [1st, 99th] percentile bounds
            for col in self.numeric_cols:
                low, high = self.clip_bounds_[col]
                X_imp.loc[is_aberrant, col] = X_imp.loc[is_aberrant, col].clip(lower=low, upper=high)

        return X_imp.reset_index(drop=True), y_train, is_aberrant, scores, n_removed

    def clean_test(self, X_test: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Applies train-fitted ML imputation and flags (never drops) aberrant test records.
        Returns: (X_test_clean, is_aberrant, anomaly_scores)
        """
        X_imp = self.impute(X_test)
        is_aberrant, scores = self.detect_aberrant(X_imp)
        return X_imp.reset_index(drop=True), is_aberrant, scores


# =============================================================================
# AUTOMATED UNIVERSAL DATASET INGESTION & PREPROCESSING PIPELINE
# =============================================================================
class UniversalDatasetPipeline:
    """
    Zero-config ingestion, model-based cleaning, and leak-free preprocessing pipeline
    for tabular classification datasets (CSV, TSV, XLSX, XLS, Parquet, JSON, ARFF,
    DATA, TXT, and ZIP archives).

    Saves clean, human-readable copies of every dataset to `output_dir` without ever
    modifying the original raw files.
    """

    # Whitelisted tabular dataset extensions
    DATA_EXTENSIONS = {
        ".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl", ".arff", ".data", ".txt"
    }
    # Extensions that belong to code, documentation, or UCI metadata rather than data tables
    IGNORED_EXTENSIONS = {
        ".py", ".pyc", ".md", ".rst", ".names", ".readme", ".cost", ".delay",
        ".expense", ".group", ".mod", ".bak", ".yaml", ".yml", ".toml", ".lock",
        ".cfg", ".ini", ".sh", ".ipynb", ".pdf", ".png", ".jpg", ".svg"
    }
    # Specific filenames to skip (including our own generated reports so re-runs are idempotent)
    IGNORED_FILENAMES = {
        "index", "warning", "ask-detrano", "readme", "license",
        "notedup", "noteduplicates.txt", "requirements.txt",
        "dataset_summary.csv", "cleaning_report.csv"
    }
    # Folder names to skip during recursive directory scanning
    IGNORED_PATH_PARTS = {
        "costs", "__pycache__", ".git", ".venv", "venv",
        "cleaned_datasets", "results", "catboost_info"
    }

    def __init__(
        self,
        data_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        max_categories: int = 25,
        deduplicate: bool = True,
        normalize_case: bool = True,
        aberrant_action: str = "drop",
        contamination: Union[str, float] = 0.05,
        save_cleaned_copies: bool = True,
        target_overrides: Optional[dict[str, str]] = None,
    ):
        # Resolve raw data directory: prefer ./datasets if it exists, else script's folder
        base_dir = Path(__file__).resolve().parent
        if data_dir is None:
            datasets_subdir = base_dir / "datasets"
            self.data_dir = datasets_subdir if datasets_subdir.is_dir() else base_dir
        else:
            self.data_dir = Path(data_dir)

        # Resolve output directory where cleaned dataset copies will be saved
        self.output_dir = Path(output_dir) if output_dir else (base_dir / "cleaned_datasets")
        # Ensure our chosen output directory is never re-ingested on future runs
        self.ignored_path_parts = set(self.IGNORED_PATH_PARTS) | {self.output_dir.name.lower()}

        self.max_categories = max_categories
        self.deduplicate = deduplicate
        self.normalize_case = normalize_case
        self.aberrant_action = aberrant_action
        self.contamination = contamination
        self.save_cleaned_copies = save_cleaned_copies
        self.target_overrides = target_overrides or {}

        # Exact normalized target column names (lowercase, punctuation stripped)
        self.exact_target_keywords = {
            "target", "class", "outcome", "diagnosis", "status", "label",
            "y", "num", "result", "classification", "stage", "survived",
            "mortality", "deathevent", "diabetic", "ckd", "selector"
        }
        # Substring target keywords — intentionally excludes risk-factor feature names
        # like 'diabetes', 'cancer', or 'stroke' that often appear as predictor columns.
        self.substring_target_keywords = {
            "target", "class", "outcome", "diagnosis", "label",
            "classification", "deathevent", "survived", "mortality", "diabetic"
        }
        # Explicit missing-value tokens — 'none'/'None' is intentionally excluded so valid
        # survey answers (e.g., PhysicallyActive = 'none') are not erased.
        self.missing_tokens = {
            "?", "NA", "N/A", "na", "n/a", "nan", "NaN", "null", "NULL",
            "-", "--", ".", "unknown", "Unknown", ""
        }
        # Explicit row-identifier column names to drop before deduplication & modeling
        self.id_column_names = {
            "id", "patient_id", "patientid", "index", "unnamed: 0", "case_id", ""
        }

    # -------------------------------------------------------------------------
    # 1. UNIVERSAL FILE DISCOVERY & FORMAT-AWARE READER
    # -------------------------------------------------------------------------
    def _is_valid_data_member(self, member_path: str) -> bool:
        """Returns True if a file path looks like a tabular dataset rather than docs/code/metadata."""
        p = Path(member_path)
        name_lower = p.name.lower()
        ext_lower = p.suffix.lower()

        if name_lower.startswith(".") or name_lower in self.IGNORED_FILENAMES:
            return False
        if any(part.startswith(".") or part.lower() in self.ignored_path_parts for part in p.parts[:-1]):
            return False
        if ext_lower in self.IGNORED_EXTENSIONS:
            return False
        return ext_lower in self.DATA_EXTENSIONS

    def _discover_files(self) -> list[tuple[str, bytes]]:
        """Recursively locates all tabular data files and unpacks .zip archives in memory."""
        discovered: list[tuple[str, bytes]] = []
        for path in sorted(self.data_dir.rglob("*")):
            # Skip directories and hidden files
            if not path.is_file() or path.name.startswith("."):
                continue
            # Skip any hidden folders (e.g., .zed, .vscode, .venv) and ignored output folders
            rel_parts = path.relative_to(self.data_dir).parts[:-1]
            if any(part.startswith(".") or part.lower() in self.ignored_path_parts for part in rel_parts):
                continue

            raw_bytes = path.read_bytes()
            if not raw_bytes:
                continue

            # Check ZIP magic bytes (PK\x03\x04) AND .zip suffix so Excel .xlsx files are not unzipped
            if raw_bytes[:4] == b"PK\x03\x04" and path.suffix.lower() == ".zip":
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    members = [
                        m for m in sorted(zf.namelist())
                        if not m.endswith("/") and self._is_valid_data_member(m)
                    ]
                    # If a UCI archive bundles both raw multi-line .data files and clean
                    # processed.*.data files (e.g., heart+disease.zip), keep only the processed ones.
                    processed_members = [
                        m for m in members if Path(m).name.lower().startswith("processed.")
                    ]
                    selected_members = processed_members if processed_members else members

                    for inner_name in selected_members:
                        inner_bytes = zf.read(inner_name)
                        if inner_bytes:
                            discovered.append((f"{path.stem}__{Path(inner_name).name}", inner_bytes))
            elif self._is_valid_data_member(path.name):
                discovered.append((path.name, raw_bytes))

        return discovered

    def _read_bytes_to_df(self, filename: str, raw_bytes: bytes) -> pd.DataFrame:
        """Detects binary vs. text formats via magic bytes/extension and loads into a DataFrame."""
        ext = Path(filename).suffix.lower()
        na_vals = list(self.missing_tokens)

        # 1. Apache Parquet (magic bytes: PAR1)
        if raw_bytes[:4] == b"PAR1" or ext == ".parquet":
            return pd.read_parquet(io.BytesIO(raw_bytes))

        # 2. Excel spreadsheets (.xlsx uses ZIP header PK\x03\x04; legacy .xls uses OLE2 header)
        if (
            raw_bytes[:4] == b"PK\x03\x04"
            or raw_bytes[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
            or ext in {".xlsx", ".xls"}
        ):
            # keep_default_na=False ensures pandas uses ONLY our curated missing_tokens
            return pd.read_excel(io.BytesIO(raw_bytes), na_values=na_vals, keep_default_na=False)

        # 3. Auto-detect character encoding (UTF-8, Latin-1, Windows-1252, etc.) and decode to text
        detection = from_bytes(raw_bytes).best()
        text = str(detection) if detection is not None else raw_bytes.decode("utf-8", errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Empty file.")

        # 4. JSON / JSON Lines
        if text.lstrip().startswith(("[", "{")) or ext in {".json", ".jsonl"}:
            try:
                return pd.read_json(io.StringIO(text))
            except ValueError:
                return pd.read_json(io.StringIO(text), lines=True)

        # 5. Weka ARFF format (common in UCI repositories such as Messidor)
        if any(line.lower().startswith("@relation") for line in lines[:15]) or ext == ".arff":
            data, _ = arff.loadarff(io.StringIO(text))
            df = pd.DataFrame(data)
            # scipy.io.arff returns nominal attributes as raw bytes; decode them to UTF-8 strings
            for col in df.select_dtypes(include=["object", "string"]).columns:
                df[col] = df[col].map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
            return df

        # 6. Delimited text (CSV, TSV, DATA, TXT) — sniff the most frequent separator in first 20 lines
        sample = "\n".join(lines[:20])
        delimiters = [",", ";", "\t", "|", " "]
        best_sep = max(delimiters, key=lambda d: sample.count(d))
        sep_arg = r"\s+" if best_sep == " " else best_sep

        df = pd.read_csv(
            io.StringIO(text),
            sep=sep_arg,
            engine="python",
            na_values=na_vals,
            keep_default_na=False,
        )

        # If >50% of parsed header names are numbers, the file had no header row — re-read with header=None
        if self._header_is_actually_data(df.columns):
            df = pd.read_csv(
                io.StringIO(text),
                sep=sep_arg,
                engine="python",
                header=None,
                na_values=na_vals,
                keep_default_na=False,
            )
            df.columns = [f"col_{i}" for i in range(df.shape[1])]

        return df

    @staticmethod
    def _header_is_actually_data(columns) -> bool:
        """Returns True if >50% of column labels parse as numbers (indicating a headerless file)."""
        numeric_headers = 0
        for col in columns:
            try:
                float(str(col).strip())
                numeric_headers += 1
            except ValueError:
                pass
        return (numeric_headers / max(len(columns), 1)) > 0.5

    # -------------------------------------------------------------------------
    # 2. STRUCTURAL SCHEMA CLEANING, TARGET INFERENCE & FEATURE FILTERING
    # -------------------------------------------------------------------------
    def _clean_raw_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans headers, strips stray whitespace/tabs, normalizes missing tokens, and fixes numeric strings."""
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]

        # Drop completely blank rows or completely blank columns
        df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)

        # Process all text columns (compatible with both pandas 2.x object and pandas 3.x StringDtype)
        text_cols = df.select_dtypes(include=["object", "string", "category"]).columns
        for col in text_cols:
            series = df[col].astype("object")
            # Strip whitespace/tabs (e.g., '\t43', 'ckd\t') ONLY on strings so NaN never turns into "nan"
            series = series.map(lambda v: v.strip() if isinstance(v, str) else v)
            # Replace explicit missing tokens (e.g., '?', 'NA', '') with true np.nan
            series = series.map(lambda v: np.nan if (isinstance(v, str) and v in self.missing_tokens) else v)

            non_null = series.dropna()
            if len(non_null) == 0:
                df[col] = series
                continue

            # Strictly convert to numeric ONLY if 100% of non-null tokens parse as numbers
            # (fixes dirty numeric columns like pcv/wc/rc without corrupting mixed columns like Pdiabetes)
            numeric_candidate = pd.to_numeric(
                non_null.astype(str).str.replace(",", ".", regex=False).str.rstrip("%"),
                errors="coerce",
            )
            if numeric_candidate.notna().all():
                coerced = pd.Series(np.nan, index=df.index, dtype="float64")
                coerced.loc[non_null.index] = numeric_candidate.values
                df[col] = coerced
            else:
                # Normalize categorical casing (e.g., 'High'/'high' -> 'high') to merge duplicate labels
                if self.normalize_case:
                    series = series.map(lambda v: v.lower() if isinstance(v, str) else v)
                df[col] = series

        return df

    def _infer_target_column(self, df: pd.DataFrame, dataset_key: str) -> str:
        """Scores every column to identify the classification target, honoring explicit overrides."""
        if dataset_key in self.target_overrides:
            override = self.target_overrides[dataset_key]
            if override in df.columns:
                return override

        n_rows = len(df)
        best_col = df.columns[-1]
        best_score = -999

        for idx, col in enumerate(df.columns):
            score = 0
            col_clean = col.lower().replace("_", "").replace(" ", "").replace("-", "")
            n_unique = df[col].nunique(dropna=True)

            # Penalize constants, unique IDs, or continuous features with too many distinct values
            if n_unique < 2 or n_unique == n_rows or n_unique > min(30, int(0.2 * n_rows)):
                score -= 100
            if pd.api.types.is_float_dtype(df[col]):
                non_null = df[col].dropna()
                if len(non_null) > 0 and not np.all(non_null % 1 == 0):
                    score -= 50

            # Reward semantic target column names (exact match outweighs substring match)
            if col_clean in self.exact_target_keywords:
                score += 60
            elif any(kw in col_clean for kw in self.substring_target_keywords):
                score += 35

            # Positional prior: standard ML tables put the target in the final column
            if idx == len(df.columns) - 1:
                score += 25
            elif idx == 0:
                score += 5

            # Cardinality prior: typical binary or small multi-class labels have 2–10 classes
            if 2 <= n_unique <= 10:
                score += 15

            if score > best_score:
                best_score = score
                best_col = col

        return best_col

    def _filter_features(self, X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Removes explicit row-ID columns and high-cardinality free text before deduplication/encoding."""
        keep_cols: list[str] = []
        dropped_cols: list[str] = []
        n_rows = len(X)

        for col in X.columns:
            col_lower = col.lower().strip()
            # Drop known ID/index column names (e.g., 'id', 'Unnamed: 0')
            if col_lower in self.id_column_names or col_lower.startswith("unnamed:"):
                dropped_cols.append(col)
                continue
            # Drop monotonically increasing unique integer IDs (0, 1, 2, ..., N-1)
            if (
                pd.api.types.is_integer_dtype(X[col])
                and X[col].nunique(dropna=True) == n_rows
                and X[col].is_monotonic_increasing
            ):
                dropped_cols.append(col)
                continue
            # Drop high-cardinality text columns that would explode OneHotEncoding
            if not pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique(dropna=True) > self.max_categories:
                dropped_cols.append(col)
                continue
            keep_cols.append(col)

        return X[keep_cols].copy(), dropped_cols

    # -------------------------------------------------------------------------
    # 3. SCALING, ENCODING & CLEANED COPY EXPORT
    # -------------------------------------------------------------------------
    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """
        Builds a scikit-learn ColumnTransformer for final ML matrix preparation:
        - Numeric features     -> StandardScaler (zero mean, unit variance)
        - Categorical features -> OneHotEncoder (binary indicator columns, unseen-safe)
        (Includes safety fallback imputers in case this preprocessor is also used directly in CV.)
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        transformers = []
        if numeric_cols:
            transformers.append((
                "num",
                Pipeline([
                    # Copy into a writeable float64 array (prevents pandas 3.x CoW read-only errors)
                    ("writable", FunctionTransformer(_to_writable_float_array, feature_names_out="one-to-one")),
                    ("imputer", IterativeImputer(
                        estimator=BayesianRidge(),
                        initial_strategy="median",
                        max_iter=15,
                        random_state=42,
                        keep_empty_features=True,
                    )),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            ))

        if categorical_cols:
            transformers.append((
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical_cols,
            ))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    def _save_cleaned_dataset_copy(
        self,
        dataset_key: str,
        target_col: str,
        label_encoder: LabelEncoder,
        X_train_clean: pd.DataFrame,
        y_train_clean: np.ndarray,
        train_aberrant: np.ndarray,
        train_scores: np.ndarray,
        X_test_clean: pd.DataFrame,
        y_test: np.ndarray,
        test_aberrant: np.ndarray,
        test_scores: np.ndarray,
    ) -> dict[str, str]:
        """
        Writes human-readable cleaned copies of a dataset without modifying raw files:
        - `cleaned_datasets/<dataset>_cleaned.csv`         : Combined copy with `split`, `is_aberrant`, `anomaly_score`
        - `cleaned_datasets/splits/<dataset>_train.csv`    : Model-cleaned training split only
        - `cleaned_datasets/splits/<dataset>_test.csv`     : Train-imputed & anomaly-flagged test split only
        """
        splits_dir = self.output_dir / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)

        # Reconstruct human-readable target labels (e.g., 'ckd'/'notckd', 'yes'/'no')
        train_df = X_train_clean.copy()
        train_df[target_col] = label_encoder.inverse_transform(y_train_clean)
        train_df["is_aberrant"] = train_aberrant
        train_df["anomaly_score"] = np.round(train_scores, 5)
        train_df["split"] = "train"

        test_df = X_test_clean.copy()
        test_df[target_col] = label_encoder.inverse_transform(y_test)
        test_df["is_aberrant"] = test_aberrant
        test_df["anomaly_score"] = np.round(test_scores, 5)
        test_df["split"] = "test"

        # Save split-specific CSVs (drop the redundant 'split' column inside train/test files)
        train_path = splits_dir / f"{dataset_key}_train.csv"
        test_path = splits_dir / f"{dataset_key}_test.csv"
        train_df.drop(columns=["split"]).to_csv(train_path, index=False)
        test_df.drop(columns=["split"]).to_csv(test_path, index=False)

        # Save combined cleaned dataset copy with explicit train/test split provenance
        combined_path = self.output_dir / f"{dataset_key}_cleaned.csv"
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        combined_df.to_csv(combined_path, index=False)

        return {
            "combined_csv": str(combined_path),
            "train_csv": str(train_path),
            "test_csv": str(test_path),
        }

    # -------------------------------------------------------------------------
    # 4. END-TO-END ORCHESTRATION & SUMMARY EXPORT
    # -------------------------------------------------------------------------
    def load_all(self, test_size: float = 0.2, random_state: int = 42) -> dict:
        """
        Ingests, structurally cleans, deduplicates, splits, applies ML-based cleaning
        (BayesianRidge MICE + RandomForest imputation + IsolationForest aberrant detection),
        saves cleaned CSV copies, and returns model-ready arrays + profiling metadata.
        """
        datasets = {}
        files = self._discover_files()

        for filename, raw_bytes in files:
            dataset_key = Path(filename).stem
            try:
                # 1. Parse raw bytes into a DataFrame regardless of file format
                df = self._read_bytes_to_df(filename, raw_bytes)
                raw_rows = len(df)

                # 2. Apply structural schema cleaning (strip whitespace, normalize missing tokens & types)
                df = self._clean_raw_dataframe(df)
                if df.shape[0] < 20 or df.shape[1] < 2:
                    print(f"[SKIPPED] {filename}: Insufficient rows/columns after cleaning {df.shape}")
                    continue

                # 3. Infer the classification target and drop rows with missing target labels
                target_col = self._infer_target_column(df, dataset_key)
                before_target_drop = len(df)
                df = df.dropna(subset=[target_col]).copy()
                dropped_missing_target = before_target_drop - len(df)

                # 4. Drop row-ID / free-text columns BEFORE deduplication so identical records
                #    with distinct sequential IDs are still detected as duplicates.
                X_all = df.drop(columns=[target_col])
                y_series = df[target_col]
                X_filtered, dropped_id_cols = self._filter_features(X_all)
                raw_feature_count = X_filtered.shape[1]

                # 5. Remove exact duplicate rows BEFORE splitting to eliminate train-test leakage
                duplicates_removed = 0
                if self.deduplicate:
                    combined = X_filtered.copy()
                    combined["__target__"] = y_series.values
                    before_dedup = len(combined)
                    combined = combined.drop_duplicates().reset_index(drop=True)
                    duplicates_removed = before_dedup - len(combined)
                    y_series = combined.pop("__target__")
                    X_filtered = combined
                else:
                    X_filtered = X_filtered.reset_index(drop=True)
                    y_series = y_series.reset_index(drop=True)

                # 6. Drop zero-variance (constant) features after cleaning/deduplication
                nunique_feats = X_filtered.nunique(dropna=True)
                dropped_const_cols = nunique_feats[nunique_feats <= 1].index.tolist()
                X_clean = X_filtered.loc[:, nunique_feats > 1].copy()

                # 7. Drop ultra-rare classes (< 2 samples) so stratified splitting never crashes
                class_counts = y_series.value_counts()
                valid_classes = class_counts[class_counts >= 2].index
                valid_mask = y_series.isin(valid_classes)
                X_clean = X_clean.loc[valid_mask].reset_index(drop=True)
                y_series = y_series.loc[valid_mask].reset_index(drop=True)

                if X_clean.shape[0] < 20 or X_clean.shape[1] < 1 or y_series.nunique() < 2:
                    print(f"[SKIPPED] {filename}: Insufficient data after cleaning/deduplication")
                    continue

                # Encode string/integer class labels into 0..K-1 for scikit-learn models
                le = LabelEncoder()
                y = le.fit_transform(y_series.astype(str))

                # Measure pre-imputation missingness and class imbalance on deduplicated data
                numeric_cols = X_clean.select_dtypes(include=[np.number]).columns.tolist()
                categorical_cols = X_clean.select_dtypes(exclude=[np.number]).columns.tolist()
                missing_cells_before = int(X_clean.isna().sum().sum())
                missing_pct = float(missing_cells_before / X_clean.size * 100.0)
                final_class_counts = y_series.astype(str).value_counts().to_dict()
                imbalance_ratio = round(max(final_class_counts.values()) / min(final_class_counts.values()), 2)

                # 8. CRITICAL LEAK-FREE STEP: Stratified split BEFORE fitting any cleaning or scaling model
                X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
                    X_clean, y, test_size=test_size, random_state=random_state, stratify=y
                )

                # 9. Fit model-based cleaner ONLY on X_train_raw (MICE + RandomForest + IsolationForest)
                cleaner = ModelBasedDataCleaner(
                    aberrant_action=self.aberrant_action,
                    contamination=self.contamination,
                    min_class_samples=2,
                    random_state=random_state,
                )
                cleaner.fit(X_train_raw)

                # Clean training split (ML imputation + class-safe aberrant handling)
                X_train_clean, y_train, train_aberrant, train_scores, aberrant_train_removed = (
                    cleaner.clean_train(X_train_raw, y_train_raw)
                )
                # Clean test split (train-fitted ML imputation + flag aberrant rows without dropping)
                X_test_clean, test_aberrant, test_scores = cleaner.clean_test(X_test_raw)

                # 10. Save human-readable cleaned dataset copies into `cleaned_datasets/`
                saved_paths = {}
                if self.save_cleaned_copies:
                    saved_paths = self._save_cleaned_dataset_copy(
                        dataset_key=dataset_key,
                        target_col=target_col,
                        label_encoder=le,
                        X_train_clean=X_train_clean,
                        y_train_clean=y_train,
                        train_aberrant=train_aberrant,
                        train_scores=train_scores,
                        X_test_clean=X_test_clean,
                        y_test=y_test,
                        test_aberrant=test_aberrant,
                        test_scores=test_scores,
                    )

                # 11. Final encoding & scaling (fit strictly on model-cleaned training data only)
                unfitted_preprocessor = self.build_preprocessor(X_train_clean)
                preprocessor = clone(unfitted_preprocessor)
                X_train = preprocessor.fit_transform(X_train_clean)
                X_test = preprocessor.transform(X_test_clean)

                try:
                    feature_names_out = preprocessor.get_feature_names_out().tolist()
                except Exception:
                    feature_names_out = [f"f_{i}" for i in range(X_train.shape[1])]

                # 12. Record complete profiling & cleaning diagnostics for Section 3 reporting
                metadata = {
                    "dataset_key": dataset_key,
                    "source_file": filename,
                    "inferred_target": target_col,
                    "raw_rows": raw_rows,
                    "dropped_missing_target": dropped_missing_target,
                    "duplicates_removed": duplicates_removed,
                    "clean_rows_pre_split": len(y),
                    "aberrant_train_removed": int(aberrant_train_removed),
                    "aberrant_train_remaining_flagged": int(train_aberrant.sum()),
                    "aberrant_test_flagged": int(test_aberrant.sum()),
                    "final_train_rows": int(len(y_train)),
                    "final_test_rows": int(len(y_test)),
                    "raw_features": raw_feature_count,
                    "clean_features": X_clean.shape[1],
                    "numeric_features": len(numeric_cols),
                    "categorical_features": len(categorical_cols),
                    "encoded_features": X_train.shape[1],
                    "dropped_id_cols": dropped_id_cols,
                    "dropped_const_cols": dropped_const_cols,
                    "missing_cells_imputed": missing_cells_before,
                    "missing_pct": round(missing_pct, 2),
                    "n_classes": len(le.classes_),
                    "classes": le.classes_.tolist(),
                    "class_distribution": final_class_counts,
                    "imbalance_ratio": imbalance_ratio,
                    "saved_paths": saved_paths,
                }

                datasets[dataset_key] = {
                    # Final scaled & encoded NumPy matrices ready for scikit-learn/XGBoost/PyTorch
                    "X_train": X_train,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    # Human-readable model-cleaned DataFrames (before scaling/one-hot encoding)
                    "X_train_clean": X_train_clean,
                    "X_test_clean": X_test_clean,
                    # Unfitted pre-split clean DataFrame & preprocessor for leak-free Stratified k-Fold CV
                    "X_raw": X_clean,
                    "y_raw": y,
                    "cleaner": cleaner,
                    "preprocessor": preprocessor,
                    "unfitted_preprocessor": unfitted_preprocessor,
                    "label_encoder": le,
                    "feature_names_raw": X_clean.columns.tolist(),
                    "feature_names_out": feature_names_out,
                    "inferred_target": target_col,
                    "classes": le.classes_.tolist(),
                    "shape_after_prep": (X_train.shape[0] + X_test.shape[0], X_train.shape[1]),
                    "metadata": metadata,
                }

                print(
                    f"[READY] {filename:<52} | Target: '{target_col:<14}' | "
                    f"Rows: {len(y_train):>3}tr/{len(y_test):>3}te (-{duplicates_removed:>3} dups, "
                    f"-{aberrant_train_removed:>2} aberr) | "
                    f"Feats: {X_clean.shape[1]:>2}->{X_train.shape[1]:>2} | "
                    f"Miss: {missing_pct:>5.2f}% | IR: {imbalance_ratio:>5.2f}:1"
                )

            except Exception as e:
                print(f"[FAILED] {filename}: {e}")

        return datasets

    @staticmethod
    def build_summary_dataframe(datasets: dict) -> pd.DataFrame:
        """Builds a structured DataFrame summarizing ingestion, ML cleaning, and class imbalance."""
        rows = []
        for entry in datasets.values():
            m = entry["metadata"]
            rows.append({
                "Dataset": m["dataset_key"],
                "Source File": m["source_file"],
                "Target": m["inferred_target"],
                "Raw Rows": m["raw_rows"],
                "Duplicates Removed": m["duplicates_removed"],
                "Aberrant Train Removed": m["aberrant_train_removed"],
                "Aberrant Test Flagged": m["aberrant_test_flagged"],
                "Train Rows": m["final_train_rows"],
                "Test Rows": m["final_test_rows"],
                "Clean Features": m["clean_features"],
                "Encoded Features": m["encoded_features"],
                "Missing Imputed (%)": m["missing_pct"],
                "Classes": m["n_classes"],
                "Imbalance Ratio (Maj:Min)": f"{m['imbalance_ratio']:.2f}:1",
                "Cleaned Copy": m["saved_paths"].get("combined_csv", ""),
            })
        return pd.DataFrame(rows)

    @classmethod
    def export_summary_table(
        cls,
        datasets: dict,
        csv_path: Optional[str] = None,
        markdown_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """Exports the summary & cleaning report to CSV and/or Markdown."""
        summary_df = cls.build_summary_dataframe(datasets)
        if csv_path:
            summary_df.to_csv(csv_path, index=False)
        if markdown_path:
            headers = summary_df.columns.tolist()
            lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
            for _, row in summary_df.iterrows():
                lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
            Path(markdown_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return summary_df


# =============================================================================
# CLI ENTRY POINT (Safe to re-run whenever new datasets are dropped in)
# =============================================================================
if __name__ == "__main__":
    # Initialize pipeline with model-based cleaning enabled and automatic cleaned copy export
    pipeline = UniversalDatasetPipeline(
        deduplicate=True,            # Remove exact duplicate records before splitting
        aberrant_action="drop",      # Drop IsolationForest-flagged training outliers (class-safe)
        contamination=0.05,          # Flag top ~5% most extreme multivariate anomalies (or set "auto")
        save_cleaned_copies=True,    # Save cleaned CSV copies into ./cleaned_datasets/
    )
    all_datasets = pipeline.load_all()
    print(f"\nLoaded & cleaned {len(all_datasets)} dataset(s) from {pipeline.data_dir}")
    print(f"Cleaned dataset copies saved to: {pipeline.output_dir}")

    if all_datasets:
        report_path = pipeline.output_dir / "cleaning_report.csv"
        summary_df = pipeline.export_summary_table(
            all_datasets,
            csv_path=str(report_path),
        )
        print(f"Cleaning report written to: {report_path}\n")
        print(summary_df.drop(columns=["Cleaned Copy"]).to_string(index=False))
