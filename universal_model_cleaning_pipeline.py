#!/usr/bin/env python3
"""
====================================================================================================
       100% UNIFIED KNN-BASED UNIVERSAL DATA CLEANING & PREPROCESSING PIPELINE
====================================================================================================

END-TO-END ARCHITECTURE SCHEMATIZATION (SINGLE MODEL FAMILY: K-NEAREST NEIGHBORS)
───────────────────────────────────────────────────────────────────────────────────

  [RAW DATASETS: CSV / TSV / XLSX / XLS / Parquet / JSON / JSONL / ARFF / DATA / TXT / ZIP]
           │
           ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────────┐
  │ STAGE 1 · FORMAT-AWARE INGESTION                                                           │
  │   [1.1] UniversalDatasetPipeline._discover_files()                                         │
  │         • Recursive scan & in-memory ZIP unpacking (skips raw multi-line UCI dumps when    │
  │           processed.*.data siblings exist)                                                 │
  │   [1.2] UniversalDatasetPipeline._read_bytes_to_df() + ModelBasedHeaderClassifier          │
  │         • Magic-byte detection (Parquet/Excel/JSON/ARFF/Delimited) + charset_normalizer    │
  │         • Model: StandardScaler -> KNeighborsClassifier classifies Row 0 as Header vs Data │
  └────────────────────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────────┐
  │ STAGE 2 · PRE-SPLIT STRUCTURAL KNN MODELS (Schema, Roles & Deduplication)                  │
  │   [2.1] ModelBasedTokenCleaner                                                             │
  │         • Model A: TfidfVectorizer -> KNeighborsClassifier(cosine) [missing sentinels]     │
  │         • Model B: StandardScaler  -> KNeighborsClassifier [numeric vs. text columns]      │
  │   [2.2] ModelBasedColumnRoleClassifier                                                     │
  │         • Model: TfidfVectorizer + NearestNeighbors(cosine) + KNeighborsClassifier         │
  │         • Classifies each column into {target, id, free_text, feature} from meta-features  │
  │   [2.3] ModelBasedDeduplicator                                                             │
  │         • Model: OrdinalEncoder + StandardScaler -> NearestNeighbors(euclidean, brute)     │
  │         • Radius-graph neighbor search (with exact-preserving QR sketch for D > 64)        │
  └────────────────────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
  ═══════════════════════════ 🔒 LEAK-FREE TRAIN / TEST SPLIT BARRIER 🔒 ═══════════════════════
    Stratified train_test_split (default 80% Train / 20% Test)
    ALL Stage 3 & Stage 4 models are FITTED STRICTLY ON TRAIN and only TRANSFORMED ON TEST.
  ══════════════════════════════════════════════════════════════════════════════════════════════
           │                                                       │
           ▼ (FIT + TRANSFORM on Train)                            ▼ (TRANSFORM ONLY on Test)
  ┌────────────────────────────────────────────────────────────────────────────────────────────┐
  │ STAGE 3 · LEAK-FREE KNN DATA CLEANING (ModelBasedDataCleaner)                              │
  │   [3.1] ModelBasedCategoricalNormalizer                                                    │
  │         • Model: TfidfVectorizer(char_wb) + NearestNeighbors(cosine, radius graph)         │
  │         • Merges case/spelling/whitespace variants via Train connected components + 1-NN   │
  │   [3.2] ModelBasedVarianceFilter                                                           │
  │         • Filter: OrdinalEncoder -> VarianceThreshold(0.0) removes zero-variance cols      │
  │   [3.3] ModelBasedNumericImputer                                                           │
  │         • Model: StandardScaler -> KNNImputer(n_neighbors=5, weights="distance") -> Inv    │
  │         • Handles 1-col, wide matrices, and all-NaN columns safely                         │
  │   [3.4] ModelBasedCategoricalImputer                                                       │
  │         • Model: KNeighborsClassifier(weights="distance") over scaled num + OHE("__MISS__")│
  │         • Crash-proof against NaN-only subsets and dtype mismatches                        │
  │   [3.5] ModelBasedAberrantDetector                                                         │
  │         • Model: StandardScaler + OneHotEncoder -> NearestNeighbors(euclidean, brute)      │
  │         • Scores rows by mean k-NN distance; supports "drop", "repair" (k-NN cell mask   │
  │           + KNN re-impute), and "flag" (Test split: flag ONLY)                             │
  └────────────────────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────────┐
  │ STAGE 4 · KNN-BASED FEATURE TRANSFORMATION, SCHEMATIZATION & EXPORT                        │
  │   [4.1] ModelBasedPreprocessor (ColumnTransformer)                                         │
  │         • Numeric     -> WritableFloatTransformer -> ModelBasedNumericImputer (KNNImputer) │
  │                       -> StandardScaler (or PowerTransformer if use_power_transform=True)  │
  │         • Categorical -> ModelBasedCategoricalImputer (KNeighborsClassifier) -> OneHotEnc  │
  │   [4.2] Export & PipelineSchematizer                                                       │
  │         • Saves cleaned CSVs (combined + train/test splits), cleaning_report.csv,          │
  │           and detailed pipeline_schema.md (ASCII flowchart + Mermaid diagram + step table) │
  └────────────────────────────────────────────────────────────────────────────────────────────┘

Design Guarantees:
  • Single Unified Model Family : K-Nearest Neighbors (NearestNeighbors / KNeighborsClassifier /
                                  KNNImputer) powers EVERY predictive/cleaning step.
  • Zero Static Functions       : No @staticmethod, no @classmethod, no standalone helpers.
  • Zero Train-Test Leakage     : Strict pre-split vs. train-only fit boundary enforced everywhere.
"""

import io
import warnings
import zipfile
from collections import deque
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from charset_normalizer import from_bytes
from scipy.io import arff
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    StandardScaler,
)

# Suppress non-critical library convergence/deprecation warnings during batch ingestion
warnings.filterwarnings("ignore")

# Progress bar (pip install tqdm). Falls back to a stateful class (no static methods) if missing.
try:
    from tqdm import tqdm as _ProgressBar
except ImportError:  # pragma: no cover
    class _ProgressBar:
        """Minimal instance-based progress bar fallback when tqdm is not installed."""

        def __init__(self, iterable=None, total=None, **kwargs):
            self.iterable = list(iterable) if iterable is not None else []
            self.total = total if total is not None else len(self.iterable)
            self.index = 0

        def __iter__(self):
            for item in self.iterable:
                self.index += 1
                print(f"--- [{self.index}/{self.total}] ---")
                yield item

        def set_description_str(self, *args, **kwargs):
            pass

        def set_postfix_str(self, status: str = "", *args, **kwargs):
            if status:
                print(f"    {status}")

        def write(self, msg: str, *args, **kwargs):
            print(msg)

        def close(self):
            pass


# =============================================================================
# UTILITY SKLEARN TRANSFORMER (Replaces standalone static array helper)
# =============================================================================
class WritableFloatTransformer(BaseEstimator, TransformerMixin):
    """
    Stateful scikit-learn transformer that converts input matrices into writable
    float64 NumPy copies (prevents pandas 3.x read-only Copy-on-Write buffer errors).
    """

    def fit(self, X, y=None) -> "WritableFloatTransformer":
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else 1
        return self

    def transform(self, X) -> np.ndarray:
        return np.array(X, dtype=float, copy=True)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


# =============================================================================
# STAGE 1.2 · KNN-BASED HEADER CLASSIFIER
#   Input : Row 0 labels + sample body rows
#   Model : Pipeline(StandardScaler -> KNeighborsClassifier)
#   Output: Boolean decision (True = headerless data row, False = valid header)
# =============================================================================
class ModelBasedHeaderClassifier(BaseEstimator):
    """
    Fitted KNeighborsClassifier meta-model that classifies whether Row 0 of a
    delimited table is a named header or a data row (headerless file).
    """

    def __init__(self, n_neighbors: int = 3):
        self.n_neighbors = n_neighbors
        self.model_: Optional[Pipeline] = None

    def _is_parseable_number(self, value) -> bool:
        try:
            float(str(value).strip().replace(",", "."))
            return True
        except ValueError:
            return False

    def _extract_row_features(self, columns, sample_body: pd.DataFrame) -> np.ndarray:
        col_strs = [str(c).strip() for c in columns]
        n_cols = max(len(col_strs), 1)

        row0_num_ratio = sum(self._is_parseable_number(c) for c in col_strs) / n_cols
        row0_alpha_ratio = sum(any(ch.isalpha() for ch in c) for c in col_strs) / n_cols
        row0_unique_ratio = len(set(col_strs)) / n_cols

        # Extract via dtype=object + pd.notna to avoid pandas 3.x float NaN `.strip()` crashes
        raw_cells = sample_body.head(20).to_numpy(dtype=object).ravel()
        body_cells = [str(c).strip() for c in raw_cells if pd.notna(c) and str(c).strip() != ""]
        if body_cells:
            body_num_ratio = sum(self._is_parseable_number(c) for c in body_cells) / len(body_cells)
            body_set = {c.lower() for c in body_cells}
            row0_overlap_ratio = sum(c.lower() in body_set for c in col_strs) / n_cols
        else:
            body_num_ratio = 0.0
            row0_overlap_ratio = 0.0

        num_gap = body_num_ratio - row0_num_ratio
        return np.array(
            [[row0_num_ratio, body_num_ratio, num_gap, row0_alpha_ratio, row0_unique_ratio, row0_overlap_ratio]],
            dtype=float,
        )

    def fit(self, X=None, y=None) -> "ModelBasedHeaderClassifier":
        """Fits KNeighborsClassifier on canonical header vs. headerless-data feature prototypes."""
        # Features: [row0_num, body_num, num_gap, row0_alpha, row0_unique, row0_overlap]
        prototypes = np.array([
            # Class 0: Valid header rows
            [0.00, 0.85,  0.85, 1.00, 1.00, 0.00],
            [0.00, 0.50,  0.50, 1.00, 1.00, 0.00],
            [0.00, 0.00,  0.00, 1.00, 1.00, 0.00],
            [0.05, 0.90,  0.85, 0.95, 1.00, 0.00],
            [0.00, 0.20,  0.20, 1.00, 0.95, 0.05],
            [0.10, 0.70,  0.60, 0.90, 1.00, 0.00],
            [0.00, 1.00,  1.00, 1.00, 1.00, 0.00],
            [0.00, 0.00,  0.00, 0.95, 1.00, 0.02],
            # Class 1: Headerless data rows mistakenly parsed as column names
            [1.00, 1.00,  0.00, 0.00, 0.80, 0.40],
            [0.90, 0.90,  0.00, 0.10, 0.85, 0.35],
            [0.75, 0.75,  0.00, 0.25, 0.75, 0.45],
            [0.60, 0.65,  0.05, 0.40, 0.70, 0.50],
            [0.00, 0.00,  0.00, 1.00, 0.55, 0.85],
            [0.20, 0.20,  0.00, 0.80, 0.60, 0.80],
            [0.85, 0.85,  0.00, 0.15, 1.00, 0.20],
            [0.55, 0.55,  0.00, 0.45, 0.90, 0.40],
        ], dtype=float)
        labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=int)

        self.model_ = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=self.n_neighbors, weights="distance")),
        ])
        self.model_.fit(prototypes, labels)
        return self

    def predict_is_headerless(self, df: pd.DataFrame) -> bool:
        if self.model_ is None:
            self.fit()
        feats = self._extract_row_features(df.columns, df)
        return bool(self.model_.predict(feats)[0] == 1)


# =============================================================================
# STAGE 2.1 · KNN-BASED TOKEN & COLUMN-TYPE CLEANER
#   Input : Raw ingested DataFrame
#   Models: (A) TfidfVectorizer -> KNeighborsClassifier(cosine) [missing-sentinel tokens]
#           (B) StandardScaler  -> KNeighborsClassifier         [numeric vs. text cols]
#   Output: Structurally typed DataFrame with KNN-detected missing tokens set to np.nan
# =============================================================================
class ModelBasedTokenCleaner(BaseEstimator, TransformerMixin):
    """
    Uses two fitted KNeighborsClassifier models to clean raw token noise without static rules:
      1. Token Missingness Classifier: TF-IDF + KNeighborsClassifier(cosine) trained on
         canonical missing-value sentinels vs. valid domain values (preserving 'none', '-9', etc.).
      2. Column Type Classifier: KNeighborsClassifier over token-parseability statistics to
         decide whether a string column is actually a dirty numeric column.
    """

    def __init__(self, missing_proba_threshold: float = 0.80, n_neighbors: int = 3):
        self.missing_proba_threshold = missing_proba_threshold
        self.n_neighbors = n_neighbors
        self.token_vectorizer_: Optional[TfidfVectorizer] = None
        self.token_classifier_: Optional[KNeighborsClassifier] = None
        self.type_classifier_: Optional[Pipeline] = None
        self.numeric_coerced_cols_: list[str] = []

    def fit(self, X: Optional[pd.DataFrame] = None, y=None) -> "ModelBasedTokenCleaner":
        """Fits both KNeighborsClassifier models on canonical token and column-type prototypes."""
        missing_examples = [
            "?", "??", "na", "n/a", "n.a.", "nan", "null", "nil",
            "-", "--", "---", ".", "..", "unknown", "unk", "missing",
            "not available", "not_available", "undef", "undefined", "empty", "",
        ]
        valid_examples = [
            "none", "no", "yes", "y", "n", "m", "f", "male", "female",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "42", "99.5", "0.1", "0.5", ".5", "3.14", "0.0",
            "-1", "-2", "-3", "-4", "-5", "-6", "-7", "-8", "-9", "-10", "-2.5", "-3.5", "-0.5", "-1.5", "-100",
            "100%", "2020-01-01", "a", "b", "c", "d", "a+", "b-", "o+", "ab-",
            "low", "medium", "high", "normal", "abnormal", "o",
            "positive", "negative", "present", "absent", "ckd", "notckd",
            "good", "poor", "mild", "severe", "moderate", "true", "false",
            "active", "inactive", "smoker", "nonsmoker", "non-smoker",
            "pre-diabetic", "follow-up", "benign", "malignant",
            "class_0", "class_1", "stage1", "stage2", "type1", "type2",
            "urban", "rural", "single", "married", "other", "never", "always",
            "mel", "nv", "bkl", "bcc", "akiec", "vasc", "df",
        ]
        corpus = missing_examples + valid_examples
        token_labels = np.array([1] * len(missing_examples) + [0] * len(valid_examples), dtype=int)

        self.token_vectorizer_ = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 6),
            lowercase=True,
        )
        X_tok = self.token_vectorizer_.fit_transform([f"<<{t}>>" for t in corpus])
        self.token_classifier_ = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            metric="cosine",
            weights="distance",
        )
        self.token_classifier_.fit(X_tok, token_labels)

        # Features: [numeric_parse_ratio, alpha_token_ratio, avg_numeric_chars_ratio]
        type_prototypes = np.array([
            [1.00, 0.00, 1.00],
            [1.00, 0.00, 0.96],
            [1.00, 0.00, 0.85],
            [0.98, 0.02, 0.96],
            [0.95, 0.05, 0.92],
            [0.00, 1.00, 0.00],
            [0.10, 0.90, 0.10],
            [0.50, 0.50, 0.50],
            [0.80, 0.20, 0.75],
            [0.70, 0.30, 0.65],
        ], dtype=float)
        type_labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=int)

        self.type_classifier_ = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=self.n_neighbors, weights="distance")),
        ])
        self.type_classifier_.fit(type_prototypes, type_labels)
        return self

    def _classify_missing_tokens(self, unique_tokens: list[str]) -> set[str]:
        if not unique_tokens:
            return set()
        encoded = self.token_vectorizer_.transform([f"<<{t.lower()}>>" for t in unique_tokens])
        probs = self.token_classifier_.predict_proba(encoded)[:, 1]
        return {tok for tok, p in zip(unique_tokens, probs) if p >= self.missing_proba_threshold}

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.token_classifier_ is None or self.type_classifier_ is None:
            self.fit()

        df = X.copy()
        df.columns = [str(c).strip() for c in df.columns]
        df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
        self.numeric_coerced_cols_ = []

        text_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        for col in text_cols:
            series = df[col].astype("object")
            series = series.map(lambda v: v.strip() if isinstance(v, str) else v)

            str_vals = [v for v in series.dropna().unique().tolist() if isinstance(v, str)]
            detected_missing = self._classify_missing_tokens(str_vals)
            if detected_missing:
                series = series.map(lambda v: np.nan if (isinstance(v, str) and v in detected_missing) else v)

            non_null = series.dropna()
            if len(non_null) == 0:
                df[col] = series
                continue

            non_null_str = non_null.astype(str)
            cleaned_num_str = non_null_str.str.replace(",", ".", regex=False).str.rstrip("%")
            numeric_candidate = pd.to_numeric(cleaned_num_str, errors="coerce")

            parse_ratio = float(numeric_candidate.notna().mean())
            alpha_ratio = float(non_null_str.map(lambda s: any(ch.isalpha() for ch in s)).mean())
            digit_ratio = float(
                non_null_str.map(lambda s: sum(ch.isdigit() or ch in ".-+," for ch in s) / max(len(s), 1)).mean()
            )
            col_feats = np.array([[parse_ratio, alpha_ratio, digit_ratio]], dtype=float)

            is_numeric_col = bool(self.type_classifier_.predict(col_feats)[0] == 1)
            if is_numeric_col and numeric_candidate.notna().all():
                coerced = pd.Series(np.nan, index=df.index, dtype="float64")
                coerced.loc[non_null.index] = numeric_candidate.to_numpy(dtype=float, copy=True)
                df[col] = coerced
                self.numeric_coerced_cols_.append(col)
            else:
                df[col] = series

        return df


# =============================================================================
# STAGE 2.2 · KNN-BASED COLUMN ROLE CLASSIFIER (Target / ID / Free-Text / Feature)
#   Input : Cleaned DataFrame
#   Models: TfidfVectorizer + NearestNeighbors(cosine) + StandardScaler -> KNeighborsClassifier
#   Output: Target column name + kept feature cols + dropped cols + role map
# =============================================================================
class ModelBasedColumnRoleClassifier(BaseEstimator):
    """
    Unified KNN/NearestNeighbors meta-model that classifies every column into:
      0 = "feature"   (numeric measurement or low/medium-cardinality categorical predictor)
      1 = "target"    (classification target column)
      2 = "id"        (row identifier / sequential index column)
      3 = "free_text" (high-cardinality text column unsuitable for tabular encoding)
    """

    ROLE_LABELS = ["feature", "target", "id", "free_text"]

    def __init__(self, max_categories: int = 25, n_neighbors: int = 3):
        self.max_categories = max_categories
        self.n_neighbors = n_neighbors
        self.name_vec_target_: Optional[TfidfVectorizer] = None
        self.name_nn_target_: Optional[NearestNeighbors] = None
        self.name_vec_id_: Optional[TfidfVectorizer] = None
        self.name_nn_id_: Optional[NearestNeighbors] = None
        self.name_vec_feat_: Optional[TfidfVectorizer] = None
        self.name_nn_feat_: Optional[NearestNeighbors] = None
        self.role_model_: Optional[Pipeline] = None

    def _fit_semantic_matchers(self) -> None:
        target_vocab = [
            "target", "class", "outcome", "diagnosis", "dx", "status", "label",
            "y", "num", "result", "classification", "stage", "survived",
            "mortality", "death_event", "deathevent", "diabetic", "ckd",
            "selector", "heart_disease", "pathology", "lesion_type",
        ]
        id_vocab = [
            "id", "patient_id", "patientid", "record_id", "case_id",
            "image_id", "lesion_id", "subject_id", "sample_id",
            "index", "row_id", "unnamed: 0", "unnamed", "serial_no", "uid",
        ]
        # Known demographic/clinical predictor names prevent false substring overlaps (e.g. "age" vs "stage")
        feature_vocab = [
            "age", "sex", "gender", "bmi", "bp", "blood_pressure", "glucose",
            "insulin", "cholesterol", "chol", "localization", "smoking", "alcohol",
            "stress", "sleep", "soundsleep", "pregnancies", "pregancies",
            "gravity", "ph", "osmo", "cond", "urea", "calc", "dx_type",
        ]

        self.name_vec_target_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        self.name_nn_target_ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(
            self.name_vec_target_.fit_transform(target_vocab)
        )

        self.name_vec_id_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        self.name_nn_id_ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(
            self.name_vec_id_.fit_transform(id_vocab)
        )

        self.name_vec_feat_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        self.name_nn_feat_ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(
            self.name_vec_feat_.fit_transform(feature_vocab)
        )

    def _name_similarity(self, col_name: str, vec: TfidfVectorizer, nn: NearestNeighbors) -> float:
        clean = str(col_name).strip().lower()
        if not clean:
            return 0.0
        q = vec.transform([clean])
        if q.nnz == 0:
            return 0.0
        dist, _ = nn.kneighbors(q)
        return float(max(0.0, 1.0 - dist[0, 0]))

    def _extract_column_features(self, df: pd.DataFrame) -> np.ndarray:
        n_rows = max(len(df), 1)
        n_cols = max(df.shape[1], 1)
        rows = []

        for idx, col in enumerate(df.columns):
            s = df[col]
            n_unique = int(s.nunique(dropna=True))
            uniqueness_ratio = n_unique / n_rows
            is_unique_all = float(n_unique == n_rows and n_rows > 1)
            is_numeric = float(pd.api.types.is_numeric_dtype(s))

            is_continuous_float = 0.0
            if pd.api.types.is_float_dtype(s):
                non_null = s.dropna()
                if len(non_null) > 0 and not np.all(np.isclose(non_null % 1, 0)):
                    is_continuous_float = 1.0

            is_whole_number = bool(is_numeric and is_continuous_float == 0.0)
            is_monotonic_id = float(
                is_whole_number and n_unique == n_rows and n_rows > 1 and s.dropna().is_monotonic_increasing
            )

            is_discrete_small = float(2 <= n_unique <= 10 and is_continuous_float == 0.0)
            is_constant = float(n_unique <= 1)
            high_card_text = float((not is_numeric) and n_unique > self.max_categories)
            is_last_col = float(idx == n_cols - 1)
            is_first_col = float(idx == 0)

            probs = s.value_counts(normalize=True, dropna=True).to_numpy(dtype=float)
            if len(probs) > 1:
                entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))) / np.log2(len(probs)))
            else:
                entropy = 0.0

            raw_target_sim = self._name_similarity(col, self.name_vec_target_, self.name_nn_target_)
            raw_feat_sim = self._name_similarity(col, self.name_vec_feat_, self.name_nn_feat_)
            raw_id_sim = self._name_similarity(col, self.name_vec_id_, self.name_nn_id_)

            # Suppress substring target match when column strongly matches a known predictor (e.g. "age" vs "stage")
            sim_target = 0.0 if (raw_feat_sim >= 0.85 and raw_target_sim < 0.99) else raw_target_sim
            # Suppress weak accidental char overlap on short numeric names like "10" vs "unnamed: 0"
            sim_id = raw_id_sim if raw_id_sim >= 0.45 else 0.0

            rows.append([
                uniqueness_ratio,
                is_unique_all,
                is_numeric,
                is_monotonic_id,
                is_continuous_float,
                is_discrete_small,
                is_constant,
                high_card_text,
                is_last_col,
                is_first_col,
                entropy,
                sim_target,
                sim_id,
            ])

        return np.array(rows, dtype=float)

    def fit(self, X=None, y=None) -> "ModelBasedColumnRoleClassifier":
        """Fits semantic NearestNeighbors matchers and KNeighborsClassifier on column-role prototypes."""
        self._fit_semantic_matchers()

        # Feature vector:
        # [uniq_r, uniq_all, is_num, mono_id, cont_flt, disc_sm, is_const, hi_txt, is_last, is_first, ent, sim_tgt, sim_id]
        prototypes = np.array([
            # --- Role 0: Valid predictor FEATURE ---
            [0.35, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.00, 0.00],  # Continuous numeric feature
            [0.90, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.00, 0.00],  # High-uniqueness continuous float (e.g. ph, col 10)
            [0.95, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.00, 0.00],  # High-uniqueness integer lab measurement (e.g. osmo, urea)
            [1.00, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00, 0.00, 0.00],  # Unique continuous float measurement
            [0.60, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.90, 0.00, 0.00],  # First col continuous numeric
            [0.02, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.70, 0.00, 0.00],  # Low-card categorical feature
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.65, 0.00, 0.00],  # Binary indicator feature (middle)
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.80, 0.00, 0.00],  # Discrete predictor in col 0 (e.g. Age)
            [0.02, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.85, 0.00, 0.00],  # Categorical predictor in col 0 (e.g. Age bucket)
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.00, 0.00],  # Medium-card categorical feature
            [0.45, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.88, 0.00, 0.00],  # Integer measurement (e.g. platelets)
            [0.80, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.95, 0.00, 0.00],  # Continuous float in last col
            [0.00, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.00, 0.00, 0.00],  # Constant column
            # --- Role 1: Classification TARGET ---
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.85, 0.95, 0.00],  # Named target in last col (binary int)
            [0.01, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.80, 0.95, 0.00],  # Named target in last col (string)
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.75, 0.00, 0.00],  # Headerless col_N discrete target at end
            [0.02, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.70, 0.00, 0.00],  # Multi-class string target at end
            [0.01, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.85, 1.00, 0.00],  # Explicitly named target in middle col (e.g. dx)
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.80, 1.00, 0.00],  # Explicitly named target in first col
            [0.03, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.65, 0.75, 0.00],  # Target with keyword match at end
            # --- Role 2: Row ID / Index ---
            [1.00, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.00, 0.00, 1.00],  # Sequential integer 'id' in col 0
            [1.00, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00, 0.00, 0.00],  # Sequential integer ID with arbitrary name
            [1.00, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.00, 0.00, 0.95],  # String patient_id / image_id in col 0
            [0.98, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.99, 0.00, 0.95],  # Near-unique numeric 'Unnamed: 0' / 'id'
            [0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.95, 0.00, 0.90],  # Repeated lesion_id / case_id string
            [1.00, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00, 0.00, 0.90],  # Non-monotonic unique named 'case_id'
            # --- Role 3: High-cardinality FREE_TEXT ---
            [0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.95, 0.00, 0.00],  # Clinical notes / free text
            [0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.85, 0.00, 0.00],  # High-cardinality categorical strings
            [0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.98, 0.00, 0.00],  # Unique names/addresses
            [0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.80, 0.00, 0.00],  # High-cardinality text at end
        ], dtype=float)
        role_labels = np.array(
            [0] * 13 + [1] * 7 + [2] * 6 + [3] * 4,
            dtype=int,
        )

        self.role_model_ = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=self.n_neighbors, weights="distance")),
        ])
        self.role_model_.fit(prototypes, role_labels)
        return self

    def classify_columns(
        self,
        df: pd.DataFrame,
        target_override: Optional[str] = None,
    ) -> tuple[str, list[str], list[str], dict[str, str]]:
        """
        Predicts role probabilities for every column in df using KNeighborsClassifier.
        Returns: (target_col, kept_feature_cols, dropped_non_feature_cols, role_map)
        """
        if self.role_model_ is None:
            self.fit()

        feats = self._extract_column_features(df)
        probas = self.role_model_.predict_proba(feats)
        pred_ids = self.role_model_.predict(feats)
        cols = df.columns.tolist()

        if target_override and target_override in cols:
            target_col = target_override
        else:
            # Break exact P(target) ties by semantic target similarity (feats[:, 11]) then rightmost position
            target_probs = probas[:, 1]
            best_idx = max(
                range(len(cols)),
                key=lambda i: (round(float(target_probs[i]), 4), round(float(feats[i, 11]), 4), i),
            )
            target_col = cols[best_idx]

        kept_features: list[str] = []
        dropped_non_features: list[str] = []
        role_map: dict[str, str] = {}

        for idx, col in enumerate(cols):
            if col == target_col:
                role_map[col] = "target"
                continue
            role = self.ROLE_LABELS[int(pred_ids[idx])]
            role_map[col] = role
            if role in {"id", "free_text"}:
                dropped_non_features.append(col)
            else:
                kept_features.append(col)

        return target_col, kept_features, dropped_non_features, role_map


# =============================================================================
# STAGE 2.3 · KNN-BASED DEDUPLICATOR (NearestNeighbors Radius Graph)
#   Input : Feature DataFrame X + target Series y (pre-split)
#   Model : OrdinalEncoder + StandardScaler -> NearestNeighbors(euclidean, brute)
#   Output: Deduplicated (X, y) + count of duplicates removed
# =============================================================================
class ModelBasedDeduplicator(BaseEstimator, TransformerMixin):
    """
    Model-based exact & near-duplicate detector powered by NearestNeighbors(metric='euclidean',
    algorithm='brute'). Uses BLAS-accelerated Euclidean distance, plus an exact-preserving
    orthonormal QR subspace pre-filter when D > 64 (Parseval's inequality guarantees zero
    false negatives while running >100x faster on wide datasets like HMNIST).
    """

    def __init__(self, duplicate_radius: float = 1e-9, random_state: int = 42):
        self.duplicate_radius = duplicate_radius
        self.random_state = random_state
        self.nn_model_: Optional[NearestNeighbors] = None
        self.keep_mask_: Optional[np.ndarray] = None
        self.n_removed_: int = 0

    def _encode_for_neighbors(self, combined: pd.DataFrame) -> np.ndarray:
        parts = []
        num_cols = combined.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = combined.select_dtypes(exclude=[np.number]).columns.tolist()

        if num_cols:
            num_arr = combined[num_cols].to_numpy(dtype=float, copy=True)
            nan_mask = (np.isnan(num_arr) | np.isinf(num_arr)).astype(float)
            safe_num = np.where(np.isnan(num_arr) | np.isinf(num_arr), 0.0, num_arr)
            scaled = StandardScaler().fit_transform(safe_num)
            parts.append(scaled)
            parts.append(nan_mask * 1e3)

        if cat_cols:
            cat_df = combined[cat_cols].astype("object").where(combined[cat_cols].notna(), "__MISSING__").astype(str)
            cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(cat_df)
            parts.append(np.array(cat_enc, dtype=float, copy=True) * 10.0)

        return np.hstack(parts) if parts else np.zeros((len(combined), 1), dtype=float)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ModelBasedDeduplicator":
        combined = X.copy().reset_index(drop=True)
        if y is not None:
            combined["__target__"] = pd.Series(y).reset_index(drop=True).values

        Z = self._encode_for_neighbors(combined)
        n_rows, n_dims = Z.shape

        if n_dims > 64 and n_rows > 1:
            # Orthonormal projection U (U^T U = I_16) satisfies ||U^T (z_i - z_j)||_2 <= ||z_i - z_j||_2
            rng = np.random.default_rng(self.random_state)
            U, _ = np.linalg.qr(rng.normal(size=(n_dims, 16)))
            Z_query = Z @ U
            self.nn_model_ = NearestNeighbors(
                radius=self.duplicate_radius, metric="euclidean", algorithm="brute", n_jobs=1
            )
            self.nn_model_.fit(Z_query)
            candidate_lists = self.nn_model_.radius_neighbors(
                Z_query, radius=self.duplicate_radius, return_distance=False
            )
            neighbor_lists = []
            r_sq = self.duplicate_radius ** 2
            for i in range(n_rows):
                cands = candidate_lists[i]
                cands_gt = cands[cands > i]
                if len(cands_gt) == 0:
                    neighbor_lists.append(cands_gt)
                else:
                    diff = Z[cands_gt] - Z[i]
                    dists_sq = np.einsum("ij,ij->i", diff, diff)
                    neighbor_lists.append(cands_gt[dists_sq <= r_sq])
        else:
            self.nn_model_ = NearestNeighbors(
                radius=self.duplicate_radius, metric="euclidean", algorithm="brute", n_jobs=1
            )
            self.nn_model_.fit(Z)
            neighbor_lists = self.nn_model_.radius_neighbors(
                Z, radius=self.duplicate_radius, return_distance=False
            )

        keep_mask = np.ones(n_rows, dtype=bool)
        for i in range(n_rows):
            if not keep_mask[i]:
                continue
            for j in neighbor_lists[i]:
                if j > i:
                    keep_mask[j] = False

        self.keep_mask_ = keep_mask
        self.n_removed_ = int(n_rows - keep_mask.sum())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.keep_mask_ is None:
            raise RuntimeError("ModelBasedDeduplicator must be fitted before transform().")
        return X.reset_index(drop=True).loc[self.keep_mask_].reset_index(drop=True)

    def fit_transform_pair(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[pd.DataFrame, pd.Series, int]:
        self.fit(X, y)
        X_dedup = self.transform(X)
        y_dedup = pd.Series(y).reset_index(drop=True).loc[self.keep_mask_].reset_index(drop=True)
        return X_dedup, y_dedup, self.n_removed_


# =============================================================================
# STAGE 3.1 · KNN-BASED CATEGORICAL NORMALIZER (Cosine Radius Graph + 1-NN)
#   Input : Train/Test DataFrame (mixed types)
#   Model : TfidfVectorizer(char_wb) + NearestNeighbors(metric="cosine")
#   Output: DataFrame with merged canonical categorical labels (fitted on Train ONLY)
# =============================================================================
class ModelBasedCategoricalNormalizer(BaseEstimator, TransformerMixin):
    """
    Leak-free NearestNeighbors normalizer for categorical columns.
    Clusters case/spelling/whitespace variants on Train via connected components of a
    NearestNeighbors(radius=threshold, metric="cosine") graph, and maps Test tokens via
    the exact same fitted NearestNeighbors 1-NN index.
    """

    def __init__(self, cluster_distance_threshold: float = 0.08):
        self.cluster_distance_threshold = cluster_distance_threshold
        self.categorical_cols_: list[str] = []
        self.col_models_: dict[str, dict] = {}
        self.merged_variants_count_: int = 0

    def fit(self, X: pd.DataFrame, y=None) -> "ModelBasedCategoricalNormalizer":
        self.categorical_cols_ = X.select_dtypes(exclude=[np.number]).columns.tolist()
        self.col_models_ = {}
        self.merged_variants_count_ = 0

        for col in self.categorical_cols_:
            non_null = X[col].dropna().astype(str)
            unique_vals = sorted(non_null.unique().tolist())
            if len(unique_vals) < 2:
                continue

            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
            embeddings = vec.fit_transform(unique_vals).toarray()

            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            if np.any(norms == 0):
                continue

            nn_model = NearestNeighbors(
                n_neighbors=1,
                radius=self.cluster_distance_threshold,
                metric="cosine",
                n_jobs=1,
            ).fit(embeddings)

            adj = nn_model.radius_neighbors(
                embeddings, radius=self.cluster_distance_threshold, return_distance=False
            )

            # Connected components over the NearestNeighbors radius graph
            n_u = len(unique_vals)
            cluster_ids = np.full(n_u, -1, dtype=int)
            cid = 0
            for start in range(n_u):
                if cluster_ids[start] != -1:
                    continue
                queue = deque([start])
                cluster_ids[start] = cid
                while queue:
                    curr = queue.popleft()
                    for nxt in adj[curr]:
                        if cluster_ids[nxt] == -1:
                            cluster_ids[nxt] = cid
                            queue.append(nxt)
                cid += 1

            freq_counts = non_null.value_counts().to_dict()
            canonical_by_cluster: dict[int, str] = {}
            for c_idx in range(cid):
                members = [u for u, c in zip(unique_vals, cluster_ids) if c == c_idx]
                canonical_label = max(members, key=lambda m: (freq_counts.get(m, 0), m.lower())).lower()
                canonical_by_cluster[c_idx] = canonical_label
                if len(members) > 1:
                    self.merged_variants_count_ += len(members) - 1

            self.col_models_[col] = {
                "vectorizer": vec,
                "nn_model": nn_model,
                "cluster_ids": cluster_ids,
                "canonical_by_cluster": canonical_by_cluster,
            }

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in self.categorical_cols_:
            if col not in out.columns:
                continue
            model_bundle = self.col_models_.get(col)
            if model_bundle is None:
                continue

            vec = model_bundle["vectorizer"]
            nn_model = model_bundle["nn_model"]
            cluster_ids = model_bundle["cluster_ids"]
            canonical_by_cluster = model_bundle["canonical_by_cluster"]

            series = out[col].astype("object")
            mask = series.notna()
            if not mask.any():
                continue

            unique_obs = series.loc[mask].astype(str).unique().tolist()
            obs_emb = vec.transform(unique_obs).toarray()
            mapping: dict[str, str] = {}
            for val, emb_row in zip(unique_obs, obs_emb):
                if np.linalg.norm(emb_row) == 0:
                    mapping[val] = val.lower()
                    continue
                dist, idx = nn_model.kneighbors(emb_row.reshape(1, -1))
                if float(dist[0, 0]) <= self.cluster_distance_threshold:
                    cid = int(cluster_ids[int(idx[0, 0])])
                    mapping[val] = canonical_by_cluster[cid]
                else:
                    mapping[val] = val.lower()

            updated = series.copy()
            updated.loc[mask] = series.loc[mask].astype(str).map(mapping)
            out[col] = updated
        return out


# =============================================================================
# STAGE 3.2 · VARIANCE & FEATURE FILTER
#   Input : Train/Test DataFrame
#   Filter: OrdinalEncoder -> VarianceThreshold(0.0) [+ optional KNN relevance pruning]
#   Output: Filtered DataFrame with zero-variance / constant columns removed
# =============================================================================
class ModelBasedVarianceFilter(BaseEstimator, TransformerMixin):
    """
    Removes constant/zero-variance features via scikit-learn VarianceThreshold(0.0)
    fitted strictly on Train, with optional KNN-based supervised feature pruning.
    """

    def __init__(self, prune_low_importance: bool = False, n_neighbors: int = 5):
        self.prune_low_importance = prune_low_importance
        self.n_neighbors = n_neighbors
        self.kept_cols_: list[str] = []
        self.dropped_cols_: list[str] = []
        self.variance_model_: Optional[VarianceThreshold] = None

    def _to_variance_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                arr = X[col].to_numpy(dtype=float, copy=True)
                arr = np.where(np.isinf(arr), np.nan, arr)
                cols.append(arr.reshape(-1, 1))
            else:
                non_null_mask = X[col].notna().to_numpy()
                codes = np.full((len(X), 1), np.nan, dtype=float)
                if non_null_mask.any():
                    enc = OrdinalEncoder()
                    codes[non_null_mask] = enc.fit_transform(X.loc[non_null_mask, [col]].astype(str))
                cols.append(codes)
        return np.hstack(cols) if cols else np.empty((len(X), 0))

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "ModelBasedVarianceFilter":
        all_cols = X.columns.tolist()
        if not all_cols:
            self.kept_cols_ = []
            self.dropped_cols_ = []
            return self

        mat = self._to_variance_matrix(X)
        self.variance_model_ = VarianceThreshold(threshold=0.0)
        try:
            self.variance_model_.fit(mat)
            var_mask = self.variance_model_.get_support()
        except ValueError:
            var_mask = np.zeros(len(all_cols), dtype=bool)

        surviving_cols = [c for c, keep in zip(all_cols, var_mask) if keep]

        # Optional KNN single-feature separability check if prune_low_importance=True
        if self.prune_low_importance and y is not None and len(surviving_cols) > 2:
            sub_mat = np.nan_to_num(mat[:, var_mask], nan=0.0)
            sub_mat = StandardScaler().fit_transform(sub_mat)
            k_val = min(self.n_neighbors, max(1, len(sub_mat) - 1))
            base_acc = float(
                KNeighborsClassifier(n_neighbors=k_val, weights="distance")
                .fit(sub_mat, y)
                .score(sub_mat, y)
            )
            kept_after_knn = []
            for idx_col, cname in enumerate(surviving_cols):
                col_vec = sub_mat[:, [idx_col]]
                score_col = float(
                    KNeighborsClassifier(n_neighbors=k_val, weights="distance")
                    .fit(col_vec, y)
                    .score(col_vec, y)
                )
                if score_col > 0.0 or base_acc == 0.0:
                    kept_after_knn.append(cname)
            if kept_after_knn:
                surviving_cols = kept_after_knn

        self.kept_cols_ = surviving_cols
        self.dropped_cols_ = [c for c in all_cols if c not in set(surviving_cols)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_cols_].copy()


# =============================================================================
# STAGE 3.3 · KNN-BASED NUMERIC IMPUTER (100% KNNImputer — Zero Multi-Model Switching!)
#   Input : Numeric matrix (with NaNs)
#   Model : StandardScaler -> KNNImputer(n_neighbors=5, weights="distance") -> inverse_transform
#   Output: Complete numeric matrix in original units (zero NaNs)
# =============================================================================
class ModelBasedNumericImputer(BaseEstimator, TransformerMixin):
    """
    Unified scale-invariant KNNImputer:
      1. Standardizes observed numeric columns (ignoring NaNs) so large-scale columns
         like platelets do not overwhelm small-scale columns like creatinine in Euclidean KNN.
      2. Imputes missing values via KNNImputer(n_neighbors=5, weights="distance").
      3. Inverse-transforms back to original feature units (safely handling all-NaN / 1-col inputs).
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self.strategy_used_: str = "none"
        self.scaler_: Optional[StandardScaler] = None
        self.imputer_: Optional[KNNImputer] = None
        self.n_features_in_: int = 0

    def fit(self, X, y=None) -> "ModelBasedNumericImputer":
        arr = np.array(X, dtype=float, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_rows, n_feats = arr.shape
        self.n_features_in_ = n_feats

        if n_feats == 0:
            self.strategy_used_ = "none"
            self.scaler_ = None
            self.imputer_ = None
            return self

        self.scaler_ = StandardScaler()
        self.scaler_.fit(arr)
        # Guard all-NaN columns so inverse_transform recovers 0.0 instead of NaN
        self.scaler_.mean_ = np.where(np.isnan(self.scaler_.mean_), 0.0, self.scaler_.mean_)
        self.scaler_.scale_ = np.where(
            np.isnan(self.scaler_.scale_) | (self.scaler_.scale_ == 0.0), 1.0, self.scaler_.scale_
        )
        self.scaler_.var_ = np.where(np.isnan(self.scaler_.var_), 1.0, self.scaler_.var_)

        arr_scaled = self.scaler_.transform(arr)
        k_val = min(self.n_neighbors, max(1, n_rows - 1))
        self.imputer_ = KNNImputer(
            n_neighbors=k_val,
            weights="distance",
            keep_empty_features=True,
        )
        self.imputer_.fit(arr_scaled)
        self.strategy_used_ = f"KNNImputer(n_neighbors={k_val}, weights='distance')"
        return self

    def transform(self, X) -> np.ndarray:
        arr = np.array(X, dtype=float, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] == 0 or self.imputer_ is None or self.scaler_ is None:
            return arr

        # Fast path when zero missing values exist (avoids unnecessary scaling roundtrip)
        if not np.isnan(arr).any():
            return arr

        arr_scaled = self.scaler_.transform(arr)
        imputed_scaled = np.array(self.imputer_.transform(arr_scaled), dtype=float, copy=True)
        imputed = self.scaler_.inverse_transform(imputed_scaled)
        return np.nan_to_num(imputed, nan=0.0)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"num_{i}" for i in range(self.n_features_in_)], dtype=object)


# =============================================================================
# STAGE 3.4 · KNN-BASED CATEGORICAL IMPUTER (100% KNeighborsClassifier)
#   Input : Categorical columns (+ optional imputed numeric predictors)
#   Model : StandardScaler + OneHotEncoder("__MISSING__") -> KNeighborsClassifier(distance)
#   Output: Complete categorical matrix (zero NaNs, crash-proof against dtype/all-NaN bugs)
# =============================================================================
class ModelBasedCategoricalImputer(BaseEstimator, TransformerMixin):
    """
    100% KNeighborsClassifier categorical imputer:
      • Predicts missing entries in each categorical column from standardized numeric
        features and OneHotEncoded other categoricals (missing predictors explicitly mapped
        to the string token '__MISSING__' prior to encoding).
      • Mapping missing values to '__MISSING__' as strings eliminates mixed object/float64
        NaN arrays in OrdinalEncoder (fixes kidney_disease.csv TypeError) and avoids
        HistGradientBoosting empty-bin crashes (fixes covid-liver.csv ValueError).
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self.cat_cols_: list[str] = []
        self.num_cols_: list[str] = []
        self.col_models_: dict[str, dict] = {}
        self.strategies_used_: dict[str, str] = {}

    def _to_dataframe(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return pd.DataFrame(arr, columns=[f"cat_{i}" for i in range(arr.shape[1])])

    def _encode_other_cats(
        self,
        df_slice: pd.DataFrame,
        other_cats: list[str],
        encoder: Optional[OneHotEncoder] = None,
    ) -> tuple[np.ndarray, OneHotEncoder]:
        """Converts missing values to pure '__MISSING__' strings before OneHotEncoding."""
        arr = df_slice[other_cats].to_numpy(dtype=object, copy=True)
        clean_str = np.where(pd.isna(arr), "__MISSING__", arr).astype(str)
        if encoder is None:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            encoded = encoder.fit_transform(clean_str)
        else:
            encoded = encoder.transform(clean_str)
        return np.asarray(encoded, dtype=float), encoder

    def fit(
        self,
        X,
        y=None,
        X_num_imputed: Optional[pd.DataFrame] = None,
    ) -> "ModelBasedCategoricalImputer":
        df = self._to_dataframe(X)
        self.cat_cols_ = df.columns.tolist()
        self.num_cols_ = X_num_imputed.columns.tolist() if X_num_imputed is not None else []
        self.col_models_ = {}
        self.strategies_used_ = {}

        for col in self.cat_cols_:
            obs_mask = df[col].notna().to_numpy()
            other_cats = [c for c in self.cat_cols_ if c != col]
            has_predictors = bool(self.num_cols_ or other_cats)
            y_obs_series = df.loc[obs_mask, col].astype(str)

            if has_predictors and obs_mask.sum() >= 2 and y_obs_series.nunique() >= 2:
                pred_parts = []
                num_scaler = None
                if self.num_cols_ and X_num_imputed is not None:
                    num_arr = X_num_imputed.iloc[obs_mask].to_numpy(dtype=float, copy=True)
                    num_scaler = StandardScaler().fit(num_arr)
                    num_scaler.mean_ = np.where(np.isnan(num_scaler.mean_), 0.0, num_scaler.mean_)
                    num_scaler.scale_ = np.where(
                        np.isnan(num_scaler.scale_) | (num_scaler.scale_ == 0.0), 1.0, num_scaler.scale_
                    )
                    pred_parts.append(np.nan_to_num(num_scaler.transform(num_arr), nan=0.0))

                ohe = None
                if other_cats:
                    cat_enc, ohe = self._encode_other_cats(df.iloc[obs_mask], other_cats)
                    pred_parts.append(cat_enc)

                Z_obs = np.hstack(pred_parts)
                y_obs = y_obs_series.to_numpy(copy=True)
                k_val = min(self.n_neighbors, len(y_obs))

                clf = KNeighborsClassifier(n_neighbors=k_val, metric="euclidean", weights="distance")
                clf.fit(Z_obs, y_obs)
                self.col_models_[col] = {
                    "kind": "knn",
                    "clf": clf,
                    "other_cats": other_cats,
                    "num_scaler": num_scaler,
                    "ohe": ohe,
                }
                self.strategies_used_[col] = f"KNeighborsClassifier(n_neighbors={k_val}, weights='distance')"
            else:
                k_single = KNeighborsClassifier(n_neighbors=1)
                if obs_mask.any():
                    vals = y_obs_series.to_numpy(copy=True)
                    # Train 1-NN on majority token so KNeighborsClassifier stays the sole model family
                    uniq, counts = np.unique(vals, return_counts=True)
                    top_label = np.array([uniq[int(np.argmax(counts))]], dtype=object)
                    k_single.fit(np.zeros((1, 1)), top_label)
                else:
                    k_single.fit(np.zeros((1, 1)), np.array(["missing"], dtype=object))
                self.col_models_[col] = {"kind": "knn_mode", "clf": k_single}
                self.strategies_used_[col] = "KNeighborsClassifier(n_neighbors=1)"

        return self

    def transform(
        self,
        X,
        X_num_imputed: Optional[pd.DataFrame] = None,
    ):
        is_df = isinstance(X, pd.DataFrame)
        df = self._to_dataframe(X)

        for col in self.cat_cols_:
            df[col] = df[col].astype("object")
            miss_mask = df[col].isna().to_numpy()
            if not miss_mask.any():
                df[col] = df[col].astype(str)
                continue

            bundle = self.col_models_[col]
            if bundle["kind"] == "knn":
                pred_parts = []
                if self.num_cols_ and X_num_imputed is not None and bundle["num_scaler"] is not None:
                    num_arr = X_num_imputed.iloc[miss_mask].to_numpy(dtype=float, copy=True)
                    pred_parts.append(np.nan_to_num(bundle["num_scaler"].transform(num_arr), nan=0.0))
                if bundle["other_cats"] and bundle["ohe"] is not None:
                    cat_enc, _ = self._encode_other_cats(
                        df.iloc[miss_mask], bundle["other_cats"], encoder=bundle["ohe"]
                    )
                    pred_parts.append(cat_enc)
                Z_miss = np.hstack(pred_parts)
                df.loc[miss_mask, col] = bundle["clf"].predict(Z_miss)
            else:
                df.loc[miss_mask, col] = bundle["clf"].predict(np.zeros((int(miss_mask.sum()), 1)))

            df[col] = df[col].astype(str)

        return df if is_df else df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self.cat_cols_, dtype=object)


# =============================================================================
# STAGE 3.5 · KNN-BASED ABERRANT DETECTOR & NEIGHBOR CELL REPAIRER
#   Input : Complete imputed DataFrame
#   Model : StandardScaler + OneHotEncoder -> NearestNeighbors(euclidean, brute)
#   Output: (is_aberrant mask, continuous normality score, KNN-repaired mask)
# =============================================================================
class ModelBasedAberrantDetector(BaseEstimator):
    """
    100% NearestNeighbors multivariate anomaly detector & neighbor cell repairer:
      1. Builds a standardized mixed-type representation (StandardScaler for numerics +
         OneHotEncoder for categoricals — fast and immune to Yeo-Johnson overflow/slowness).
      2. Fits NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="brute").
      3. Scores every row by its mean distance to k nearest training neighbors:
         threshold is calibrated at the (1 - contamination) training quantile.
      4. When aberrant_action="repair", compares each anomalous row against its k nearest
         normal training neighbors and masks extreme deviating cells to NaN for KNN re-imputation.
    """

    def __init__(
        self,
        contamination: Union[str, float] = 0.05,
        n_neighbors: int = 10,
        cell_z_threshold: float = 3.0,
    ):
        self.contamination = contamination
        self.n_neighbors = n_neighbors
        self.cell_z_threshold = cell_z_threshold

        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.num_scaler_: Optional[StandardScaler] = None
        self.cat_encoder_: Optional[OneHotEncoder] = None
        self.nn_model_: Optional[NearestNeighbors] = None
        self.Z_train_: Optional[np.ndarray] = None
        self.X_train_num_: Optional[np.ndarray] = None
        self.num_scales_: Optional[np.ndarray] = None
        self.distance_threshold_: float = 0.0
        self.distance_scale_: float = 1.0
        self.k_used_: int = 1

    def _build_feature_matrix(self, X_imputed: pd.DataFrame, fit: bool = False) -> np.ndarray:
        parts = []
        if self.numeric_cols_:
            num_arr = X_imputed[self.numeric_cols_].to_numpy(dtype=float, copy=True)
            if fit:
                self.num_scaler_ = StandardScaler().fit(num_arr)
                self.num_scaler_.mean_ = np.where(np.isnan(self.num_scaler_.mean_), 0.0, self.num_scaler_.mean_)
                self.num_scaler_.scale_ = np.where(
                    np.isnan(self.num_scaler_.scale_) | (self.num_scaler_.scale_ == 0.0),
                    1.0,
                    self.num_scaler_.scale_,
                )
            parts.append(np.nan_to_num(self.num_scaler_.transform(num_arr), nan=0.0))

        if self.categorical_cols_:
            cat_arr = X_imputed[self.categorical_cols_].astype(str).to_numpy()
            if fit:
                self.cat_encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                cat_enc = self.cat_encoder_.fit_transform(cat_arr)
            else:
                cat_enc = self.cat_encoder_.transform(cat_arr)
            parts.append(np.asarray(cat_enc, dtype=float))

        return np.hstack(parts) if parts else np.zeros((len(X_imputed), 1), dtype=float)

    def fit(
        self,
        X_imputed: pd.DataFrame,
        numeric_cols: list[str],
        categorical_cols: list[str],
    ) -> "ModelBasedAberrantDetector":
        self.numeric_cols_ = list(numeric_cols)
        self.categorical_cols_ = list(categorical_cols)
        Z = self._build_feature_matrix(X_imputed, fit=True)
        self.Z_train_ = Z

        if self.numeric_cols_:
            self.X_train_num_ = X_imputed[self.numeric_cols_].to_numpy(dtype=float, copy=True)
            self.num_scales_ = np.where(self.num_scaler_.scale_ > 0, self.num_scaler_.scale_, 1.0)
        else:
            self.X_train_num_ = None
            self.num_scales_ = None

        n_rows = len(Z)
        self.k_used_ = min(self.n_neighbors, max(1, n_rows - 1))
        self.nn_model_ = NearestNeighbors(
            n_neighbors=min(self.k_used_ + 1, n_rows),
            metric="euclidean",
            algorithm="brute",
            n_jobs=1,
        )
        self.nn_model_.fit(Z)

        dists, _ = self.nn_model_.kneighbors(Z)
        knn_dists = dists[:, 1:].mean(axis=1) if dists.shape[1] > 1 else dists[:, 0]

        if isinstance(self.contamination, str):
            med = float(np.median(knn_dists))
            mad = float(np.median(np.abs(knn_dists - med))) * 1.4826
            self.distance_threshold_ = med + 2.5 * max(mad, float(np.std(knn_dists)))
        else:
            q = float(np.clip(1.0 - float(self.contamination), 0.0, 1.0))
            self.distance_threshold_ = float(np.quantile(knn_dists, q))

        self.distance_scale_ = max(float(np.std(knn_dists)), 1e-6)
        return self

    def detect(self, X_imputed: pd.DataFrame, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """
        Scores rows via mean distance to k nearest training neighbors.
        Pass exclude_self=True when scoring the training matrix itself so self-match (d=0)
        is excluded, matching fit() threshold calibration exactly.
        Returns (is_aberrant, normality_score) where negative normality_score = aberrant.
        """
        Z = self._build_feature_matrix(X_imputed, fit=False)
        if exclude_self and len(self.Z_train_) > 1:
            n_q = min(self.k_used_ + 1, len(self.Z_train_))
            dists, _ = self.nn_model_.kneighbors(Z, n_neighbors=n_q)
            knn_dists = dists[:, 1:].mean(axis=1) if dists.shape[1] > 1 else dists[:, 0]
        else:
            dists, _ = self.nn_model_.kneighbors(Z, n_neighbors=self.k_used_)
            knn_dists = dists.mean(axis=1)

        # Positive = normal, negative = aberrant (consistent with IsolationForest convention)
        normality_score = (self.distance_threshold_ - knn_dists) / self.distance_scale_
        is_aberrant = normality_score < 0.0
        return is_aberrant, normality_score

    def mask_anomalous_cells(self, X_imputed: pd.DataFrame, is_aberrant: np.ndarray) -> pd.DataFrame:
        """
        Compares each aberrant row against its k nearest normal training neighbors in
        NearestNeighbors space and masks extreme numeric deviations to NaN for KNN re-imputation.
        """
        X_masked = X_imputed.copy()
        aberrant_idx = np.where(is_aberrant)[0]
        if len(aberrant_idx) == 0 or not self.numeric_cols_ or self.X_train_num_ is None:
            return X_masked

        for col in self.numeric_cols_:
            X_masked[col] = X_masked[col].astype("float64")

        Z_sub = self._build_feature_matrix(X_masked.iloc[aberrant_idx], fit=False)
        k_query = min(self.k_used_ + 1, len(self.Z_train_))
        _, nbr_indices = self.nn_model_.kneighbors(Z_sub, n_neighbors=k_query)

        for local_i, row_pos in enumerate(aberrant_idx):
            nbrs = nbr_indices[local_i]
            # Exclude exact self if present in training set
            if len(nbrs) > 1:
                nbrs = nbrs[1:]
            nbr_means = np.mean(self.X_train_num_[nbrs], axis=0)
            row_vals = X_masked.iloc[row_pos][self.numeric_cols_].to_numpy(dtype=float)
            z_devs = np.abs(row_vals - nbr_means) / self.num_scales_

            masked_any = False
            for j, col in enumerate(self.numeric_cols_):
                if z_devs[j] >= self.cell_z_threshold:
                    X_masked.iat[row_pos, X_masked.columns.get_loc(col)] = np.nan
                    masked_any = True
            if not masked_any and len(z_devs) > 0:
                worst_j = int(np.argmax(z_devs))
                X_masked.iat[row_pos, X_masked.columns.get_loc(self.numeric_cols_[worst_j])] = np.nan

        return X_masked


# =============================================================================
# STAGE 3 ORCHESTRATOR · KNN-BASED DATA CLEANER (Leak-Free sklearn Transformer)
#   Steps: [3.1 CatNormalizer] -> [3.2 VarianceFilter] -> [3.3 KNNImputer]
#          -> [3.4 KNeighborsCatImputer] -> [3.5 NearestNeighbors AberrantDetector]
# =============================================================================
class ModelBasedDataCleaner(BaseEstimator, TransformerMixin):
    """
    100% KNN/NearestNeighbors-driven, leak-free data cleaner fitted strictly on Train:
      3.1 Categorical variant normalization (TF-IDF + NearestNeighbors cosine graph + 1-NN)
      3.2 Constant/zero-variance feature removal (VarianceThreshold(0.0))
      3.3 Numeric missing imputation (StandardScaler + KNNImputer)
      3.4 Categorical missing imputation (KNeighborsClassifier)
      3.5 Multivariate aberrant detection & repair (NearestNeighbors distance scoring)
    """

    def __init__(
        self,
        aberrant_action: str = "drop",
        contamination: Union[str, float] = 0.05,
        min_class_samples: int = 2,
        cluster_distance_threshold: float = 0.08,
        prune_low_importance: bool = False,
        n_neighbors: int = 5,
    ):
        normalized_action = "repair" if aberrant_action == "clip" else aberrant_action
        if normalized_action not in {"drop", "repair", "flag"}:
            raise ValueError("aberrant_action must be one of {'drop', 'repair', 'flag'}")
        self.aberrant_action = normalized_action
        self.contamination = contamination
        self.min_class_samples = min_class_samples
        self.cluster_distance_threshold = cluster_distance_threshold
        self.prune_low_importance = prune_low_importance
        self.n_neighbors = n_neighbors

        self.cat_normalizer_: Optional[ModelBasedCategoricalNormalizer] = None
        self.variance_filter_: Optional[ModelBasedVarianceFilter] = None
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.num_imputer_: Optional[ModelBasedNumericImputer] = None
        self.cat_imputer_: Optional[ModelBasedCategoricalImputer] = None
        self.aberrant_detector_: Optional[ModelBasedAberrantDetector] = None
        self.dropped_const_cols_: list[str] = []

    def fit(self, X_train: pd.DataFrame, y_train: Optional[np.ndarray] = None) -> "ModelBasedDataCleaner":
        """Fits all Stage 3 KNN cleaning models strictly on training data."""
        self.cat_normalizer_ = ModelBasedCategoricalNormalizer(
            cluster_distance_threshold=self.cluster_distance_threshold
        )
        X_norm = self.cat_normalizer_.fit_transform(X_train)

        self.variance_filter_ = ModelBasedVarianceFilter(
            prune_low_importance=self.prune_low_importance,
            n_neighbors=self.n_neighbors,
        )
        X_filt = self.variance_filter_.fit_transform(X_norm, y_train)
        self.dropped_const_cols_ = list(self.variance_filter_.dropped_cols_)

        self.numeric_cols_ = X_filt.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols_ = X_filt.select_dtypes(exclude=[np.number]).columns.tolist()

        self.num_imputer_ = ModelBasedNumericImputer(n_neighbors=self.n_neighbors)
        if self.numeric_cols_:
            X_num_imp = pd.DataFrame(
                self.num_imputer_.fit_transform(X_filt[self.numeric_cols_]),
                columns=self.numeric_cols_,
                index=X_filt.index,
            )
        else:
            self.num_imputer_.fit(np.empty((len(X_filt), 0)))
            X_num_imp = pd.DataFrame(index=X_filt.index)

        self.cat_imputer_ = ModelBasedCategoricalImputer(n_neighbors=self.n_neighbors)
        if self.categorical_cols_:
            self.cat_imputer_.fit(X_filt[self.categorical_cols_], X_num_imputed=X_num_imp)

        X_train_imp = self.impute_only(X_filt)
        self.aberrant_detector_ = ModelBasedAberrantDetector(
            contamination=self.contamination,
            n_neighbors=max(self.n_neighbors, 10),
        )
        self.aberrant_detector_.fit(
            X_train_imp,
            numeric_cols=self.numeric_cols_,
            categorical_cols=self.categorical_cols_,
        )
        return self

    def impute_only(self, X_filtered: pd.DataFrame) -> pd.DataFrame:
        X = X_filtered.copy()
        if self.numeric_cols_ and self.num_imputer_ is not None:
            X_num_imp = pd.DataFrame(
                self.num_imputer_.transform(X[self.numeric_cols_]),
                columns=self.numeric_cols_,
                index=X.index,
            )
            X[self.numeric_cols_] = X_num_imp
        else:
            X_num_imp = pd.DataFrame(index=X.index)

        if self.categorical_cols_ and self.cat_imputer_ is not None:
            X_cat_imp = self.cat_imputer_.transform(X[self.categorical_cols_], X_num_imputed=X_num_imp)
            X[self.categorical_cols_] = X_cat_imp

        return X

    def transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        X_norm = self.cat_normalizer_.transform(X_df)
        X_filt = self.variance_filter_.transform(X_norm)
        return self.impute_only(X_filt)

    def clean_train(
        self, X_train: pd.DataFrame, y_train: np.ndarray
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, int]:
        X_imp = self.transform(X_train)
        is_aberrant, scores = self.aberrant_detector_.detect(X_imp, exclude_self=True)
        n_removed = 0

        if self.aberrant_action == "drop" and is_aberrant.any():
            class_counts = pd.Series(y_train).value_counts().to_dict()
            keep_mask = np.ones(len(X_imp), dtype=bool)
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

        elif self.aberrant_action == "repair" and is_aberrant.any():
            X_masked = self.aberrant_detector_.mask_anomalous_cells(X_imp, is_aberrant)
            X_imp = self.impute_only(X_masked)

        return X_imp.reset_index(drop=True), y_train, is_aberrant, scores, n_removed

    def clean_test(self, X_test: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        X_imp = self.transform(X_test)
        is_aberrant, scores = self.aberrant_detector_.detect(X_imp, exclude_self=False)
        return X_imp.reset_index(drop=True), is_aberrant, scores


# =============================================================================
# PIPELINE SCHEMATIZER (Detailed Visual & Structured Step Documentation)
# =============================================================================
class PipelineSchematizer:
    """
    Generates detailed schematization for the 100% Unified KNN Cleaning Pipeline
    in console ASCII, structured step-table, and Markdown + Mermaid formats.
    """

    def __init__(self, aberrant_action: str = "drop", contamination: Union[str, float] = 0.05):
        self.aberrant_action = aberrant_action
        self.contamination = contamination

    def get_step_specs(self) -> list[dict[str, str]]:
        return [
            {
                "step": "1.1",
                "stage": "Ingestion",
                "component": "UniversalDatasetPipeline._discover_files",
                "model": "Magic-Byte Sniffer + ZIP/UCI Multi-Line Filter",
                "scope": "Pre-split (I/O)",
                "io": "Raw files / ZIPs -> (filename, raw_bytes)",
            },
            {
                "step": "1.2",
                "stage": "Ingestion",
                "component": "ModelBasedHeaderClassifier",
                "model": "StandardScaler -> KNeighborsClassifier",
                "scope": "Pre-split (Meta-Model)",
                "io": "Row 0 vs. Body features -> Header vs. Headerless decision",
            },
            {
                "step": "2.1",
                "stage": "Schema Modeling",
                "component": "ModelBasedTokenCleaner",
                "model": "TfidfVectorizer -> KNeighborsClassifier(cosine) + KNeighborsClassifier",
                "scope": "Pre-split (Meta-Models)",
                "io": "Dirty strings/sentinels -> Typed DataFrame with true np.nan",
            },
            {
                "step": "2.2",
                "stage": "Role Inference",
                "component": "ModelBasedColumnRoleClassifier",
                "model": "TfidfVectorizer + NearestNeighbors(cosine) + KNeighborsClassifier",
                "scope": "Pre-split (Meta-Model)",
                "io": "Column descriptors -> {target, id, free_text, feature} classification",
            },
            {
                "step": "2.3",
                "stage": "Deduplication",
                "component": "ModelBasedDeduplicator",
                "model": "OrdinalEncoder + StandardScaler -> NearestNeighbors(euclidean, brute)",
                "scope": "Pre-split (Leak Prevention)",
                "io": "Full (X, y) -> Deduplicated (X, y) via radius neighbor graph",
            },
            {
                "step": "2.4",
                "stage": "Split Barrier",
                "component": "Stratified Split",
                "model": "Stratified train_test_split + LabelEncoder",
                "scope": "Leak-Free Boundary",
                "io": "Deduplicated (X, y) -> (X_train_raw, X_test_raw, y_train_raw, y_test)",
            },
            {
                "step": "3.1",
                "stage": "Text Normalization",
                "component": "ModelBasedCategoricalNormalizer",
                "model": "TfidfVectorizer(char_wb) + NearestNeighbors(cosine radius graph + 1-NN)",
                "scope": "Train-only Fit",
                "io": "Variant categories ('High'/'high') -> Canonical cluster labels",
            },
            {
                "step": "3.2",
                "stage": "Feature Filtering",
                "component": "ModelBasedVarianceFilter",
                "model": "OrdinalEncoder -> VarianceThreshold(0.0)",
                "scope": "Train-only Fit",
                "io": "Normalized features -> Non-constant informative feature subset",
            },
            {
                "step": "3.3",
                "stage": "Numeric Imputation",
                "component": "ModelBasedNumericImputer",
                "model": "StandardScaler -> KNNImputer(n_neighbors=5, weights='distance') -> Inv",
                "scope": "Train-only Fit",
                "io": "Incomplete numeric columns -> Complete imputed numeric columns",
            },
            {
                "step": "3.4",
                "stage": "Categorical Imputation",
                "component": "ModelBasedCategoricalImputer",
                "model": "KNeighborsClassifier(weights='distance') over scaled num + OHE('__MISSING__')",
                "scope": "Train-only Fit",
                "io": "Incomplete categorical columns -> Complete imputed categorical columns",
            },
            {
                "step": "3.5",
                "stage": "Aberrant Detection",
                "component": "ModelBasedAberrantDetector",
                "model": f"StandardScaler + OneHotEncoder -> NearestNeighbors(euclidean) ({self.aberrant_action}, c={self.contamination})",
                "scope": "Train-only Fit (Test Flag-Only)",
                "io": "Imputed features -> Cleaned Train + Anomaly-Flagged Test",
            },
            {
                "step": "4.1",
                "stage": "Feature Encoding",
                "component": "UniversalDatasetPipeline.build_preprocessor",
                "model": "WritableFloatTransformer -> KNNImputer -> StandardScaler | KNeighborsCatImputer -> OneHotEncoder",
                "scope": "Train-only Fit",
                "io": "Cleaned DataFrames -> Normalized & One-Hot Encoded NumPy ML matrices",
            },
            {
                "step": "4.2",
                "stage": "Export & Reporting",
                "component": "UniversalDatasetPipeline + PipelineSchematizer",
                "model": "Artifact Exporter (CSV + Markdown + Mermaid)",
                "scope": "Post-processing",
                "io": "Cleaned datasets + cleaning_report.csv + pipeline_schema.md",
            },
        ]

    def render_ascii_diagram(self) -> str:
        lines = [
            "====================================================================================================",
            "         100% UNIFIED KNN-BASED DATA CLEANING PIPELINE · DETAILED SCHEMATIZATION",
            "====================================================================================================",
            "",
            "  [RAW DATA FILES: CSV, TSV, XLSX, XLS, Parquet, JSON, ARFF, DATA, TXT, ZIP]",
            "        │",
            "        ▼",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 1 · INGESTION                                                                        │",
            "  │   [1.1] File Discovery, ZIP Extraction & UCI Multi-Line Filtering                          │",
            "  │   [1.2] ModelBasedHeaderClassifier ........... StandardScaler -> KNeighborsClassifier      │",
            "  └────────────────────────────────────────────────────────────────────────────────────────────┘",
            "        │",
            "        ▼",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 2 · PRE-SPLIT STRUCTURAL KNN MODELS                                                  │",
            "  │   [2.1] ModelBasedTokenCleaner ............... TF-IDF -> KNeighborsClassifier (Tok/Type)   │",
            "  │   [2.2] ModelBasedColumnRoleClassifier ....... NearestNeighbors + KNeighborsClassifier     │",
            "  │   [2.3] ModelBasedDeduplicator ............... NearestNeighbors(euclidean radius graph)    │",
            "  └────────────────────────────────────────────────────────────────────────────────────────────┘",
            "        │",
            "        ▼",
            "  ═══════════════ [2.4] 🔒 STRATIFIED TRAIN / TEST SPLIT BARRIER (LEAK-FREE) 🔒 ════════════════",
            "        │                                                               │",
            "        ▼ (FIT + TRANSFORM on Train)                                    ▼ (TRANSFORM ONLY)",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 3 · LEAK-FREE KNN DATA CLEANING (ModelBasedDataCleaner)                              │",
            "  │   [3.1] ModelBasedCategoricalNormalizer ...... TF-IDF + NearestNeighbors(cosine graph)     │",
            "  │   [3.2] ModelBasedVarianceFilter ............. VarianceThreshold(0.0)                      │",
            "  │   [3.3] ModelBasedNumericImputer ............. StandardScaler -> KNNImputer -> Inv         │",
            "  │   [3.4] ModelBasedCategoricalImputer ......... KNeighborsClassifier(OHE '__MISSING__')     │",
            "  │   [3.5] ModelBasedAberrantDetector ........... NearestNeighbors(euclidean k-NN distance)   │",
            f"  │         (Train action: '{self.aberrant_action:<6}' | Contamination: {str(self.contamination):<6} | Test: flag only)       │",
            "  └────────────────────────────────────────────────────────────────────────────────────────────┘",
            "        │",
            "        ▼",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 4 · KNN PREPROCESSOR & ARTIFACT EXPORT                                               │",
            "  │   [4.1] ColumnTransformer .................... KNNImputer + StandardScaler / OneHotEncoder │",
            "  │   [4.2] Export ............................... Cleaned CSVs + Report + Pipeline Schema     │",
            "  └────────────────────────────────────────────────────────────────────────────────────────────┘",
        ]
        return "\n".join(lines)

    def render_mermaid_diagram(self) -> str:
        return "\n".join([
            "```mermaid",
            "flowchart TD",
            '    RAW["Raw Files (CSV, TSV, XLSX, Parquet, JSON, ARFF, ZIP)"] --> S11',
            '    subgraph STAGE1 ["Stage 1: Ingestion"]',
            '        S11["1.1 Recursive Discovery, ZIP Unpacking & UCI Filter"] --> S12["1.2 ModelBasedHeaderClassifier (KNeighborsClassifier)"]',
            "    end",
            "    S12 --> S21",
            '    subgraph STAGE2 ["Stage 2: Pre-Split Structural KNN Models"]',
            '        S21["2.1 ModelBasedTokenCleaner (TF-IDF + KNeighborsClassifier)"] --> S22["2.2 ModelBasedColumnRoleClassifier (NearestNeighbors + KNeighborsClassifier)"]',
            '        S22 --> S23["2.3 ModelBasedDeduplicator (NearestNeighbors Radius Graph)"]',
            "    end",
            '    S23 --> SPLIT{"2.4 Stratified Train/Test Split (Leak-Free Barrier)"}',
            '    SPLIT -->|"Train Split (Fit + Transform)"| S31',
            '    SPLIT -->|"Test Split (Transform Only)"| S31',
            '    subgraph STAGE3 ["Stage 3: ModelBasedDataCleaner (Unified KNN Family)"]',
            '        S31["3.1 ModelBasedCategoricalNormalizer (TF-IDF + NearestNeighbors Cosine Graph)"] --> S32["3.2 ModelBasedVarianceFilter (VarianceThreshold)"]',
            '        S32 --> S33["3.3 ModelBasedNumericImputer (Scaled KNNImputer)"]',
            '        S33 --> S34["3.4 ModelBasedCategoricalImputer (KNeighborsClassifier)"]',
            f'        S34 --> S35["3.5 ModelBasedAberrantDetector (NearestNeighbors Distance | {self.aberrant_action})"]',
            "    end",
            "    S35 --> S41",
            '    subgraph STAGE4 ["Stage 4: Encoding & Export"]',
            '        S41["4.1 ColumnTransformer (KNNImputer + StandardScaler / OneHotEncoder)"] --> S42["4.2 Cleaned CSVs, Cleaning Report & Schema"]',
            "    end",
            "```",
        ])

    def export_markdown_schema(
        self,
        output_path: Union[str, Path],
        datasets: Optional[dict] = None,
    ) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        specs = self.get_step_specs()

        md_lines = [
            "# Unified KNN-Based Data Cleaning Pipeline — Detailed Schematization",
            "",
            "## 1. Architecture Flowchart (Mermaid)",
            "",
            self.render_mermaid_diagram(),
            "",
            "## 2. Detailed Step-by-Step Model Specification",
            "",
            "| Step | Stage | Component | ML Model Used | Fit Scope | Input → Output |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for s in specs:
            md_lines.append(
                f"| `{s['step']}` | {s['stage']} | `{s['component']}` | {s['model']} | {s['scope']} | {s['io']} |"
            )

        md_lines.extend([
            "",
            "## 3. Console ASCII Blueprint",
            "",
            "```text",
            self.render_ascii_diagram(),
            "```",
        ])

        if datasets:
            md_lines.extend([
                "",
                "## 4. Per-Dataset Model Execution Trace",
                "",
                "| Dataset | Header Model | Target (KNN Role Model) | Dups (NN) | Variants Merged (NN) | Num Imputer Model | Aberrant Removed / Flagged |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ])
            for key, entry in datasets.items():
                m = entry["metadata"]
                trace = m.get("model_trace", {})
                md_lines.append(
                    f"| `{key}` | {trace.get('header_decision', 'N/A')} | `{m['inferred_target']}` "
                    f"| {m['duplicates_removed']} | {trace.get('merged_category_variants', 0)} "
                    f"| `{trace.get('numeric_imputer_model', 'N/A')}` "
                    f"| {m['aberrant_train_removed']} tr / {m['aberrant_test_flagged']} te |"
                )

        path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return path


# =============================================================================
# END-TO-END ORCHESTRATOR · UNIVERSAL KNN-BASED DATASET PIPELINE
# =============================================================================
class UniversalDatasetPipeline:
    """
    Zero-config, 100% KNN-unified ingestion, cleaning, schematization, and leak-free
    preprocessing pipeline for tabular classification datasets.

    Contains ZERO static functions (@staticmethod / @classmethod / standalone helpers).
    """

    DATA_EXTENSIONS = {
        ".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl", ".arff", ".data", ".txt"
    }
    IGNORED_EXTENSIONS = {
        ".py", ".pyc", ".md", ".rst", ".names", ".readme", ".cost", ".delay",
        ".expense", ".group", ".mod", ".bak", ".yaml", ".yml", ".toml", ".lock",
        ".cfg", ".ini", ".sh", ".ipynb", ".pdf", ".png", ".jpg", ".svg"
    }
    IGNORED_FILENAMES = {
        "index", "warning", "ask-detrano", "readme", "license",
        "notedup", "noteduplicates.txt", "requirements.txt",
        "dataset_summary.csv", "cleaning_report.csv", "pipeline_schema.md",
    }
    IGNORED_PATH_PARTS = {
        "costs", "__pycache__", ".git", ".venv", "venv",
        "cleaned_datasets", "results", "catboost_info",
    }

    def __init__(
        self,
        data_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        max_categories: int = 25,
        deduplicate: bool = True,
        duplicate_radius: float = 1e-9,
        cluster_distance_threshold: float = 0.08,
        prune_low_importance: bool = False,
        aberrant_action: str = "drop",
        contamination: Union[str, float] = 0.05,
        n_neighbors: int = 5,
        use_power_transform: bool = False,
        save_cleaned_copies: bool = True,
        target_overrides: Optional[dict[str, str]] = None,
        random_state: int = 42,
    ):
        base_dir = Path(__file__).resolve().parent
        if data_dir is None:
            datasets_subdir = base_dir / "datasets"
            self.data_dir = datasets_subdir if datasets_subdir.is_dir() else base_dir
        else:
            self.data_dir = Path(data_dir)

        self.output_dir = Path(output_dir) if output_dir else (base_dir / "cleaned_datasets")
        self.ignored_path_parts = set(self.IGNORED_PATH_PARTS) | {self.output_dir.name.lower()}

        self.max_categories = max_categories
        self.deduplicate = deduplicate
        self.duplicate_radius = duplicate_radius
        self.cluster_distance_threshold = cluster_distance_threshold
        self.prune_low_importance = prune_low_importance
        self.aberrant_action = "repair" if aberrant_action == "clip" else aberrant_action
        self.contamination = contamination
        self.n_neighbors = n_neighbors
        self.use_power_transform = use_power_transform
        self.save_cleaned_copies = save_cleaned_copies
        self.target_overrides = target_overrides or {}
        self.random_state = random_state

        # Pre-fit Stage 1 & Stage 2 KNN meta-models (instance-owned, zero static helpers)
        self.header_classifier = ModelBasedHeaderClassifier(n_neighbors=3).fit()
        self.token_cleaner = ModelBasedTokenCleaner(n_neighbors=3).fit()
        self.role_classifier = ModelBasedColumnRoleClassifier(
            max_categories=self.max_categories,
            n_neighbors=3,
        ).fit()
        self.schematizer = PipelineSchematizer(
            aberrant_action=self.aberrant_action,
            contamination=self.contamination,
        )

    # -------------------------------------------------------------------------
    # STAGE 1 · FILE DISCOVERY & FORMAT-AWARE READER
    # -------------------------------------------------------------------------
    def _is_valid_data_member(self, member_path: str) -> bool:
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

    def _is_raw_multiline_uci_dump(self, raw_bytes: bytes, has_processed_sibling: bool) -> bool:
        """
        Detects unprocessed multi-line UCI Heart Disease .data dumps (e.g. cleveland.data,
        hungarian.data, long-beach-va.data, switzerland.data, new.data) where records wrap
        across 10-12 space-separated lines of unequal lengths (7, 8, ..., 5/3 tokens) or
        contain NUL corruption bytes.
        """
        if not has_processed_sibling:
            return False
        if b"\x00" in raw_bytes[:65536]:
            return True
        sample_text = raw_bytes[:8192].decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in sample_text.splitlines() if ln.strip()][:25]
        if len(lines) < 10:
            return False
        # Standard UCI tabular files use commas; multi-line raw dumps use whitespace & varying token counts
        if "," in lines[0]:
            return False
        token_counts = [len(ln.split()) for ln in lines]
        return len(set(token_counts)) > 1 and token_counts[0] == 7 and 8 in token_counts

    def _discover_files(self) -> list[tuple[str, bytes]]:
        discovered: list[tuple[str, bytes]] = []
        loose_candidates: list[Path] = []

        for path in sorted(self.data_dir.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel_parts = path.relative_to(self.data_dir).parts[:-1]
            if any(part.startswith(".") or part.lower() in self.ignored_path_parts for part in rel_parts):
                continue

            raw_bytes = path.read_bytes()
            if not raw_bytes:
                continue

            if raw_bytes[:4] == b"PK\x03\x04" and path.suffix.lower() == ".zip":
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    members = [
                        m for m in sorted(zf.namelist())
                        if not m.endswith("/") and self._is_valid_data_member(m)
                    ]
                    processed_members = [
                        m for m in members if Path(m).name.lower().startswith("processed.")
                    ]
                    selected_members = processed_members if processed_members else members
                    for inner_name in selected_members:
                        inner_bytes = zf.read(inner_name)
                        if inner_bytes:
                            discovered.append((f"{path.stem}__{Path(inner_name).name}", inner_bytes))
            elif self._is_valid_data_member(path.name):
                loose_candidates.append(path)

        # Check per-directory whether processed.*.data siblings exist so extracted UCI archives
        # skip raw multi-line wrapped dumps (cleveland/hungarian/long-beach-va/new/switzerland.data)
        dirs_with_processed = {
            p.parent for p in loose_candidates if p.name.lower().startswith("processed.")
        }
        for path in loose_candidates:
            raw_bytes = path.read_bytes()
            if (
                path.suffix.lower() == ".data"
                and not path.name.lower().startswith(("processed.", "reprocessed."))
                and self._is_raw_multiline_uci_dump(raw_bytes, path.parent in dirs_with_processed)
            ):
                continue
            discovered.append((path.name, raw_bytes))

        return discovered

    def _read_bytes_to_df(self, filename: str, raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
        """Reads tabular bytes into a DataFrame and uses KNN header classification for text tables."""
        ext = Path(filename).suffix.lower()

        # 1. Apache Parquet
        if raw_bytes[:4] == b"PAR1" or ext == ".parquet":
            return pd.read_parquet(io.BytesIO(raw_bytes)), "parquet_schema"

        # 2. Excel (.xlsx / .xls)
        if (
            raw_bytes[:4] == b"PK\x03\x04"
            or raw_bytes[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
            or ext in {".xlsx", ".xls"}
        ):
            return pd.read_excel(io.BytesIO(raw_bytes), keep_default_na=False), "excel_header"

        # 3. Character encoding auto-detection
        detection = from_bytes(raw_bytes).best()
        text = str(detection) if detection is not None else raw_bytes.decode("utf-8", errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Empty file.")

        # 4. JSON / JSONL
        if text.lstrip().startswith(("[", "{")) or ext in {".json", ".jsonl"}:
            try:
                return pd.read_json(io.StringIO(text)), "json_keys"
            except ValueError:
                return pd.read_json(io.StringIO(text), lines=True), "jsonl_keys"

        # 5. Weka ARFF
        if any(line.lower().startswith("@relation") for line in lines[:15]) or ext == ".arff":
            data, _ = arff.loadarff(io.StringIO(text))
            df = pd.DataFrame(data)
            for col in df.select_dtypes(include=["object", "string"]).columns:
                df[col] = df[col].map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
            return df, "arff_attributes"

        # 6. Delimited text — sniff delimiter from first 20 non-empty lines
        sample = "\n".join(lines[:20])
        delimiters = [",", ";", "\t", "|", " "]
        best_sep = max(delimiters, key=lambda d: sample.count(d))
        sep_arg = r"\s+" if best_sep == " " else best_sep
        engine_arg = "python" if best_sep == " " else "c"

        try:
            df = pd.read_csv(
                io.StringIO(text),
                sep=sep_arg,
                engine=engine_arg,
                keep_default_na=False,
            )
        except (pd.errors.ParserError, ValueError):
            df = pd.read_csv(
                io.StringIO(text),
                sep=sep_arg,
                engine="python",
                keep_default_na=False,
                on_bad_lines="skip",
            )

        # Stage 1.2: Use fitted KNeighborsClassifier header model to detect headerless files
        if self.header_classifier.predict_is_headerless(df):
            try:
                df = pd.read_csv(
                    io.StringIO(text),
                    sep=sep_arg,
                    engine=engine_arg,
                    header=None,
                    keep_default_na=False,
                )
            except (pd.errors.ParserError, ValueError):
                df = pd.read_csv(
                    io.StringIO(text),
                    sep=sep_arg,
                    engine="python",
                    header=None,
                    keep_default_na=False,
                    on_bad_lines="skip",
                )
            df.columns = [f"col_{i}" for i in range(df.shape[1])]
            return df, "headerless (KNN)"

        return df, "named_header (KNN)"

    # -------------------------------------------------------------------------
    # STAGE 4.1 · KNN-BASED SKLEARN PREPROCESSOR
    # -------------------------------------------------------------------------
    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """
        Builds a leak-free ColumnTransformer using exclusively KNN models & standard scalers:
          • Numeric     -> WritableFloatTransformer -> ModelBasedNumericImputer (KNNImputer)
                        -> StandardScaler (or PowerTransformer if use_power_transform=True)
          • Categorical -> ModelBasedCategoricalImputer (KNeighborsClassifier) -> OneHotEncoder
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        scaler_step = (
            PowerTransformer(method="yeo-johnson", standardize=True)
            if self.use_power_transform
            else StandardScaler()
        )

        transformers = []
        if numeric_cols:
            transformers.append((
                "num",
                Pipeline([
                    ("writable", WritableFloatTransformer()),
                    ("imputer", ModelBasedNumericImputer(n_neighbors=self.n_neighbors)),
                    ("scaler", scaler_step),
                ]),
                numeric_cols,
            ))

        if categorical_cols:
            transformers.append((
                "cat",
                Pipeline([
                    ("imputer", ModelBasedCategoricalImputer(n_neighbors=self.n_neighbors)),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical_cols,
            ))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    # -------------------------------------------------------------------------
    # STAGE 4.2 · CLEANED COPY EXPORT
    # -------------------------------------------------------------------------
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
        splits_dir = self.output_dir / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)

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

        train_path = splits_dir / f"{dataset_key}_train.csv"
        test_path = splits_dir / f"{dataset_key}_test.csv"
        train_df.drop(columns=["split"]).to_csv(train_path, index=False)
        test_df.drop(columns=["split"]).to_csv(test_path, index=False)

        combined_path = self.output_dir / f"{dataset_key}_cleaned.csv"
        pd.concat([train_df, test_df], ignore_index=True).to_csv(combined_path, index=False)

        return {
            "combined_csv": str(combined_path),
            "train_csv": str(train_path),
            "test_csv": str(test_path),
        }

    # -------------------------------------------------------------------------
    # END-TO-END ORCHESTRATION
    # -------------------------------------------------------------------------
    def print_schema(self) -> None:
        print(self.schematizer.render_ascii_diagram())

    def load_all(self, test_size: float = 0.2, random_state: Optional[int] = None) -> dict:
        """
        Executes Stages 1 -> 4 on every discovered dataset using strictly the KNN model family.
        """
        seed = self.random_state if random_state is None else random_state
        datasets = {}
        files = self._discover_files()

        pbar = _ProgressBar(files, total=len(files), desc="Datasets", unit="file", dynamic_ncols=True)
        for filename, raw_bytes in pbar:
            dataset_key = Path(filename).stem
            pbar.set_description_str(f"Datasets [{dataset_key[:28]}]")
            try:
                # --- STAGE 1: Format-Aware Ingestion + KNN Header Model ---
                pbar.set_postfix_str("1.1-1.2 ingest + KNN header")
                df, header_decision = self._read_bytes_to_df(filename, raw_bytes)
                raw_rows = len(df)

                # --- STAGE 2.1: KNN Token & Type Cleaning ---
                pbar.set_postfix_str("2.1 KNN token/type")
                df = self.token_cleaner.transform(df)
                if df.shape[0] < 20 or df.shape[1] < 2:
                    pbar.write(f"[SKIPPED] {filename}: Insufficient rows/columns after token cleaning {df.shape}")
                    continue

                # --- STAGE 2.2: KNN Column Role Classification ---
                pbar.set_postfix_str("2.2 KNN role classifier")
                target_col, feature_cols, dropped_role_cols, role_map = self.role_classifier.classify_columns(
                    df,
                    target_override=self.target_overrides.get(dataset_key),
                )

                before_target_drop = len(df)
                df = df.dropna(subset=[target_col]).copy()
                dropped_missing_target = before_target_drop - len(df)

                X_filtered = df[feature_cols].copy()
                y_series = df[target_col].copy()
                raw_feature_count = X_filtered.shape[1]

                # --- STAGE 2.3: NearestNeighbors Deduplication ---
                duplicates_removed = 0
                if self.deduplicate and raw_feature_count > 0:
                    pbar.set_postfix_str("2.3 NN deduplicator")
                    deduplicator = ModelBasedDeduplicator(
                        duplicate_radius=self.duplicate_radius,
                        random_state=seed,
                    )
                    X_filtered, y_series, duplicates_removed = deduplicator.fit_transform_pair(
                        X_filtered, y_series
                    )
                else:
                    X_filtered = X_filtered.reset_index(drop=True)
                    y_series = y_series.reset_index(drop=True)

                class_counts = y_series.value_counts()
                valid_classes = class_counts[class_counts >= 2].index
                valid_mask = y_series.isin(valid_classes)
                X_pre_split = X_filtered.loc[valid_mask].reset_index(drop=True)
                y_series = y_series.loc[valid_mask].reset_index(drop=True)

                if X_pre_split.shape[0] < 20 or X_pre_split.shape[1] < 1 or y_series.nunique() < 2:
                    pbar.write(f"[SKIPPED] {filename}: Insufficient data after Stage 2 models")
                    continue

                le = LabelEncoder()
                y = le.fit_transform(y_series.astype(str))

                final_class_counts = y_series.astype(str).value_counts().to_dict()
                imbalance_ratio = round(max(final_class_counts.values()) / min(final_class_counts.values()), 2)

                # --- STAGE 2.4: LEAK-FREE STRATIFIED SPLIT BARRIER ---
                pbar.set_postfix_str("2.4 stratified split")
                X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
                    X_pre_split, y, test_size=test_size, random_state=seed, stratify=y
                )

                # --- STAGE 3: 100% KNN-BASED DATA CLEANER (Fit on Train ONLY!) ---
                pbar.set_postfix_str("3.1-3.5 fitting KNN cleaner")
                cleaner = ModelBasedDataCleaner(
                    aberrant_action=self.aberrant_action,
                    contamination=self.contamination,
                    min_class_samples=2,
                    cluster_distance_threshold=self.cluster_distance_threshold,
                    prune_low_importance=self.prune_low_importance,
                    n_neighbors=self.n_neighbors,
                )
                cleaner.fit(X_train_raw, y_train_raw)

                kept_cols = cleaner.variance_filter_.kept_cols_
                if len(kept_cols) < 1:
                    pbar.write(f"[SKIPPED] {filename}: No non-constant features left after VarianceThreshold")
                    continue

                # Measure missingness over the surviving clean feature columns
                X_pre_kept = X_pre_split[kept_cols]
                missing_cells_before = int(X_pre_kept.isna().sum().sum())
                missing_pct = float(missing_cells_before / X_pre_kept.size * 100.0)

                pbar.set_postfix_str("3.1-3.5 cleaning train/test")
                X_train_clean, y_train, train_aberrant, train_scores, aberrant_train_removed = (
                    cleaner.clean_train(X_train_raw, y_train_raw)
                )
                X_test_clean, test_aberrant, test_scores = cleaner.clean_test(X_test_raw)

                # --- STAGE 4.2a: Save Cleaned Human-Readable Copies ---
                saved_paths = {}
                if self.save_cleaned_copies:
                    pbar.set_postfix_str("4.2 saving cleaned CSVs")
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

                # --- STAGE 4.1: KNN-Based Encoding & Scaling ---
                pbar.set_postfix_str("4.1 encoding & scaling")
                unfitted_preprocessor = self.build_preprocessor(X_train_clean)
                preprocessor = clone(unfitted_preprocessor)
                try:
                    X_train = preprocessor.fit_transform(X_train_clean)
                    X_test = preprocessor.transform(X_test_clean)
                except Exception:
                    # Fallback strictly to StandardScaler inside ColumnTransformer if PowerTransformer overflows
                    prev_pt = self.use_power_transform
                    self.use_power_transform = False
                    unfitted_preprocessor = self.build_preprocessor(X_train_clean)
                    self.use_power_transform = prev_pt
                    preprocessor = clone(unfitted_preprocessor)
                    X_train = preprocessor.fit_transform(X_train_clean)
                    X_test = preprocessor.transform(X_test_clean)

                try:
                    feature_names_out = preprocessor.get_feature_names_out().tolist()
                except Exception:
                    feature_names_out = [f"f_{i}" for i in range(X_train.shape[1])]

                model_trace = {
                    "header_decision": header_decision,
                    "column_roles": role_map,
                    "merged_category_variants": int(cleaner.cat_normalizer_.merged_variants_count_),
                    "numeric_imputer_model": cleaner.num_imputer_.strategy_used_,
                    "categorical_imputer_models": dict(cleaner.cat_imputer_.strategies_used_),
                    "aberrant_models": f"NearestNeighbors(n_neighbors={cleaner.aberrant_detector_.k_used_}, euclidean)",
                    "aberrant_action": self.aberrant_action,
                }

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
                    "clean_features": X_train_clean.shape[1],
                    "numeric_features": len(cleaner.numeric_cols_),
                    "categorical_features": len(cleaner.categorical_cols_),
                    "encoded_features": X_train.shape[1],
                    "dropped_role_cols": dropped_role_cols,
                    "dropped_const_cols": cleaner.dropped_const_cols_,
                    "missing_cells_imputed": missing_cells_before,
                    "missing_pct": round(missing_pct, 2),
                    "n_classes": len(le.classes_),
                    "classes": le.classes_.tolist(),
                    "class_distribution": final_class_counts,
                    "imbalance_ratio": imbalance_ratio,
                    "model_trace": model_trace,
                    "saved_paths": saved_paths,
                }

                datasets[dataset_key] = {
                    "X_train": X_train,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    "X_train_clean": X_train_clean,
                    "X_test_clean": X_test_clean,
                    "X_raw": X_pre_kept.reset_index(drop=True),
                    "y_raw": y,
                    "cleaner": cleaner,
                    "preprocessor": preprocessor,
                    "unfitted_preprocessor": unfitted_preprocessor,
                    "label_encoder": le,
                    "feature_names_raw": X_train_clean.columns.tolist(),
                    "feature_names_out": feature_names_out,
                    "inferred_target": target_col,
                    "classes": le.classes_.tolist(),
                    "shape_after_prep": (X_train.shape[0] + X_test.shape[0], X_train.shape[1]),
                    "metadata": metadata,
                }

                pbar.write(
                    f"[READY] {filename:<46} | Target: '{target_col:<12}' | "
                    f"Rows: {len(y_train):>3}tr/{len(y_test):>3}te (-{duplicates_removed:>2} NN-dups, "
                    f"-{aberrant_train_removed:>2} aberr) | "
                    f"Feats: {X_train_clean.shape[1]:>2}->{X_train.shape[1]:>2} | "
                    f"Miss: {missing_pct:>5.2f}% | NumImp: {cleaner.num_imputer_.strategy_used_}"
                )

            except Exception as exc:
                pbar.write(f"[FAILED] {filename}: {exc}")

        pbar.set_postfix_str("done")
        pbar.close()
        return datasets

    # -------------------------------------------------------------------------
    # REPORTING & SCHEMA EXPORT (Instance methods — zero @staticmethod / @classmethod)
    # -------------------------------------------------------------------------
    def build_summary_dataframe(self, datasets: dict) -> pd.DataFrame:
        rows = []
        for entry in datasets.values():
            m = entry["metadata"]
            trace = m["model_trace"]
            rows.append({
                "Dataset": m["dataset_key"],
                "Source File": m["source_file"],
                "Target": m["inferred_target"],
                "Raw Rows": m["raw_rows"],
                "Dups Removed (NN)": m["duplicates_removed"],
                "Cat Variants Merged": trace["merged_category_variants"],
                "Aberrant Train Removed": m["aberrant_train_removed"],
                "Aberrant Test Flagged": m["aberrant_test_flagged"],
                "Train Rows": m["final_train_rows"],
                "Test Rows": m["final_test_rows"],
                "Clean Feats": m["clean_features"],
                "Encoded Feats": m["encoded_features"],
                "Missing (%)": m["missing_pct"],
                "Num Imputer": trace["numeric_imputer_model"],
                "Classes": m["n_classes"],
                "IR (Maj:Min)": f"{m['imbalance_ratio']:.2f}:1",
                "Cleaned Copy": m["saved_paths"].get("combined_csv", ""),
            })
        return pd.DataFrame(rows)

    def export_summary_table(
        self,
        datasets: dict,
        csv_path: Optional[str] = None,
        markdown_path: Optional[str] = None,
        schema_markdown_path: Optional[str] = None,
    ) -> pd.DataFrame:
        summary_df = self.build_summary_dataframe(datasets)
        if csv_path:
            Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            summary_df.to_csv(csv_path, index=False)
        if markdown_path:
            Path(markdown_path).parent.mkdir(parents=True, exist_ok=True)
            headers = summary_df.columns.tolist()
            lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
            for _, row in summary_df.iterrows():
                lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
            Path(markdown_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        if schema_markdown_path:
            self.schematizer.export_markdown_schema(schema_markdown_path, datasets=datasets)
        return summary_df


# =============================================================================
# CLI ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    pipeline = UniversalDatasetPipeline(
        deduplicate=True,               # Stage 2.3: NearestNeighbors radius-graph deduplication
        duplicate_radius=1e-9,          # Exact duplicates (raise slightly e.g. 0.05 for near-duplicates)
        aberrant_action="drop",         # Stage 3.5: "drop" | "repair" (KNN cell mask + re-impute) | "flag"
        contamination=0.05,             # Expected anomaly proportion for NearestNeighbors detector
        save_cleaned_copies=True,       # Export cleaned CSVs + splits into ./cleaned_datasets/
    )

    pipeline.print_schema()

    all_datasets = pipeline.load_all()
    print(f"\nLoaded & cleaned {len(all_datasets)} dataset(s) from {pipeline.data_dir}")
    print(f"Cleaned dataset copies saved to: {pipeline.output_dir}")

    schema_path = pipeline.output_dir / "pipeline_schema.md"
    if all_datasets:
        report_path = pipeline.output_dir / "cleaning_report.csv"
        summary_df = pipeline.export_summary_table(
            all_datasets,
            csv_path=str(report_path),
            schema_markdown_path=str(schema_path),
        )
        print(f"Cleaning report written to : {report_path}")
        print(f"Pipeline schema written to : {schema_path}\n")
        print(summary_df.drop(columns=["Cleaned Copy"]).to_string(index=False))
    else:
        pipeline.schematizer.export_markdown_schema(schema_path)
        print(f"Pipeline schema written to : {schema_path}")
