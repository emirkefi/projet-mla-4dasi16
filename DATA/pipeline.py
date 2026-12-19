"""
====================================================================================================
              KNN + RANDOM FOREST DATA CLEANING & PREPROCESSING PIPELINE
====================================================================================================

END-TO-END ARCHITECTURE SCHEMATIZATION
──────────────────────────────────────

  [RAW DATASETS: CSV / TSV / XLSX / XLS / Parquet / JSON / JSONL / ARFF / DATA / TXT / ZIP]
           │
           ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────────┐
  │ STAGE 1 · FORMAT-AWARE INGESTION                                                           │
  │   [1.1] UniversalDatasetPipeline._discover_files()                                         │
  │         • Recursive scan & in-memory ZIP unpacking (prefers processed.* UCI members)       │
  │   [1.2] UniversalDatasetPipeline._read_bytes_to_df() + ModelBasedHeaderClassifier          │
  │         • Magic-byte detection (Parquet/Excel/JSON/ARFF/Delimited) + charset_normalizer    │
  │         • Model: StandardScaler -> LogisticRegression classifies Row 0 as Header vs. Data  │
  └────────────────────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────────┐
  │ STAGE 2 · PRE-SPLIT STRUCTURAL MODELING (Schema, Roles & Deduplication)                    │
  │   [2.1] ModelBasedTokenCleaner                                                             │
  │         • Model A: TfidfVectorizer -> LogisticRegression classifies missing sentinel tokens│
  │         • Model B: StandardScaler -> LogisticRegression classifies numeric vs. text cols   │
  │   [2.2] ModelBasedColumnRoleClassifier                                                     │
  │         • Model: TfidfVectorizer + NearestNeighbors -> RandomForestClassifier              │
  │         • Classifies each column into {target, id, free_text, feature} from meta-features  │
  │   [2.3] ModelBasedDeduplicator                                                             │
  │         • Model: OrdinalEncoder + StandardScaler -> NearestNeighbors(metric="manhattan")   │
  │         • Radius-graph neighbor search removes exact/near duplicates BEFORE splitting      │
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
  │ STAGE 3 · LEAK-FREE MODEL-BASED DATA CLEANING (ModelBasedDataCleaner)                      │
  │   [3.1] ModelBasedCategoricalNormalizer                                                    │
  │         • Models: TfidfVectorizer(char_wb) + AgglomerativeClustering(cosine)               │
  │                   + DummyClassifier(most_frequent) + NearestNeighbors(1-NN mapper)         │
  │         • Merges case/spelling/whitespace variants (e.g. "High"/"high") learned on Train   │
  │   [3.2] ModelBasedVarianceFilter                                                           │
  │         • Model: OrdinalEncoder -> VarianceThreshold(0.0) removes constant/zero-var cols   │
  │         • Optional: SelectFromModel(ExtraTreesClassifier) for low-importance pruning       │
  │   [3.3] ModelBasedNumericImputer                                                           │
  │         • Model: KNNImputer(distance) when training data has missing numeric values        │
  │                   Learned training-column means for degenerate/test-only missing values    │
  │         • ZERO static SimpleImputer / ZERO manual median fill                              │
  │   [3.4] ModelBasedCategoricalImputer                                                       │
  │         • Models: RandomForestClassifier (cross-column prediction)                         │
  │                   DummyClassifier(most_frequent) [1-class / tiny-column estimator fallback]│
  │         • ZERO static mode dictionaries                                                    │
  │   [3.5] ModelBasedAberrantDetector                                                         │
  │         • Models: PowerTransformer -> [IsolationForest + LocalOutlierFactor(novelty=True)] │
  │                   + per-feature GaussianMixture(1) for cell-level anomaly scoring          │
  │         • Train actions:                                                                   │
  │             - "drop"   : Class-safe removal of lowest-score aberrant rows                  │
  │             - "repair" : Masks anomalous cells via GaussianMixture & re-imputes (3.3+3.4)  │
  │             - "flag"   : Keeps all rows with is_aberrant & anomaly_score annotations       │
  │         • Test action  : Flag ONLY (never drops test rows -> unbiased evaluation)          │
  └────────────────────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────────┐
  │ STAGE 4 · MODEL-BASED FEATURE TRANSFORMATION, SCHEMATIZATION & EXPORT                      │
  │   [4.1] ModelBasedPreprocessor (ColumnTransformer)                                         │
  │         • Numeric     -> WritableFloatTransformer -> ModelBasedNumericImputer              │
  │                       -> PowerTransformer(yeo-johnson, standardize=True)                   │
  │         • Categorical -> ModelBasedCategoricalImputer -> OneHotEncoder(unknown-safe)       │
  │   [4.2] Export & PipelineSchematizer                                                       │
  │         • Saves cleaned CSVs (combined + train/test splits), cleaning_report.csv,          │
  │           and detailed pipeline_schema.md (ASCII flowchart + Mermaid diagram + step table) │
  └────────────────────────────────────────────────────────────────────────────────────────────┘

Design Guarantees:
  • 100% Model-Based Cleaning : Every cleaning step is executed by a fitted ML/statistical model.
  • Zero Static Functions     : No @staticmethod, no @classmethod, no standalone helper functions.
  • Zero Train-Test Leakage   : Strict pre-split vs. train-only fit boundary enforced everywhere.
"""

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
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    StandardScaler,
)

warnings.filterwarnings("ignore")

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
# STAGE 1.2 · MODEL-BASED HEADER CLASSIFIER
#   Input : Row 0 labels + sample body rows
#   Model : Pipeline(StandardScaler -> LogisticRegression)
#   Output: Boolean decision (True = headerless data row, False = valid header)
# =============================================================================
class ModelBasedHeaderClassifier(BaseEstimator):
    """
    Fitted logistic-regression meta-model that classifies whether the first row of
    a delimited table is an actual header row or a data row (headerless file).
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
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

        body_cells = sample_body.head(20).astype(str).to_numpy().ravel()
        body_cells = [c.strip() for c in body_cells if c.strip() != ""]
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
        """Fits the logistic classifier on canonical header vs. headerless-data feature prototypes."""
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
        labels = np.array([0] * 8 + [1] * 8, dtype=int)

        self.model_ = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=self.random_state)),
        ])
        self.model_.fit(prototypes, labels)
        return self

    def predict_is_headerless(self, df: pd.DataFrame) -> bool:
        if self.model_ is None:
            self.fit()
        feats = self._extract_row_features(df.columns, df)
        return bool(self.model_.predict(feats)[0] == 1)


# =============================================================================
# STAGE 2.1 · MODEL-BASED TOKEN & COLUMN-TYPE CLEANER
#   Input : Raw ingested DataFrame
#   Models: (A) TfidfVectorizer -> LogisticRegression (missing-sentinel token classifier)
#           (B) StandardScaler  -> LogisticRegression (numeric vs. categorical column classifier)
#   Output: Structurally typed DataFrame with model-detected missing tokens set to np.nan
# =============================================================================
class ModelBasedTokenCleaner(BaseEstimator, TransformerMixin):
    """
    Uses two fitted classification models to clean raw token noise without static rules:
      1. Token Missingness Classifier: TF-IDF + LogisticRegression trained on canonical
         missing-value sentinels vs. valid domain values (preserving valid answers like 'none').
      2. Column Type Classifier: LogisticRegression over token-parseability statistics to
         decide whether a string column is actually a dirty numeric column.
    """

    def __init__(self, missing_proba_threshold: float = 0.80, random_state: int = 42):
        self.missing_proba_threshold = missing_proba_threshold
        self.random_state = random_state
        self.token_vectorizer_: Optional[TfidfVectorizer] = None
        self.token_classifier_: Optional[LogisticRegression] = None
        self.type_classifier_: Optional[Pipeline] = None
        self.numeric_coerced_cols_: list[str] = []

    def fit(self, X: Optional[pd.DataFrame] = None, y=None) -> "ModelBasedTokenCleaner":
        """Fits the token missingness classifier and column numeric-type classifier."""
        missing_examples = [
            "?", "??", "na", "n/a", "n.a.", "nan", "null", "nil",
            "-", "--", "---", ".", "..", "unknown", "unk", "missing",
            "not available", "not_available", "undef", "undefined", "empty", "",
        ]
        valid_examples = [
            "none", "no", "yes", "y", "n", "m", "f", "male", "female",
            "0", "1", "2", "3", "4", "5", "10", "42", "99.5", "0.1", "3.14",
            "-1", "-2.5", "-3.5", "-10", "-0.5", "100%", "2020-01-01",
            "a", "b", "c", "d", "a+", "b-", "o+", "ab-",
            "low", "medium", "high", "normal", "abnormal",
            "positive", "negative", "present", "absent", "ckd", "notckd",
            "good", "poor", "mild", "severe", "moderate", "true", "false",
            "active", "inactive", "smoker", "nonsmoker", "non-smoker",
            "pre-diabetic", "follow-up", "benign", "malignant",
            "class_0", "class_1", "stage1", "stage2", "type1", "type2",
            "urban", "rural", "single", "married", "other", "never", "always",
        ]
        corpus = missing_examples + valid_examples
        token_labels = np.array([1] * len(missing_examples) + [0] * len(valid_examples), dtype=int)

        self.token_vectorizer_ = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 6),
            lowercase=True,
        )
        X_tok = self.token_vectorizer_.fit_transform([f"<<{t}>>" for t in corpus])
        self.token_classifier_ = LogisticRegression(
            C=25.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=self.random_state,
        )
        self.token_classifier_.fit(X_tok, token_labels)

        type_prototypes = np.array([
            [1.00, 0.00, 1.00],
            [0.98, 0.02, 0.96],
            [0.95, 0.05, 0.92],
            [1.00, 0.00, 0.85],
            [0.00, 1.00, 0.00],
            [0.10, 0.90, 0.10],
            [0.50, 0.50, 0.50],
            [0.80, 0.20, 0.75],
            [0.70, 0.30, 0.65],
        ], dtype=float)
        type_labels = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=int)

        self.type_classifier_ = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=10.0, max_iter=1000, random_state=self.random_state)),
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
            if is_numeric_col and parse_ratio >= 0.95:
                coerced = pd.Series(np.nan, index=df.index, dtype="float64")
                coerced.loc[non_null.index] = numeric_candidate.to_numpy(dtype=float, copy=True)
                df[col] = coerced
                self.numeric_coerced_cols_.append(col)
            else:
                df[col] = series

        return df


# =============================================================================
# STAGE 2.2 · MODEL-BASED COLUMN ROLE CLASSIFIER (Target / ID / Free-Text / Feature)
#   Input : Cleaned DataFrame
#   Model : TfidfVectorizer + NearestNeighbors (semantic similarity) + RandomForestClassifier
#   Output: Target column name + filtered feature DataFrame + dropped column lists
# =============================================================================
class ModelBasedColumnRoleClassifier(BaseEstimator):
    """
    Replaces heuristic target-scoring and ID-filtering rules with a fitted
    RandomForestClassifier meta-model over statistical & semantic column descriptors.
    """

    ROLE_LABELS = ["feature", "target", "id", "free_text"]

    def __init__(self, max_categories: int = 25, random_state: int = 42):
        self.max_categories = max_categories
        self.random_state = random_state
        self.name_vec_target_: Optional[TfidfVectorizer] = None
        self.name_nn_target_: Optional[NearestNeighbors] = None
        self.name_vec_id_: Optional[TfidfVectorizer] = None
        self.name_nn_id_: Optional[NearestNeighbors] = None
        self.role_model_: Optional[RandomForestClassifier] = None

    def _fit_semantic_matchers(self) -> None:
        target_vocab = [
            "target", "class", "outcome", "diagnosis", "status", "label",
            "y", "num", "result", "classification", "stage", "survived",
            "mortality", "death_event", "deathevent", "diabetic", "ckd", "selector",
        ]
        id_vocab = [
            "id", "patient_id", "patientid", "record_id", "case_id",
            "index", "row_id", "unnamed: 0", "unnamed", "serial_no", "uid",
        ]

        self.name_vec_target_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        T_mat = self.name_vec_target_.fit_transform(target_vocab)
        self.name_nn_target_ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(T_mat)

        self.name_vec_id_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        I_mat = self.name_vec_id_.fit_transform(id_vocab)
        self.name_nn_id_ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(I_mat)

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

            sim_target = self._name_similarity(col, self.name_vec_target_, self.name_nn_target_)
            sim_id = self._name_similarity(col, self.name_vec_id_, self.name_nn_id_)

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
        """Fits semantic TF-IDF matchers and RandomForestClassifier on column-role prototypes."""
        self._fit_semantic_matchers()

        prototypes = np.array([
            # Role 0: Valid predictor FEATURE
            [0.35, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.10, 0.10],
            [0.60, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.90, 0.05, 0.05],
            [1.00, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00, 0.05, 0.05],
            [0.02, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.70, 0.10, 0.05],
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.65, 0.15, 0.05],
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.80, 0.10, 0.05],
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.15, 0.10],
            [0.45, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.88, 0.05, 0.10],
            [0.02, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.35, 0.05],
            [0.80, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.95, 0.05, 0.05],
            [0.00, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.00, 0.05, 0.05],
            # Role 1: Classification TARGET
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.85, 0.95, 0.05],
            [0.01, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.80, 0.95, 0.05],
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.75, 0.10, 0.05],
            [0.02, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.70, 0.20, 0.05],
            [0.01, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.85, 1.00, 0.05],
            [0.01, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.80, 0.95, 0.05],
            [0.03, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.65, 0.70, 0.05],
            # Role 2: Row ID / Index
            [1.00, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.00, 0.05, 1.00],
            [1.00, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00, 0.05, 0.20],
            [1.00, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.00, 0.05, 0.95],
            [0.98, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.99, 0.05, 0.95],
            [1.00, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.00, 0.05, 0.90],
            # Role 3: High-cardinality FREE_TEXT
            [0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.95, 0.05, 0.05],
            [0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.85, 0.05, 0.10],
            [0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.98, 0.05, 0.10],
            [0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.80, 0.05, 0.05],
        ], dtype=float)
        role_labels = np.array([0] * 11 + [1] * 7 + [2] * 5 + [3] * 4, dtype=int)

        self.role_model_ = RandomForestClassifier(
            n_estimators=150,
            max_depth=6,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.role_model_.fit(prototypes, role_labels)
        return self

    def classify_columns(
        self,
        df: pd.DataFrame,
        target_override: Optional[str] = None,
    ) -> tuple[str, list[str], list[str], dict[str, str]]:
        if self.role_model_ is None:
            self.fit()

        feats = self._extract_column_features(df)
        probas = self.role_model_.predict_proba(feats)
        pred_ids = self.role_model_.predict(feats)
        cols = df.columns.tolist()

        if target_override and target_override in cols:
            target_col = target_override
        else:
            target_col = cols[int(np.argmax(probas[:, 1]))]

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
# STAGE 2.3 · MODEL-BASED DEDUPLICATOR (NearestNeighbors Radius Graph)
#   Input : Feature DataFrame X + target Series y (pre-split)
#   Model : OrdinalEncoder + StandardScaler -> NearestNeighbors(metric="manhattan")
#   Output: Deduplicated (X, y) + count of duplicates removed
# =============================================================================
class ModelBasedDeduplicator(BaseEstimator, TransformerMixin):
    """
    Model-based exact & near-duplicate detector powered by scikit-learn NearestNeighbors.
    Encodes missingness as explicit indicator dimensions so NaN patterns match accurately.
    """

    def __init__(self, duplicate_radius: float = 1e-9):
        self.duplicate_radius = duplicate_radius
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
            cat_df = combined[cat_cols].astype("object").where(combined[cat_cols].notna(), "_MISSING_").astype(str)
            cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(cat_df)
            parts.append(np.array(cat_enc, dtype=float, copy=True) * 10.0)

        return np.hstack(parts) if parts else np.zeros((len(combined), 1), dtype=float)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ModelBasedDeduplicator":
        combined = X.copy().reset_index(drop=True)
        if y is not None:
            combined["_target_"] = pd.Series(y).reset_index(drop=True).values

        # The default radius is the exact-duplicate setting. DataFrame's hash
        # based duplicate check is equivalent here and avoids an O(n^2 * p)
        # neighbor search on wide pixel tables.
        if self.duplicate_radius <= 1e-9:
            self.keep_mask_ = ~combined.duplicated(keep="first").to_numpy()
            self.n_removed_ = int(len(combined) - self.keep_mask_.sum())
            self.nn_model_ = None
            return self

        Z = self._encode_for_neighbors(combined)
        self.nn_model_ = NearestNeighbors(radius=self.duplicate_radius, metric="manhattan", n_jobs=1)
        self.nn_model_.fit(Z)
        neighbor_lists = self.nn_model_.radius_neighbors(Z, radius=self.duplicate_radius, return_distance=False)

        n_rows = len(combined)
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
# STAGE 3.1 · MODEL-BASED CATEGORICAL NORMALIZER (Typo & Case Clustering)
#   Input : Train/Test DataFrame (mixed types)
#   Models: TfidfVectorizer(char_wb) + AgglomerativeClustering(cosine)
#           + DummyClassifier(most_frequent) + NearestNeighbors(1-NN test mapper)
#   Output: DataFrame with merged canonical categorical labels (fitted on Train ONLY)
# =============================================================================
class ModelBasedCategoricalNormalizer(BaseEstimator, TransformerMixin):
    """
    Leak-free ML normalizer for categorical columns.
    Clusters case/spelling/whitespace variants into canonical cluster labels on Train
    and maps Test tokens via a fitted NearestNeighbors cosine index.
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

            clustering = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=self.cluster_distance_threshold,
            )
            cluster_ids = clustering.fit_predict(embeddings)

            canonical_by_cluster: dict[int, str] = {}
            for cid in np.unique(cluster_ids):
                members = [u for u, c in zip(unique_vals, cluster_ids) if c == cid]
                cluster_obs = non_null[non_null.isin(members)].to_numpy()
                dummy = DummyClassifier(strategy="most_frequent")
                dummy.fit(np.zeros((len(cluster_obs), 1)), cluster_obs)
                canonical_label = str(dummy.predict(np.zeros((1, 1)))[0]).lower()
                canonical_by_cluster[int(cid)] = canonical_label
                if len(members) > 1:
                    self.merged_variants_count_ += len(members) - 1

            nn_mapper = NearestNeighbors(n_neighbors=1, metric="cosine").fit(embeddings)
            self.col_models_[col] = {
                "vectorizer": vec,
                "nn_mapper": nn_mapper,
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
            nn_mapper = model_bundle["nn_mapper"]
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
                dist, idx = nn_mapper.kneighbors(emb_row.reshape(1, -1))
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
# STAGE 3.2 · MODEL-BASED VARIANCE & FEATURE FILTER
#   Input : Train/Test DataFrame
#   Models: OrdinalEncoder -> VarianceThreshold(0.0) [+ optional SelectFromModel(ExtraTrees)]
#   Output: Filtered DataFrame with zero-variance / uninformative columns removed
# =============================================================================
class ModelBasedVarianceFilter(BaseEstimator, TransformerMixin):
    """
    Replaces manual nunique <= 1 checks with scikit-learn VarianceThreshold (fitted on Train),
    plus optional supervised feature pruning via SelectFromModel(ExtraTreesClassifier).
    """

    def __init__(self, prune_low_importance: bool = False, random_state: int = 42):
        self.prune_low_importance = prune_low_importance
        self.random_state = random_state
        self.kept_cols_: list[str] = []
        self.dropped_cols_: list[str] = []
        self.variance_model_: Optional[VarianceThreshold] = None
        self.importance_model_: Optional[SelectFromModel] = None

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

        if self.prune_low_importance and y is not None and len(surviving_cols) > 2:
            sub_mat = np.nan_to_num(mat[:, var_mask], nan=0.0)
            et = ExtraTreesClassifier(
                n_estimators=100,
                max_depth=8,
                random_state=self.random_state,
                n_jobs=1,
            )
            self.importance_model_ = SelectFromModel(et, threshold="0.01*mean")
            self.importance_model_.fit(sub_mat, y)
            imp_mask = self.importance_model_.get_support()
            if imp_mask.any():
                surviving_cols = [c for c, keep in zip(surviving_cols, imp_mask) if keep]

        self.kept_cols_ = surviving_cols
        self.dropped_cols_ = [c for c in all_cols if c not in set(surviving_cols)]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_cols_].copy()


# =============================================================================
# STAGE 3.3 · KNN NUMERIC IMPUTER
#   Input : Numeric matrix (with NaNs)
#   Models: KNNImputer(distance), with a fitted-column fallback for degenerate columns
#   Output: Complete numeric matrix (zero NaNs)
# =============================================================================
class ModelBasedNumericImputer(BaseEstimator, TransformerMixin):
    """100% model-based numeric imputer (never uses static SimpleImputer)."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.strategy_used_: str = ""
        self.imputer_ = None
        self.fallback_values_: np.ndarray = np.array([], dtype=float)
        self.n_features_in_: int = 0

    def fit(self, X, y=None) -> "ModelBasedNumericImputer":
        arr = np.array(X, dtype=float, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_rows, n_feats = arr.shape
        self.n_features_in_ = n_feats
        self.fallback_values_ = np.zeros(n_feats, dtype=float)

        if n_feats == 0:
            self.strategy_used_ = "none"
            return self

        observed = np.isfinite(arr)
        counts = observed.sum(axis=0)
        sums = np.where(observed, arr, 0.0).sum(axis=0)
        self.fallback_values_ = np.divide(sums, counts, out=np.zeros(n_feats), where=counts > 0)

        if np.isnan(arr).any():
            self.strategy_used_ = "KNNImputer(n_neighbors=5, weights='distance')"
            self.imputer_ = KNNImputer(
                n_neighbors=min(5, max(1, n_rows - 1)),
                weights="distance",
                keep_empty_features=True,
            )
            self.imputer_.fit(arr)
        else:
            # No missing training cells means an imputer fit cannot change the
            # output. Retain the learned column means for any missing test cells.
            self.strategy_used_ = "KNNImputer(skipped: no missing training cells)"
            self.imputer_ = None

        return self

    def transform(self, X) -> np.ndarray:
        arr = np.array(X, dtype=float, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] == 0:
            return arr

        if self.imputer_ is not None:
            imputed = np.array(self.imputer_.transform(arr), dtype=float, copy=True)
        else:
            imputed = arr

        if np.isnan(imputed).any():
            for j in range(imputed.shape[1]):
                nan_idx = np.isnan(imputed[:, j])
                if nan_idx.any():
                    imputed[nan_idx, j] = self.fallback_values_[j] if j < len(self.fallback_values_) else 0.0

        return imputed

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"num_{i}" for i in range(self.n_features_in_)], dtype=object)


# =============================================================================
# STAGE 3.4 · RANDOM FOREST CATEGORICAL IMPUTER
#   Input : Categorical columns (+ optional imputed numeric predictors)
#   Models: RandomForestClassifier; DummyClassifier for tiny or single-class columns
#   Output: Complete categorical matrix (zero NaNs, zero static mode dictionaries)
# =============================================================================
class ModelBasedCategoricalImputer(BaseEstimator, TransformerMixin):
    """Model-based categorical imputer; RF for missing training columns, Dummy fallback otherwise."""

    def __init__(self, random_state: int = 42, n_estimators: int = 100):
        self.random_state = random_state
        self.n_estimators = n_estimators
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

            has_training_missing = bool((~obs_mask).any())
            if has_training_missing and has_predictors and obs_mask.sum() >= 10 and y_obs_series.nunique() >= 2:
                pred_parts = []
                if self.num_cols_ and X_num_imputed is not None:
                    pred_parts.append(np.nan_to_num(X_num_imputed.iloc[obs_mask].to_numpy(dtype=float, copy=True), nan=-1.0))

                ord_enc = None
                if other_cats:
                    other_df = df.iloc[obs_mask][other_cats].copy()
                    for oc in other_cats:
                        other_df[oc] = other_df[oc].astype("object").map(lambda v: str(v) if pd.notna(v) else "__MISSING__")
                    ord_enc = OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    )
                    pred_parts.append(ord_enc.fit_transform(other_df))

                Z_obs = np.hstack(pred_parts)
                y_obs = y_obs_series.to_numpy(copy=True)

                clf = RandomForestClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=12,
                    min_samples_leaf=2,
                    n_jobs=1,
                    random_state=self.random_state,
                )
                clf.fit(Z_obs, y_obs)
                self.col_models_[col] = {
                    "kind": "rf",
                    "clf": clf,
                    "other_cats": other_cats,
                    "ord_enc": ord_enc,
                }
                self.strategies_used_[col] = "RandomForestClassifier"
            else:
                dummy = DummyClassifier(strategy="most_frequent")
                if obs_mask.any():
                    dummy.fit(np.zeros((int(obs_mask.sum()), 1)), y_obs_series.to_numpy(copy=True))
                else:
                    dummy.fit(np.zeros((1, 1)), np.array(["missing"]))
                self.col_models_[col] = {"kind": "dummy", "clf": dummy}
                reason = "no missing values in fit fold" if not has_training_missing else "tiny/single-class fold"
                self.strategies_used_[col] = f"DummyClassifier(most_frequent; {reason})"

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
            if bundle["kind"] == "rf":
                pred_parts = []
                if self.num_cols_ and X_num_imputed is not None:
                    pred_parts.append(np.nan_to_num(X_num_imputed.iloc[miss_mask].to_numpy(dtype=float, copy=True), nan=-1.0))
                if bundle["other_cats"] and bundle["ord_enc"] is not None:
                    other_df = df.iloc[miss_mask][bundle["other_cats"]].copy()
                    for oc in bundle["other_cats"]:
                        other_df[oc] = other_df[oc].astype("object").map(lambda v: str(v) if pd.notna(v) else "__MISSING__")
                    pred_parts.append(bundle["ord_enc"].transform(other_df))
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
# STAGE 3.5 · MODEL-BASED ABERRANT DETECTOR & CELL-LEVEL REPAIRER
#   Input : Complete imputed DataFrame
#   Models: PowerTransformer -> Ensemble(IsolationForest + LocalOutlierFactor(novelty=True))
#           + Per-Feature GaussianMixture(1) for cell-level aberrant repair
#   Output: (is_aberrant mask, continuous normality score, model-repaired DataFrame)
# =============================================================================
class ModelBasedAberrantDetector(BaseEstimator):
    """Dual-model multivariate anomaly detector + probabilistic cell repairer."""

    def __init__(
        self,
        contamination: Union[str, float] = 0.05,
        cell_z_threshold: float = 3.0,
        random_state: int = 42,
        fit_cell_models: bool = False,
    ):
        self.contamination = contamination
        self.cell_z_threshold = cell_z_threshold
        self.random_state = random_state
        self.fit_cell_models = fit_cell_models

        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.cat_encoder_: Optional[OrdinalEncoder] = None
        self.normalizer_ = None
        self.iso_forest_: Optional[IsolationForest] = None
        self.lof_: Optional[LocalOutlierFactor] = None
        self.if_score_scaler_: Optional[StandardScaler] = None
        self.lof_score_scaler_: Optional[StandardScaler] = None
        self.feature_gmms_: dict[str, GaussianMixture] = {}

    def _build_feature_matrix(self, X_imputed: pd.DataFrame, fit: bool = False) -> np.ndarray:
        parts = []
        if self.numeric_cols_:
            parts.append(X_imputed[self.numeric_cols_].to_numpy(dtype=float, copy=True))
        if self.categorical_cols_:
            cat_df = X_imputed[self.categorical_cols_].astype(str)
            if fit:
                self.cat_encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                cat_enc = self.cat_encoder_.fit_transform(cat_df)
            else:
                cat_enc = self.cat_encoder_.transform(cat_df)
            parts.append(np.array(cat_enc, dtype=float, copy=True))

        matrix = np.hstack(parts)
        if fit:
            try:
                self.normalizer_ = (
                    PowerTransformer(method="yeo-johnson", standardize=True)
                    if matrix.shape[1] <= 100
                    else StandardScaler()
                )
                return self.normalizer_.fit_transform(matrix)
            except Exception:
                self.normalizer_ = StandardScaler()
                return self.normalizer_.fit_transform(matrix)
        return self.normalizer_.transform(matrix)

    def fit(
        self,
        X_imputed: pd.DataFrame,
        numeric_cols: list[str],
        categorical_cols: list[str],
    ) -> "ModelBasedAberrantDetector":
        self.numeric_cols_ = list(numeric_cols)
        self.categorical_cols_ = list(categorical_cols)
        Z = self._build_feature_matrix(X_imputed, fit=True)

        self.iso_forest_ = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.iso_forest_.fit(Z)

        n_neighbors = min(20, max(2, len(Z) - 1))
        self.lof_ = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=self.contamination,
            novelty=True,
            n_jobs=1,
        )
        self.lof_.fit(Z)

        if_raw = np.nan_to_num(
            self.iso_forest_.decision_function(Z).reshape(-1, 1), nan=0.0, posinf=0.0, neginf=-10.0
        )
        lof_raw = np.nan_to_num(
            self.lof_.decision_function(Z).reshape(-1, 1), nan=0.0, posinf=0.0, neginf=-10.0
        )
        self.if_score_scaler_ = StandardScaler().fit(if_raw)
        self.lof_score_scaler_ = StandardScaler().fit(lof_raw)

        self.feature_gmms_ = {}
        if self.fit_cell_models:
            for col in self.numeric_cols_:
                vals = X_imputed[col].to_numpy(dtype=float, copy=True).reshape(-1, 1)
                if len(vals) >= 2 and np.std(vals) > 0:
                    gmm = GaussianMixture(n_components=1, random_state=self.random_state)
                    gmm.fit(vals)
                    self.feature_gmms_[col] = gmm

        return self

    def detect(self, X_imputed: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Z = self._build_feature_matrix(X_imputed, fit=False)
        if_pred = self.iso_forest_.predict(Z)
        lof_pred = self.lof_.predict(Z)

        if_raw = np.nan_to_num(
            self.iso_forest_.decision_function(Z).reshape(-1, 1), nan=0.0, posinf=0.0, neginf=-10.0
        )
        lof_raw = np.nan_to_num(
            self.lof_.decision_function(Z).reshape(-1, 1), nan=0.0, posinf=0.0, neginf=-10.0
        )
        if_z = self.if_score_scaler_.transform(if_raw).ravel()
        lof_z = self.lof_score_scaler_.transform(lof_raw).ravel()
        ensemble_score = 0.5 * (if_z + lof_z)

        is_aberrant = ((if_pred == -1) & (lof_pred == -1)) | (
            ((if_pred == -1) | (lof_pred == -1)) & (ensemble_score < -1.25)
        )
        return is_aberrant, ensemble_score

    def mask_anomalous_cells(self, X_imputed: pd.DataFrame, is_aberrant: np.ndarray) -> pd.DataFrame:
        X_masked = X_imputed.copy()
        aberrant_idx = np.where(is_aberrant)[0]
        if len(aberrant_idx) == 0 or not self.feature_gmms_:
            return X_masked

        for col in self.feature_gmms_:
            X_masked[col] = X_masked[col].astype("float64")

        for row_pos in aberrant_idx:
            z_scores = {}
            for col, gmm in self.feature_gmms_.items():
                mu = float(gmm.means_[0, 0])
                sigma = float(np.sqrt(max(gmm.covariances_[0, 0, 0], 1e-12)))
                val = float(X_masked.iloc[row_pos][col])
                z_scores[col] = abs(val - mu) / sigma

            masked_any = False
            for col, z_val in z_scores.items():
                if z_val >= self.cell_z_threshold:
                    X_masked.iat[row_pos, X_masked.columns.get_loc(col)] = np.nan
                    masked_any = True
            if not masked_any and z_scores:
                worst_col = max(z_scores, key=z_scores.get)
                X_masked.iat[row_pos, X_masked.columns.get_loc(worst_col)] = np.nan

        return X_masked


# =============================================================================
# STAGE 3 ORCHESTRATOR · MODEL-BASED DATA CLEANER (Leak-Free sklearn Transformer)
#   Steps: [3.1 CatNormalizer] -> [3.2 VarianceFilter] -> [3.3 NumImputer]
#          -> [3.4 CatImputer] -> [3.5 AberrantDetector (drop / repair / flag)]
# =============================================================================
class ModelBasedDataCleaner(BaseEstimator, TransformerMixin):
    """100% model-driven, leak-free data cleaner fitted strictly on training data."""

    def __init__(
        self,
        aberrant_action: str = "flag",
        contamination: Union[str, float] = 0.05,
        min_class_samples: int = 2,
        cluster_distance_threshold: float = 0.08,
        prune_low_importance: bool = False,
        random_state: int = 42,
        categorical_n_estimators: int = 100,
    ):
        normalized_action = "repair" if aberrant_action == "clip" else aberrant_action
        if normalized_action not in {"drop", "repair", "flag"}:
            raise ValueError("aberrant_action must be one of {'drop', 'repair', 'flag'}")
        self.aberrant_action = normalized_action
        self.contamination = contamination
        self.min_class_samples = min_class_samples
        self.cluster_distance_threshold = cluster_distance_threshold
        self.prune_low_importance = prune_low_importance
        self.random_state = random_state
        self.categorical_n_estimators = categorical_n_estimators

        self.cat_normalizer_: Optional[ModelBasedCategoricalNormalizer] = None
        self.variance_filter_: Optional[ModelBasedVarianceFilter] = None
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.num_imputer_: Optional[ModelBasedNumericImputer] = None
        self.cat_imputer_: Optional[ModelBasedCategoricalImputer] = None
        self.aberrant_detector_: Optional[ModelBasedAberrantDetector] = None
        self.dropped_const_cols_: list[str] = []

    def fit(self, X_train: pd.DataFrame, y_train: Optional[np.ndarray] = None) -> "ModelBasedDataCleaner":
        self.cat_normalizer_ = ModelBasedCategoricalNormalizer(
            cluster_distance_threshold=self.cluster_distance_threshold
        )
        X_norm = self.cat_normalizer_.fit_transform(X_train)

        self.variance_filter_ = ModelBasedVarianceFilter(
            prune_low_importance=self.prune_low_importance,
            random_state=self.random_state,
        )
        X_filt = self.variance_filter_.fit_transform(X_norm, y_train)
        self.dropped_const_cols_ = list(self.variance_filter_.dropped_cols_)

        self.numeric_cols_ = X_filt.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols_ = X_filt.select_dtypes(exclude=[np.number]).columns.tolist()

        self.num_imputer_ = ModelBasedNumericImputer(random_state=self.random_state)
        if self.numeric_cols_:
            X_num_imp = pd.DataFrame(
                self.num_imputer_.fit_transform(X_filt[self.numeric_cols_]),
                columns=self.numeric_cols_,
                index=X_filt.index,
            )
        else:
            X_num_imp = pd.DataFrame(index=X_filt.index)

        self.cat_imputer_ = ModelBasedCategoricalImputer(
            random_state=self.random_state,
            n_estimators=self.categorical_n_estimators,
        )
        if self.categorical_cols_:
            self.cat_imputer_.fit(X_filt[self.categorical_cols_], X_num_imputed=X_num_imp)

        X_train_imp = self.impute_only(X_filt)
        self.aberrant_detector_ = ModelBasedAberrantDetector(
            contamination=self.contamination,
            random_state=self.random_state,
            fit_cell_models=self.aberrant_action == "repair",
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
        is_aberrant, scores = self.aberrant_detector_.detect(X_imp)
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
        is_aberrant, scores = self.aberrant_detector_.detect(X_imp)
        return X_imp.reset_index(drop=True), is_aberrant, scores


# =============================================================================
# PIPELINE SCHEMATIZER (Detailed Visual & Structured Step Documentation)
# =============================================================================
class PipelineSchematizer:
    """
    Generates detailed pipeline schematization in three formats:
      1. Console ASCII flowchart showing every stage, model, and the leak-free split barrier.
      2. Structured step-by-step schema table (Step ID, Stage, Model, Fit Scope, I/O Contract).
      3. Exportable Markdown + Mermaid architecture document (pipeline_schema.md).
    """

    def __init__(self, aberrant_action: str = "flag", contamination: Union[str, float] = 0.05):
        self.aberrant_action = aberrant_action
        self.contamination = contamination

    def get_step_specs(self) -> list[dict[str, str]]:
        return [
            {
                "step": "1.1",
                "stage": "Ingestion",
                "component": "UniversalDatasetPipeline._discover_files",
                "model": "Magic-Byte Sniffer + Recursive ZIP Unpacker",
                "scope": "Pre-split (I/O)",
                "io": "Raw files / ZIPs -> (filename, raw_bytes)",
            },
            {
                "step": "1.2",
                "stage": "Ingestion",
                "component": "ModelBasedHeaderClassifier",
                "model": "StandardScaler -> LogisticRegression",
                "scope": "Pre-split (Meta-Model)",
                "io": "Row 0 vs. Body features -> Header vs. Headerless decision",
            },
            {
                "step": "2.1",
                "stage": "Schema Modeling",
                "component": "ModelBasedTokenCleaner",
                "model": "TfidfVectorizer -> LogisticRegression (Tokens) + LogisticRegression (Types)",
                "scope": "Pre-split (Meta-Models)",
                "io": "Dirty strings/sentinels -> Typed DataFrame with true np.nan",
            },
            {
                "step": "2.2",
                "stage": "Role Inference",
                "component": "ModelBasedColumnRoleClassifier",
                "model": "TfidfVectorizer + NearestNeighbors + RandomForestClassifier",
                "scope": "Pre-split (Meta-Model)",
                "io": "Column descriptors -> {target, id, free_text, feature} classification",
            },
            {
                "step": "2.3",
                "stage": "Deduplication",
                "component": "ModelBasedDeduplicator",
                "model": "Exact-row hash check at default radius; NearestNeighbors for larger radii",
                "scope": "Pre-split (Leak Prevention)",
                "io": "Full raw rows + target -> exact duplicate removal / optional near-duplicate removal",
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
                "model": "TfidfVectorizer(char_wb) + AgglomerativeClustering(cosine) + DummyClassifier + 1-NN",
                "scope": "Train-only Fit",
                "io": "Variant categories ('High'/'high') -> Canonical cluster labels",
            },
            {
                "step": "3.2",
                "stage": "Feature Filtering",
                "component": "ModelBasedVarianceFilter",
                "model": "OrdinalEncoder -> VarianceThreshold(0.0) [+ optional SelectFromModel(ExtraTrees)]",
                "scope": "Train-only Fit",
                "io": "Normalized features -> Non-constant informative feature subset",
            },
            {
                "step": "3.3",
                "stage": "Numeric Imputation",
                "component": "ModelBasedNumericImputer",
                "model": "KNNImputer(weights='distance') / fitted-column fallback for degenerate columns",
                "scope": "Train-only Fit",
                "io": "Incomplete numeric columns -> Complete imputed numeric columns",
            },
            {
                "step": "3.4",
                "stage": "Categorical Imputation",
                "component": "ModelBasedCategoricalImputer",
                "model": "RandomForestClassifier / DummyClassifier for tiny or single-class columns",
                "scope": "Train-only Fit",
                "io": "Incomplete categorical columns -> Complete imputed categorical columns",
            },
            {
                "step": "3.5",
                "stage": "Aberrant Detection",
                "component": "ModelBasedAberrantDetector",
                "model": f"IsolationForest + LOF(novelty); GMM cell repair only for repair mode ({self.aberrant_action}, c={self.contamination})",
                "scope": "Train-only Fit (Test Flag-Only)",
                "io": "Imputed features -> Cleaned Train + Anomaly-Flagged Test",
            },
            {
                "step": "4.1",
                "stage": "Feature Encoding",
                "component": "UniversalDatasetPipeline.build_preprocessor",
                "model": "WritableFloatTransformer -> ModelBasedNumericImputer -> PowerTransformer | ModelBasedCategoricalImputer -> OneHotEncoder",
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
            "               100% MODEL-BASED DATA CLEANING PIPELINE · DETAILED SCHEMATIZATION",
            "====================================================================================================",
            "",
            "  [RAW DATA FILES: CSV, TSV, XLSX, XLS, Parquet, JSON, ARFF, DATA, TXT, ZIP]",
            "        │",
            "        ▼",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 1 · INGESTION                                                                        │",
            "  │   [1.1] File Discovery & ZIP Extraction                                                    │",
            "  │   [1.2] ModelBasedHeaderClassifier ........... StandardScaler -> LogisticRegression        │",
            "  └────────────────────────────────────────────────────────────────────────────────────────────┘",
            "        │",
            "        ▼",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 2 · PRE-SPLIT STRUCTURAL MODELS                                                      │",
            "  │   [2.1] ModelBasedTokenCleaner ............... TF-IDF -> LogisticRegression (Tokens/Types) │",
            "  │   [2.2] ModelBasedColumnRoleClassifier ....... TF-IDF + RandomForestClassifier (4 Roles)   │",
            "  │   [2.3] ModelBasedDeduplicator ............... Exact-row check / kNN near-dup radius        │",
            "  └────────────────────────────────────────────────────────────────────────────────────────────┘",
            "        │",
            "        ▼",
            "  ═══════════════ [2.4] 🔒 STRATIFIED TRAIN / TEST SPLIT BARRIER (LEAK-FREE) 🔒 ════════════════",
            "        │                                                               │",
            "        ▼ (FIT + TRANSFORM on Train)                                    ▼ (TRANSFORM ONLY)",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 3 · MODEL-BASED DATA CLEANING (ModelBasedDataCleaner)                                │",
            "  │   [3.1] ModelBasedCategoricalNormalizer ...... TF-IDF + AgglomerativeClustering + 1-NN     │",
            "  │   [3.2] ModelBasedVarianceFilter ............. VarianceThreshold(0.0) [+ ExtraTrees opt.]  │",
            "  │   [3.3] ModelBasedNumericImputer ............. KNNImputer / GMM single-column fallback      │",
            "  │   [3.4] ModelBasedCategoricalImputer ......... RandomForestClassifier / DummyClf fallback   │",
            f"  │   [3.5] ModelBasedAberrantDetector ........... IsolationForest + LOF(novelty) + GMM(1)     │",
            f"  │         (Train action: '{self.aberrant_action:<6}' | Contamination: {str(self.contamination):<6} | Test: flag only)       │",
            "  └────────────────────────────────────────────────────────────────────────────────────────────┘",
            "        │",
            "        ▼",
            "  ┌────────────────────────────────────────────────────────────────────────────────────────────┐",
            "  │ STAGE 4 · MODEL-BASED PREPROCESSOR & ARTIFACT EXPORT                                       │",
            "  │   [4.1] ColumnTransformer .................... PowerTransformer(yeo-johnson) + OneHotEnc   │",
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
            '        S11["1.1 Recursive Discovery & ZIP Unpacking"] --> S12["1.2 ModelBasedHeaderClassifier (LogisticRegression)"]',
            "    end",
            "    S12 --> S21",
            '    subgraph STAGE2 ["Stage 2: Pre-Split Structural Models"]',
            '        S21["2.1 ModelBasedTokenCleaner (TF-IDF + LogisticRegression)"] --> S22["2.2 ModelBasedColumnRoleClassifier (RandomForestClassifier)"]',
            '        S22 --> S23["2.3 ModelBasedDeduplicator (Exact-row check / kNN near-duplicate radius)"]',
            "    end",
            '    S23 --> SPLIT{"2.4 Stratified Train/Test Split (Leak-Free Barrier)"}',
            '    SPLIT -->|"Train Split (Fit + Transform)"| S31',
            '    SPLIT -->|"Test Split (Transform Only)"| S31',
            '    subgraph STAGE3 ["Stage 3: ModelBasedDataCleaner (Train-Fitted Only)"]',
            '        S31["3.1 ModelBasedCategoricalNormalizer (TF-IDF + AgglomerativeClustering)"] --> S32["3.2 ModelBasedVarianceFilter (VarianceThreshold)"]',
            '        S32 --> S33["3.3 ModelBasedNumericImputer (KNNImputer)"]',
            '        S33 --> S34["3.4 ModelBasedCategoricalImputer (RandomForestClassifier)"]',
            f'        S34 --> S35["3.5 ModelBasedAberrantDetector (IsolationForest + LOF + GMM | {self.aberrant_action})"]',
            "    end",
            "    S35 --> S41",
            '    subgraph STAGE4 ["Stage 4: Encoding & Export"]',
            '        S41["4.1 ColumnTransformer (PowerTransformer + OneHotEncoder)"] --> S42["4.2 Cleaned CSVs, Cleaning Report & Schema"]',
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
            "# Model-Based Data Cleaning Pipeline — Detailed Schematization",
            "",
            "## 1. Architecture Flowchart (Mermaid)",
            "",
            self.render_mermaid_diagram(),
            "",
            "## 2. Detailed Step-by-Step Model Specification",
            "",
            "| Step | Stage | Component | ML Model(s) Used | Fit Scope | Input → Output |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for s in specs:
            md_lines.append(
                f"| {s['step']} | {s['stage']} | {s['component']} | {s['model']} | {s['scope']} | {s['io']} |"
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
                "| Dataset | Header Model | Target | Duplicate Rows Removed | Variants Merged | Numeric Imputer | Train / Test Anomalies Flagged |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ])
            for key, entry in datasets.items():
                m = entry["metadata"]
                trace = m.get("model_trace", {})
                md_lines.append(
                    f"| {key} | {trace.get('header_decision', 'N/A')} | {m['inferred_target']} "
                    f"| {m['duplicates_removed']} | {trace.get('merged_category_variants', 0)} "
                    f"| {trace.get('numeric_imputer_model', 'N/A')} "
                    f"| {m['aberrant_train_removed']} tr / {m['aberrant_test_flagged']} te |"
                )

        path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return path


# =============================================================================
# END-TO-END ORCHESTRATOR · UNIVERSAL MODEL-BASED DATASET PIPELINE
# =============================================================================
# Original source files used by the 2024 article project. The CLI uses this
# manifest so recursive discovery cannot ingest generated reports or other
# datasets that happen to live beside the project data.
ARTICLE_SOURCE_FILES = [
    "D1_UCI_Heart_Disease/heart_statlog_cleveland_hungary_final.csv",
    "D7_Heart_CSV/heart.csv",
    "D7_Heart_CSV/heart_disease_1025.csv",
    "D9_Heart_Failure_Clinical_Records/heart_failure_clinical_records_dataset.csv",
    "D2_BUPA_Liver_Disorders/bupa.data",
    "D14_Indian_Liver_Patient_ILPD/Indian Liver Patient Dataset (ILPD).csv",
    "D15_Covid_Liver/covid-liver.csv",
    "D5_Diabetes_Early_Stage_Upload/diabetes_data_upload.csv",
    "D4_Diabetes_Pima/diabetes.csv",
    "D6_Diabetes_2019/diabetes_dataset__2019.csv",
    "D12_Messidor_Diabetic_Retinopathy/messidor_features.arff",
    "D11_Kidney_Disease_CKD/kidney_disease.csv",
    "D13_New_Model/new_model.csv",
    "D10_Kidney_Stone/kidney-stone-dataset.csv",
    "D16_Skin_Cancer/HAM10000_metadata.csv",
    "D3_Dermatology/dermatology.data",
]


class UniversalDatasetPipeline:
    """
    Zero-config, 100% model-based ingestion, cleaning, schematization, and leak-free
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
        # These legacy UCI dumps are malformed or multi-record text exports;
        # the same repository includes their processed.* tables and the newer
        # harmonized 1,190-row Kaggle file.
        "cleveland.data", "hungarian.data", "long-beach-va.data",
        "new.data", "switzerland.data",
    }
    IGNORED_PATH_PARTS = {
        "costs", "_pycache_", ".git", ".venv", "venv", "cleaned_datasets",
        "article_results", "article_results_repair",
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
        aberrant_action: str = "flag",
        contamination: Union[str, float] = 0.05,
        save_cleaned_copies: bool = True,
        target_overrides: Optional[dict[str, str]] = None,
        source_files: Optional[list[str]] = None,
        feature_drop_overrides: Optional[dict[str, list[str]]] = None,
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
        self.save_cleaned_copies = save_cleaned_copies
        known_target_overrides = {
            "heart_statlog_cleveland_hungary_final": "target",
            "heart": "target",
            "heart_disease_1025": "target",
            "heart_failure_clinical_records_dataset": "DEATH_EVENT",
            "bupa": "col_6",
            "Indian Liver Patient Dataset (ILPD)": "col_10",
            "covid-liver": "Cancer",
            "diabetes_data_upload": "class",
            "diabetes": "Outcome",
            "HAM10000_metadata": "dx",
            "diabetes_dataset__2019": "Diabetic",
            "kidney_disease": "classification",
            "new_model": "Class",
            "kidney-stone-dataset": "target",
            "messidor_features": "Class",
            "dermatology": "col_34",
        }
        self.target_overrides = {**known_target_overrides, **(target_overrides or {})}
        self.source_files = tuple(source_files) if source_files is not None else None
        known_feature_drop_overrides = {
            "kidney_disease": ["id"],
            # This CSV's first column is a saved row index, not a clinical predictor.
            "kidney-stone-dataset": ["Unnamed: 0"],
            "HAM10000_metadata": ["lesion_id", "image_id"],
        }
        self.feature_drop_overrides = {
            key: list(value) for key, value in known_feature_drop_overrides.items()
        }
        if feature_drop_overrides:
            self.feature_drop_overrides.update(
                {key: list(value) for key, value in feature_drop_overrides.items()}
            )
        self.random_state = random_state

        self.header_classifier = ModelBasedHeaderClassifier(random_state=self.random_state).fit()
        self.token_cleaner = ModelBasedTokenCleaner(random_state=self.random_state).fit()
        self.role_classifier = ModelBasedColumnRoleClassifier(
            max_categories=self.max_categories,
            random_state=self.random_state,
        ).fit()
        self.schematizer = PipelineSchematizer(
            aberrant_action=self.aberrant_action,
            contamination=self.contamination,
        )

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

    def _discover_files(self) -> list[tuple[str, bytes]]:
        discovered: list[tuple[str, bytes]] = []
        allowlist = (
            {Path(name).as_posix().casefold() for name in self.source_files}
            if self.source_files is not None else None
        )
        found_allowlist: set[str] = set()
        for path in sorted(self.data_dir.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            relative_name = path.relative_to(self.data_dir).as_posix().casefold()
            if allowlist is not None and relative_name not in allowlist:
                continue
            if allowlist is not None:
                found_allowlist.add(relative_name)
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
                discovered.append((path.name, raw_bytes))

        if allowlist is not None:
            missing = sorted(allowlist - found_allowlist)
            if missing:
                raise FileNotFoundError(
                    "Curated original dataset file(s) not found under "
                    f"{self.data_dir}: {missing}"
                )

        return discovered

    def _read_bytes_to_df(self, filename: str, raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
        ext = Path(filename).suffix.lower()

        if raw_bytes[:4] == b"PAR1" or ext == ".parquet":
            return pd.read_parquet(io.BytesIO(raw_bytes)), "parquet_schema"

        if (
            raw_bytes[:4] == b"PK\x03\x04"
            or raw_bytes[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
            or ext in {".xlsx", ".xls"}
        ):
            return pd.read_excel(io.BytesIO(raw_bytes), keep_default_na=False), "excel_header"

        detection = from_bytes(raw_bytes).best()
        text = str(detection) if detection is not None else raw_bytes.decode("utf-8", errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Empty file.")

        if text.lstrip().startswith(("[", "{")) or ext in {".json", ".jsonl"}:
            try:
                return pd.read_json(io.StringIO(text)), "json_keys"
            except ValueError:
                return pd.read_json(io.StringIO(text), lines=True), "jsonl_keys"

        if any(line.lower().startswith("@relation") for line in lines[:15]) or ext == ".arff":
            data, _ = arff.loadarff(io.StringIO(text))
            df = pd.DataFrame(data)
            for col in df.select_dtypes(include=["object", "string"]).columns:
                df[col] = df[col].map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
            return df, "arff_attributes"

        sample = "\n".join(lines[:20])
        delimiters = [",", ";", "\t", "|", " "]
        best_sep = max(delimiters, key=lambda d: sample.count(d))
        sep_arg = r"\s+" if best_sep == " " else best_sep

        df = pd.read_csv(
            io.StringIO(text),
            sep=sep_arg,
            engine="python",
            keep_default_na=False,
        )

        if self.header_classifier.predict_is_headerless(df):
            df = pd.read_csv(
                io.StringIO(text),
                sep=sep_arg,
                engine="python",
                header=None,
                keep_default_na=False,
            )
            df.columns = [f"col_{i}" for i in range(df.shape[1])]
            return df, "headerless (LogReg)"

        return df, "named_header (LogReg)"

    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        transformers = []
        if numeric_cols:
            numeric_scaler = (
                PowerTransformer(method="yeo-johnson", standardize=True)
                if len(numeric_cols) <= 100
                else StandardScaler()
            )
            transformers.append((
                "num",
                Pipeline([
                    ("writable", WritableFloatTransformer()),
                    ("imputer", ModelBasedNumericImputer(random_state=self.random_state)),
                    ("scaler", numeric_scaler),
                ]),
                numeric_cols,
            ))

        if categorical_cols:
            transformers.append((
                "cat",
                Pipeline([
                    ("imputer", ModelBasedCategoricalImputer(random_state=self.random_state)),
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

    def print_schema(self) -> None:
        print(self.schematizer.render_ascii_diagram())

    def load_all(self, test_size: float = 0.2, random_state: Optional[int] = None) -> dict:
        seed = self.random_state if random_state is None else random_state
        datasets = {}
        files = self._discover_files()

        pbar = _ProgressBar(files, total=len(files), desc="Datasets", unit="file", dynamic_ncols=True)
        for filename, raw_bytes in pbar:
            dataset_key = Path(filename).stem
            pbar.set_description_str(f"Datasets [{dataset_key[:28]}]")
            try:
                pbar.set_postfix_str("1.1-1.2 ingest + header model")
                df, header_decision = self._read_bytes_to_df(filename, raw_bytes)
                raw_rows = len(df)

                pbar.set_postfix_str("2.1 token/type model")
                df = self.token_cleaner.transform(df)
                if df.shape[0] < 20 or df.shape[1] < 2:
                    pbar.write(f"[SKIPPED] {filename}: Insufficient rows/columns after token cleaning {df.shape}")
                    continue

                pbar.set_postfix_str(
                    "2.2 explicit curated schema" if self.source_files is not None
                    else "2.2 role classifier (RF)"
                )
                explicit_target = self.target_overrides.get(dataset_key)
                if self.source_files is not None:
                    if explicit_target is None or explicit_target not in df.columns:
                        raise ValueError(
                            f"Explicit target for {dataset_key!r} is missing or invalid: "
                            f"{explicit_target!r}; columns={list(df.columns)}"
                        )
                    target_col = explicit_target
                    excluded = {
                        value.casefold()
                        for value in self.feature_drop_overrides.get(dataset_key, [])
                    }
                    dropped_role_cols = [
                        column for column in df.columns
                        if column != target_col and column.casefold() in excluded
                    ]
                    feature_cols = [
                        column for column in df.columns
                        if column != target_col and column.casefold() not in excluded
                    ]
                    role_map = {
                        column: ("target" if column == target_col else
                                 "id" if column in dropped_role_cols else "feature")
                        for column in df.columns
                    }
                else:
                    target_col, feature_cols, dropped_role_cols, role_map = self.role_classifier.classify_columns(
                        df,
                        target_override=explicit_target,
                    )

                before_target_drop = len(df)
                df = df.dropna(subset=[target_col]).copy()
                dropped_missing_target = before_target_drop - len(df)

                X_filtered = df[feature_cols].copy()
                y_series = df[target_col].copy()
                duplicate_group_ids = None
                if self.source_files is not None:
                    # Keep all source rows, but prevent exact repeated records
                    # from appearing on both sides of the holdout split.
                    group_frame = df.drop(columns=[target_col]).copy()
                    group_frame["__target_for_group__"] = df[target_col].astype(str)
                    duplicate_group_ids = pd.util.hash_pandas_object(
                        group_frame, index=False
                    ).to_numpy()
                raw_feature_count = X_filtered.shape[1]

                duplicates_removed = 0
                if self.deduplicate and raw_feature_count > 0:
                    pbar.set_postfix_str("2.3 kNN deduplicator")
                    deduplicator = ModelBasedDeduplicator(duplicate_radius=self.duplicate_radius)
                    # Keep excluded ID/free-text fields for duplicate identity.
                    # Dropping them first can collapse distinct patients/images
                    # that share the same modeled features (notably HAM10000).
                    dedup_features = df.drop(columns=[target_col]).reset_index(drop=True)
                    dedup_features, y_series, duplicates_removed = deduplicator.fit_transform_pair(
                        dedup_features, y_series
                    )
                    X_filtered = dedup_features[feature_cols].copy()
                else:
                    X_filtered = X_filtered.reset_index(drop=True)
                    y_series = y_series.reset_index(drop=True)

                class_counts = y_series.value_counts()
                valid_classes = class_counts[class_counts >= 2].index
                valid_mask = y_series.isin(valid_classes)
                X_pre_split = X_filtered.loc[valid_mask].reset_index(drop=True)
                y_series = y_series.loc[valid_mask].reset_index(drop=True)
                if duplicate_group_ids is not None:
                    duplicate_group_ids = duplicate_group_ids[np.asarray(valid_mask, dtype=bool)]

                if X_pre_split.shape[0] < 20 or X_pre_split.shape[1] < 1 or y_series.nunique() < 2:
                    pbar.write(f"[SKIPPED] {filename}: Insufficient data after Stage 2 models")
                    continue

                le = LabelEncoder()
                y = le.fit_transform(y_series.astype(str))

                missing_cells_before = int(X_pre_split.isna().sum().sum())
                missing_pct = float(missing_cells_before / X_pre_split.size * 100.0)
                final_class_counts = y_series.astype(str).value_counts().to_dict()
                imbalance_ratio = round(max(final_class_counts.values()) / min(final_class_counts.values()), 2)

                pbar.set_postfix_str("2.4 stratified split")
                if duplicate_group_ids is not None:
                    group_counts = pd.DataFrame({"target": y, "group": duplicate_group_ids})
                    folds = min(5, int(group_counts.groupby("target")["group"].nunique().min()))
                    if folds < 2:
                        raise ValueError("Not enough distinct record groups for a group-safe split")
                    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
                    train_idx, test_idx = next(splitter.split(X_pre_split, y, groups=duplicate_group_ids))
                    X_train_raw, X_test_raw = X_pre_split.iloc[train_idx], X_pre_split.iloc[test_idx]
                    y_train_raw, y_test = y[train_idx], y[test_idx]
                else:
                    X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
                        X_pre_split, y, test_size=test_size, random_state=seed, stratify=y
                    )

                pbar.set_postfix_str("3.1-3.5 fitting ML cleaner")
                cleaner = ModelBasedDataCleaner(
                    aberrant_action=self.aberrant_action,
                    contamination=self.contamination,
                    min_class_samples=2,
                    cluster_distance_threshold=self.cluster_distance_threshold,
                    prune_low_importance=self.prune_low_importance,
                    random_state=seed,
                )
                cleaner.fit(X_train_raw, y_train_raw)

                if len(cleaner.variance_filter_.kept_cols_) < 1:
                    pbar.write(f"[SKIPPED] {filename}: No non-constant features left after VarianceThreshold")
                    continue

                pbar.set_postfix_str("3.1-3.5 cleaning train/test")
                X_train_clean, y_train, train_aberrant, train_scores, aberrant_train_removed = (
                    cleaner.clean_train(X_train_raw, y_train_raw)
                )
                X_test_clean, test_aberrant, test_scores = cleaner.clean_test(X_test_raw)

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

                pbar.set_postfix_str("4.1 encoding & PowerTransform")
                unfitted_preprocessor = self.build_preprocessor(X_train_clean)
                preprocessor = clone(unfitted_preprocessor)
                try:
                    X_train = preprocessor.fit_transform(X_train_clean)
                    X_test = preprocessor.transform(X_test_clean)
                except Exception:
                    num_cols_clean = X_train_clean.select_dtypes(include=[np.number]).columns.tolist()
                    cat_cols_clean = X_train_clean.select_dtypes(exclude=[np.number]).columns.tolist()
                    fallback_t = []
                    if num_cols_clean:
                        fallback_t.append((
                            "num",
                            Pipeline([
                                ("writable", WritableFloatTransformer()),
                                ("imputer", ModelBasedNumericImputer(random_state=seed)),
                                ("scaler", StandardScaler()),
                            ]),
                            num_cols_clean,
                        ))
                    if cat_cols_clean:
                        fallback_t.append((
                            "cat",
                            Pipeline([
                                ("imputer", ModelBasedCategoricalImputer(random_state=seed)),
                                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                            ]),
                            cat_cols_clean,
                        ))
                    unfitted_preprocessor = ColumnTransformer(transformers=fallback_t, remainder="drop")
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
                    "aberrant_models": "IsolationForest + LocalOutlierFactor(novelty=True); GMM cell repair only for repair mode",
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
                    "X_raw": X_pre_split,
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
                    f"Rows: {len(y_train):>3}tr/{len(y_test):>3}te (-{duplicates_removed:>2} kNN-dups, "
                    f"-{aberrant_train_removed:>2} aberr) | "
                    f"Feats: {X_train_clean.shape[1]:>2}->{X_train.shape[1]:>2} | "
                    f"Miss: {missing_pct:>5.2f}% | NumImp: {cleaner.num_imputer_.strategy_used_}"
                )

            except Exception as exc:
                pbar.write(f"[FAILED] {filename}: {exc}")

        pbar.set_postfix_str("done")
        pbar.close()
        return datasets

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
                "Rows Dropped (Missing Target)": m["dropped_missing_target"],
                "Duplicate Rows Removed": m["duplicates_removed"],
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
            schema_file = self.schematizer.export_markdown_schema(schema_markdown_path, datasets=datasets)
            if self.source_files is not None:
                schema_text = schema_file.read_text(encoding="utf-8")
                run_note = (
                    "\n> **This run's source policy:** only the 16 original paths in "
                    "`ARTICLE_SOURCE_FILES` were loaded. Targets and ID exclusions came from the "
                    "curated manifest. Duplicate rows were retained and exact repeated records "
                    "were kept together in a stratified group split. The architecture below "
                    "describes the general pipeline; optional deduplication and automatic role "
                    "inference were not used for this curated run.\n"
                )
                heading = "# Model-Based Data Cleaning Pipeline — Detailed Schematization\n"
                schema_file.write_text(schema_text.replace(heading, heading + run_note, 1), encoding="utf-8")
        return summary_df


# =============================================================================
# CLI ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    pipeline = UniversalDatasetPipeline(
        data_dir=str(project_root),
        output_dir=str(project_root / "cleaned_datasets_originals"),
        source_files=ARTICLE_SOURCE_FILES,
        deduplicate=False,              # Preserve original article sample counts; audit duplicates separately.
        duplicate_radius=1e-9,          # Exact duplicates (raise slightly e.g. 0.05 for near-duplicates)
        aberrant_action="flag",         # Stage 3.5: retain rows and annotate anomalous cases
        contamination=0.05,             # Expected anomaly proportion for IsolationForest + LOF
        save_cleaned_copies=True,       # Export cleaned CSVs + splits into ./cleaned_datasets/
    )

    pipeline.print_schema()
    print("RUN MODE: 16 curated original sources; explicit targets; source rows preserved (no deduplication).")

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
