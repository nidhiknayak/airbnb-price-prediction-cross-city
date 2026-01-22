import os
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer,
    PolynomialFeatures,
)
from sklearn.impute import SimpleImputer

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD

from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor


# -----------------------------
# PATHS (your folder)
# -----------------------------
NYC_PATH = r"C:\Users\nidhi\Downloads\AB_NYC_2019 (1).csv"
BERLIN_PATH = r"C:\Users\nidhi\Downloads\Airbnb Berlin.csv"
PARIS_PATH = r"C:\Users\nidhi\Downloads\calendar.csv\calendar.csv"

# -----------------------------
# SETTINGS
# -----------------------------
RANDOM_STATE = 42

# Optional: clip extreme nightly prices to reduce outlier impact (set None to disable)
PRICE_CUTOFF = 500.0

# SPEED MODE (recommended)
FAST_MODE = True

# Subsample sizes (None = full)
NYC_MAX_ROWS = 80000
PARIS_MAX_ROWS = 60000
BERLIN_MAX_ROWS = 40000

# Text settings (reduce for speed)
TEXT_MAX_FEATURES = 8000
TEXT_SVD_DIM = 30

# List-like categorical settings
LIST_MAX_FEATURES = 2000
LIST_SVD_DIM = 80

# Correlation threshold for dropping numeric features
CORR_DROP_THRESHOLD = 0.95

# Interactions (degree-2) are expensive; keep off for speed
USE_INTERACTIONS = False
INTERACTION_ONLY = False

# KNN is often slow (especially with SVD). Keep False for speed.
RUN_KNN = False


# -----------------------------
# UTILITIES
# -----------------------------
def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def coerce_price(series: pd.Series) -> pd.Series:
    """Convert price strings like '$1,234.00' to float."""
    if series.dtype == object:
        s = series.astype(str)
        s = s.str.replace(r"[\$,]", "", regex=True).str.strip()
        s = s.replace({"": np.nan, "nan": np.nan, "none": np.nan, "None": np.nan})
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def find_price_column(df: pd.DataFrame) -> Optional[str]:
    candidates = ["price", "nightly_price", "listing_price"]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if "price" in c:
            return c
    return None


def find_id_column(df: pd.DataFrame) -> Optional[str]:
    for c in ["id", "listing_id"]:
        if c in df.columns:
            return c
    for c in df.columns:
        if c.endswith("_id"):
            return c
    return None


def guess_date_columns(df: pd.DataFrame) -> List[str]:
    candidates = ["host_since", "first_review", "last_review"]
    return [c for c in candidates if c in df.columns]


def fill_dates_with_mean_then_days_since_min(df: pd.DataFrame, date_cols: List[str]) -> pd.DataFrame:
    """
    Paper-style: fill missing date with mean date, then convert to numeric days since earliest date.
    """
    out = df.copy()
    parsed: Dict[str, pd.Series] = {}

    for col in date_cols:
        if col in out.columns:
            dt = pd.to_datetime(out[col], errors="coerce")
            parsed[col] = dt

    if not parsed:
        return out

    # fill each date col with its mean date (if possible)
    for col, dt in parsed.items():
        if dt.notna().any():
            mean_ns = int(dt.dropna().astype("int64").mean())
            mean_dt = pd.to_datetime(mean_ns)
            dt_filled = dt.fillna(mean_dt)
        else:
            dt_filled = dt
        out[col] = dt_filled

    # global min date (after filling)
    min_date = None
    for col in date_cols:
        if col in out.columns:
            cur_min = pd.to_datetime(out[col], errors="coerce").min()
            if pd.notna(cur_min):
                min_date = cur_min if min_date is None else min(min_date, cur_min)

    if min_date is None:
        return out

    for col in date_cols:
        if col in out.columns:
            dt = pd.to_datetime(out[col], errors="coerce")
            out[col] = (dt - min_date).dt.days

    return out


def clean_and_filter(df: pd.DataFrame, price_col: str, cutoff: Optional[float]) -> pd.DataFrame:
    out = df.copy()
    out = out[out[price_col].notna()]
    out = out[out[price_col] > 0]
    if cutoff is not None:
        out = out[out[price_col] <= cutoff]
    return out


def guess_text_columns(df: pd.DataFrame) -> List[str]:
    preferred = [
        "description",
        "summary",
        "neighborhood_overview",
        "neighbourhood_overview",
        "space",
        "transit",
        "notes",
        "interaction",
        "house_rules",
    ]
    out = [c for c in preferred if c in df.columns and df[c].dtype == object]
    return out[:8]


def guess_list_like_columns(df: pd.DataFrame) -> List[str]:
    candidates = [
        "amenities",
        "host_verifications",
        "host_verification",
        "verifications",
    ]
    out = [c for c in candidates if c in df.columns and df[c].dtype == object]
    return out[:3]


def safe_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def try_build_xgboost():
    """Return an XGBRegressor if available; else None."""
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=450 if FAST_MODE else 700,
            learning_rate=0.06 if FAST_MODE else 0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    except Exception:
        return None


def evaluate(model, X_test, y_test, label: str) -> Tuple[float, float]:
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    print(f"{label}: R2={r2:.4f} | MSE={mse:.4f}")
    return r2, mse


def compute_correlated_numeric_drops(df: pd.DataFrame, target_col: str, threshold: float) -> List[str]:
    """
    Drop highly correlated numeric features (paper-style).
    Uses absolute Pearson correlation, greedy upper triangle drop.
    """
    work = df.drop(columns=[target_col], errors="ignore")
    num_cols = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])]

    for bad in ["id", "listing_id", "host_id"]:
        if bad in num_cols:
            num_cols.remove(bad)

    if len(num_cols) < 2:
        return []

    corr = work[num_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if (upper[col] > threshold).any()]
    return to_drop


def fast_sample(df: pd.DataFrame, n: Optional[int], seed: int = RANDOM_STATE) -> pd.DataFrame:
    if (n is None) or (len(df) <= n):
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def is_fee_column(col: str) -> bool:
    fee_keywords = [
        "fee", "fees", "cleaning", "security_deposit",
        "deposit", "extra_people", "additional",
        "service_fee", "host_fee"
    ]
    c = col.lower()
    return any(k in c for k in fee_keywords)


@dataclass
class DatasetBundle:
    name: str
    df: pd.DataFrame
    price_col: str
    id_col: Optional[str]


def load_listings(path: str, name: str) -> DatasetBundle:
    if not os.path.exists(path):
        raise FileNotFoundError(f"[{name}] File not found: {path}")

    df = pd.read_csv(path)
    df = standardize_column_names(df)

    price_col = find_price_column(df)
    if price_col is None:
        raise ValueError(f"[{name}] Could not find a price column. Sample cols: {list(df.columns)[:30]}")
    df[price_col] = coerce_price(df[price_col])

    id_col = find_id_column(df)
    return DatasetBundle(name=name, df=df, price_col=price_col, id_col=id_col)


def build_preprocessor(
    df: pd.DataFrame,
    target_col: str,
    drop_numeric_cols: Optional[List[str]] = None,
) -> Tuple[ColumnTransformer, List[str], List[str], List[str], List[str]]:
    """
    Preprocessor:
    - Numeric: fee-like -> fill 0; other numeric -> mean; then scale; optional poly(2)
    - Categorical: most_frequent + to_str + onehot
    - Text: tfidf(1,2) + svd
    - List-like: countvectorizer tokens + svd
    """
    work = df.drop(columns=[target_col], errors="ignore")

    text_cols = guess_text_columns(work)
    list_cols = guess_list_like_columns(work)

    numeric_cols = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])]
    categorical_cols = [
        c for c in work.columns
        if (work[c].dtype == object and c not in text_cols and c not in list_cols)
    ]

    for bad in ["id", "listing_id", "host_id"]:
        if bad in numeric_cols:
            numeric_cols.remove(bad)
        if bad in categorical_cols:
            categorical_cols.remove(bad)
        if bad in text_cols:
            text_cols.remove(bad)
        if bad in list_cols:
            list_cols.remove(bad)

    if drop_numeric_cols:
        numeric_cols = [c for c in numeric_cols if c not in set(drop_numeric_cols)]

    fee_cols = [c for c in numeric_cols if is_fee_column(c)]
    other_num_cols = [c for c in numeric_cols if c not in set(fee_cols)]

    num_steps_common = [("scaler", StandardScaler())]
    if USE_INTERACTIONS:
        num_steps_common.append(
            ("poly", PolynomialFeatures(degree=2, include_bias=False, interaction_only=INTERACTION_ONLY))
        )

    fee_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            *num_steps_common,
        ]
    )
    other_num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            *num_steps_common,
        ]
    )

    def cat_to_str(x):
        if isinstance(x, pd.DataFrame):
            return x.fillna("_MISSING_").astype(str)
        arr = np.asarray(x, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        out = pd.DataFrame(arr).fillna("_MISSING_").astype(str).values
        return out

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("to_str", FunctionTransformer(cat_to_str, validate=False)),
            ("onehot", safe_onehot_encoder()),
        ]
    )

    def series_to_text(x):
        if isinstance(x, pd.Series):
            return x.fillna("").astype(str).values
        if isinstance(x, pd.DataFrame):
            return x.iloc[:, 0].fillna("").astype(str).values
        arr = np.asarray(x)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        return pd.Series(arr).fillna("").astype(str).values

    text_pipe = Pipeline(
        steps=[
            ("to_text", FunctionTransformer(series_to_text, validate=False)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=TEXT_MAX_FEATURES, min_df=2)),
            ("svd", TruncatedSVD(n_components=TEXT_SVD_DIM, random_state=RANDOM_STATE)),
        ]
    )

    def normalize_list_text(x):
        if isinstance(x, pd.DataFrame):
            s = x.iloc[:, 0]
        elif isinstance(x, pd.Series):
            s = x
        else:
            arr = np.asarray(x)
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            s = pd.Series(arr)

        s = s.fillna("").astype(str).str.lower()
        s = s.str.replace(r"[\{\}\[\]\"\'\(\)]", " ", regex=True)
        s = s.str.replace(r"[,;/|]+", " ", regex=True)
        s = s.str.replace(r"\s+", " ", regex=True).str.strip()
        return s.values

    list_pipe = Pipeline(
        steps=[
            ("to_list_text", FunctionTransformer(normalize_list_text, validate=False)),
            ("cv", CountVectorizer(max_features=LIST_MAX_FEATURES, min_df=2)),
            ("svd", TruncatedSVD(n_components=min(LIST_SVD_DIM, max(2, LIST_MAX_FEATURES - 1)), random_state=RANDOM_STATE)),
        ]
    )

    transformers = []
    if other_num_cols:
        transformers.append(("num_other", other_num_pipe, other_num_cols))
    if fee_cols:
        transformers.append(("num_fee", fee_pipe, fee_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))
    for tc in text_cols:
        transformers.append((f"txt_{tc}", text_pipe, tc))
    for lc in list_cols:
        transformers.append((f"lst_{lc}", list_pipe, lc))

    pre = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,
    )

    return pre, numeric_cols, categorical_cols, text_cols, list_cols


def make_target(y_price: pd.Series, mode: str) -> np.ndarray:
    y = y_price.astype(float).values
    if mode == "log1p":
        return np.log1p(y)
    if mode == "sqrt":
        return np.sqrt(np.clip(y, a_min=0.0, a_max=None))
    raise ValueError("Unknown target mode: " + mode)


def train_and_report_models(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    preprocessor,
    label_prefix: str,
):
    # Tree model (XGBoost if available, else HistGB)
    xgb = try_build_xgboost()
    if xgb is None:
        print("xgboost not available -> using HistGradientBoostingRegressor fallback.")
        model_tree = HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_depth=8,
            random_state=RANDOM_STATE,
        )
    else:
        model_tree = xgb

    model_mlp = MLPRegressor(
        hidden_layer_sizes=(96, 48) if FAST_MODE else (128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        alpha=1e-5,
        batch_size=512 if FAST_MODE else 256,
        early_stopping=True,
        n_iter_no_change=10,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
        max_iter=120 if FAST_MODE else 200,
    )

    model_lin = LinearRegression()

    model_rf = RandomForestRegressor(
        n_estimators=120 if FAST_MODE else 300,
        max_depth=18 if FAST_MODE else None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Pipelines
    pipe_tree = Pipeline(steps=[("pre", preprocessor), ("model", model_tree)])
    pipe_mlp = Pipeline(steps=[("pre", preprocessor), ("model", model_mlp)])
    pipe_lin = Pipeline(steps=[("pre", preprocessor), ("model", model_lin)])
    pipe_rf = Pipeline(steps=[("pre", preprocessor), ("model", model_rf)])

    # Fit & evaluate
    pipe_tree.fit(X_train, y_train)
    evaluate(pipe_tree, X_val, y_val, f"{label_prefix} (val) TreeModel")
    evaluate(pipe_tree, X_test, y_test, f"{label_prefix} (test) TreeModel")

    pipe_mlp.fit(X_train, y_train)
    evaluate(pipe_mlp, X_val, y_val, f"{label_prefix} (val) NeuralNet")
    evaluate(pipe_mlp, X_test, y_test, f"{label_prefix} (test) NeuralNet")

    pipe_lin.fit(X_train, y_train)
    evaluate(pipe_lin, X_val, y_val, f"{label_prefix} (val) LinearRegression")
    evaluate(pipe_lin, X_test, y_test, f"{label_prefix} (test) LinearRegression")

    if RUN_KNN:
        knn_pipe = Pipeline(
            steps=[
                ("pre", preprocessor),
                ("svd", TruncatedSVD(n_components=160, random_state=RANDOM_STATE)),
                ("knn", KNeighborsRegressor(n_neighbors=20, weights="distance")),
            ]
        )
        knn_pipe.fit(X_train, y_train)
        evaluate(knn_pipe, X_val, y_val, f"{label_prefix} (val) KNN")
        evaluate(knn_pipe, X_test, y_test, f"{label_prefix} (test) KNN")
    else:
        knn_pipe = None

    pipe_rf.fit(X_train, y_train)
    evaluate(pipe_rf, X_val, y_val, f"{label_prefix} (val) RandomForest")
    evaluate(pipe_rf, X_test, y_test, f"{label_prefix} (test) RandomForest")

    out = {"tree": pipe_tree, "mlp": pipe_mlp, "lin": pipe_lin, "rf": pipe_rf}
    if RUN_KNN and knn_pipe is not None:
        out["knn"] = knn_pipe
    return out


def align_to_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    return df.reindex(columns=columns, fill_value=np.nan)


def main():
    warnings.filterwarnings("ignore")

    print("Loading datasets...")
    nyc = load_listings(NYC_PATH, "NYC")
    berlin = load_listings(BERLIN_PATH, "Berlin")
    paris = load_listings(PARIS_PATH, "Paris")

    # Clean + cutoff
    nyc_df = clean_and_filter(nyc.df, nyc.price_col, PRICE_CUTOFF)
    ber_df = clean_and_filter(berlin.df, berlin.price_col, PRICE_CUTOFF)
    par_df = clean_and_filter(paris.df, paris.price_col, PRICE_CUTOFF)

    # Rename price col to "price"
    nyc_df = nyc_df.rename(columns={nyc.price_col: "price"})
    ber_df = ber_df.rename(columns={berlin.price_col: "price"})
    par_df = par_df.rename(columns={paris.price_col: "price"})

    # Dates: fill mean date then convert to days since min
    nyc_df = fill_dates_with_mean_then_days_since_min(nyc_df, guess_date_columns(nyc_df))
    ber_df = fill_dates_with_mean_then_days_since_min(ber_df, guess_date_columns(ber_df))
    par_df = fill_dates_with_mean_then_days_since_min(par_df, guess_date_columns(par_df))

    # FAST sampling
    if FAST_MODE:
        nyc_df = fast_sample(nyc_df, NYC_MAX_ROWS)
        ber_df = fast_sample(ber_df, BERLIN_MAX_ROWS)
        par_df = fast_sample(par_df, PARIS_MAX_ROWS)

    print(f"Rows after cleaning/sampling -> NYC={len(nyc_df)} | Paris={len(par_df)} | Berlin={len(ber_df)}")

    # Correlated numeric drop list (learned from NYC)
    corr_drop_cols = compute_correlated_numeric_drops(nyc_df, target_col="price", threshold=CORR_DROP_THRESHOLD)
    if corr_drop_cols:
        print(f"Correlated numeric cols to drop (|corr|>{CORR_DROP_THRESHOLD}): {len(corr_drop_cols)}")

    # -----------------------------
    # 1) NYC split: train/val/test = 70/20/10
    # -----------------------------
    X = nyc_df.drop(columns=["price"])
    y_price = nyc_df["price"]

    X_train, X_temp, y_train_price, y_temp_price = train_test_split(
        X, y_price, test_size=0.3, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val_price, y_test_price = train_test_split(
        X_temp, y_temp_price, test_size=1 / 3, random_state=RANDOM_STATE
    )

    # Preprocessor built from NYC schema
    preprocessor, num_cols, cat_cols, txt_cols, lst_cols = build_preprocessor(
        nyc_df, target_col="price", drop_numeric_cols=corr_drop_cols
    )

    print("NYC feature groups:")
    print(f"  Numeric: {len(num_cols)}")
    print(f"  Categorical: {len(cat_cols)}")
    print(f"  Text: {txt_cols}")
    print(f"  List-like: {lst_cols}")

    # -----------------------------
    # Run both transforms
    # -----------------------------
    for mode in ["log1p", "sqrt"]:
        print(f"\n=== NYC MODE: {mode} ===")
        print(f"Starting training for mode: {mode}")

        y_train = make_target(y_train_price, mode)
        y_val = make_target(y_val_price, mode)
        y_test = make_target(y_test_price, mode)

        models = train_and_report_models(
            X_train, y_train,
            X_val, y_val,
            X_test, y_test,
            preprocessor=preprocessor,
            label_prefix=f"NYC ({mode})"
        )

        # -----------------------------
        # 2) Transfer: Train on NYC -> Test on Berlin
        # -----------------------------
        X_ber = ber_df.drop(columns=["price"])
        y_ber = make_target(ber_df["price"], mode)

        X_ber_aligned = align_to_columns(X_ber, list(X_train.columns))

        print(f"\nTRANSFER ({mode}): Train on NYC -> Test on Berlin")
        evaluate(models["tree"], X_ber_aligned, y_ber, f"Berlin ({mode}) TreeModel trained on NYC")
        evaluate(models["mlp"], X_ber_aligned, y_ber, f"Berlin ({mode}) NeuralNet trained on NYC")
        evaluate(models["lin"], X_ber_aligned, y_ber, f"Berlin ({mode}) LinearRegression trained on NYC")
        if RUN_KNN and "knn" in models:
            evaluate(models["knn"], X_ber_aligned, y_ber, f"Berlin ({mode}) KNN trained on NYC")
        evaluate(models["rf"], X_ber_aligned, y_ber, f"Berlin ({mode}) RandomForest trained on NYC")

        # -----------------------------
        # 3) Combined training (NYC + Paris) -> Test on Berlin
        # -----------------------------
        print("\nStarting NYC+Paris combined training...")
        combo_np = pd.concat(
            [nyc_df.assign(city="nyc"), par_df.assign(city="paris")],
            ignore_index=True
        ).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

        X_np = combo_np.drop(columns=["price"])
        y_np = make_target(combo_np["price"], mode)

        X_np_train, X_np_test, y_np_train, y_np_test = train_test_split(
            X_np, y_np, test_size=0.2, random_state=RANDOM_STATE
        )

        pre_np, *_ = build_preprocessor(combo_np, target_col="price", drop_numeric_cols=corr_drop_cols)

        xgb = try_build_xgboost()
        if xgb is None:
            model_tree = HistGradientBoostingRegressor(
                learning_rate=0.06,
                max_depth=8,
                random_state=RANDOM_STATE,
            )
        else:
            model_tree = xgb

        pipe_np = Pipeline(steps=[("pre", pre_np), ("model", model_tree)])
        pipe_np.fit(X_np_train, y_np_train)

        evaluate(pipe_np, X_np_test, y_np_test, f"NYC+Paris ({mode}) Combined (test) TreeModel")

        X_ber2 = align_to_columns(ber_df.drop(columns=["price"]), list(X_np_train.columns))
        y_ber2 = make_target(ber_df["price"], mode)

        print(f"\nTRANSFER ({mode}): Train on NYC+Paris -> Test on Berlin")
        evaluate(pipe_np, X_ber2, y_ber2, f"Berlin ({mode}) TreeModel trained on NYC+Paris")

    print("\nDone.")


if __name__ == "__main__":
    main()