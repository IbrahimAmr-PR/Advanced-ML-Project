"""
Reusable, leak-free preprocessing and feature engineering utilities
using plain Python functions and scikit-learn's Pipeline / ColumnTransformer.

The same feature engineering and categorical cleaning logic is shared between
training (data_prep.py) and live inference (app/app.py) to prevent train/serve skew.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


# Feature schema shared between training and Streamlit app
NUMERIC_FEATURES = [
    "square_feet",
    "building_age",
    "air_temperature",
    "cloud_coverage",
    "dew_temperature",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_direction",
    "wind_speed",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_business_hour",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

CATEGORICAL_FEATURES = [
    "site_id",
    "primary_use",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CLUSTERING_NUMERIC = [
    "square_feet",
    "building_age",
    "mean_consumption",
    "std_consumption",
    "max_consumption",
    "weekend_ratio",
    "energy_intensity",
    "avg_air_temp",
]

CLUSTERING_CATEGORICAL = [
    "primary_use",
]

_MISSING_STRINGS = {"", "nan", "none", "null"}


def _clean_categorical_series(series: pd.Series, integer_like: bool = False) -> pd.Series:
    """
    Normalize a categorical column to object dtype containing clean strings and real np.nan.

    - Treats blank strings and 'nan'/'none'/'null' as np.nan so SimpleImputer works properly.
    - When integer_like=True (used for site_id), converts 0.0 / '0.0' -> '0' so numeric CSV
      columns match string categories learned during training.
    """
    cleaned = []
    for val in series:
        if pd.isna(val):
            cleaned.append(np.nan)
            continue

        text = str(val).strip()
        if text.lower() in _MISSING_STRINGS:
            cleaned.append(np.nan)
            continue

        if integer_like:
            # Normalize float-formatted integer IDs (e.g. 0.0 -> "0") without failing on text like "Unknown"
            try:
                num = float(text)
                if np.isfinite(num) and num.is_integer():
                    text = str(int(num))
            except ValueError:
                pass

        cleaned.append(text)

    return pd.Series(cleaned, index=series.index, dtype=object)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time, cyclical, and building-age features consistently for both
    training data preparation and inference-time prediction.
    """
    out = df.copy()

    # Coerce existing calendar columns first so invalid strings never crash comparisons
    for col in ("hour", "day_of_week", "month"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Fill missing calendar columns and building_age from timestamp when available
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        time_parts = {
            "hour": ts.dt.hour,
            "day_of_week": ts.dt.dayofweek,
            "month": ts.dt.month,
        }
        for col, derived in time_parts.items():
            if col in out.columns:
                out[col] = out[col].fillna(derived)
            else:
                out[col] = derived

        if "year_built" in out.columns:
            year_built = pd.to_numeric(out["year_built"], errors="coerce")
            derived_age = ts.dt.year - year_built
            derived_age = derived_age.where(derived_age >= 0, np.nan)
            if "building_age" in out.columns:
                out["building_age"] = pd.to_numeric(out["building_age"], errors="coerce").fillna(derived_age)
            else:
                out["building_age"] = derived_age

    # Compute binary calendar flags even when timestamp is absent (preserve NaN)
    if "day_of_week" in out.columns:
        out["is_weekend"] = np.where(
            out["day_of_week"].notna(),
            (out["day_of_week"] >= 5).astype(float),
            np.nan,
        )

    if "hour" in out.columns and "is_weekend" in out.columns:
        valid_bh = out["hour"].notna() & out["is_weekend"].notna()
        out["is_business_hour"] = np.where(
            valid_bh,
            ((out["hour"] >= 8) & (out["hour"] <= 18) & (out["is_weekend"] == 0)).astype(float),
            np.nan,
        )

    # Cyclical encodings let linear models represent wrap-around (23:00 -> 00:00, Dec -> Jan)
    if "hour" in out.columns:
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)

    if "month" in out.columns:
        out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
        out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)

    # Normalize categorical columns so missing values remain np.nan and site_id stays str
    if "site_id" in out.columns:
        out["site_id"] = _clean_categorical_series(out["site_id"], integer_like=True)
    if "primary_use" in out.columns:
        out["primary_use"] = _clean_categorical_series(out["primary_use"], integer_like=False)

    return out


def prepare_inference_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Validate, align, and engineer features for single-record or batch CSV prediction.

    Returns
    -------
    X : pd.DataFrame
        Aligned feature matrix with exact ALL_MODEL_FEATURES column order.
    report : dict
        Summary of missing columns added, invalid numeric strings coerced to NaN,
        and total missing values left for the fitted pipeline's imputer.
    """
    # Count invalid text entries in numeric columns before coercion turns them into NaN
    invalid_numeric_coerced = 0
    for col in NUMERIC_FEATURES:
        if col in raw_df.columns:
            was_present = raw_df[col].notna()
            coerced = pd.to_numeric(raw_df[col], errors="coerce")
            invalid_numeric_coerced += int((was_present & coerced.isna()).sum())

    out = engineer_features(raw_df)

    missing_columns_added = []
    for col in ALL_MODEL_FEATURES:
        if col not in out.columns:
            out[col] = np.nan
            missing_columns_added.append(col)

    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["site_id"] = _clean_categorical_series(out["site_id"], integer_like=True)
    out["primary_use"] = _clean_categorical_series(out["primary_use"], integer_like=False)

    X = out[ALL_MODEL_FEATURES].copy()
    report = {
        "rows": int(len(X)),
        "missing_columns_added": missing_columns_added,
        "invalid_numeric_coerced": invalid_numeric_coerced,
        "missing_values_total": int(X.isna().sum().sum()),
    }
    return X, report


def build_preprocessor(
    numeric_features=None,
    categorical_features=None,
    num_imputer_strategy: str = "median",
    scaler_type: str = "standard",
) -> ColumnTransformer:
    """
    Build an unfitted ColumnTransformer for numeric and categorical features.

    Parameters
    ----------
    num_imputer_strategy : 'median' | 'mean'
    scaler_type : 'standard' | 'minmax' | 'none'
    """
    num_cols = numeric_features if numeric_features is not None else NUMERIC_FEATURES
    cat_cols = categorical_features if categorical_features is not None else CATEGORICAL_FEATURES

    num_steps = [("imputer", SimpleImputer(strategy=num_imputer_strategy))]
    if scaler_type == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler_type == "minmax":
        num_steps.append(("scaler", MinMaxScaler()))
    elif scaler_type != "none":
        raise ValueError(f"Unsupported scaler_type: {scaler_type}")

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )
