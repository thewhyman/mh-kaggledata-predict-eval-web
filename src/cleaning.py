import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    COLS_TO_DROP,
    COMPANY_SIZE_MAP,
    GENDER_MAP,
    TARGET_COL,
    TEST_SIZE,
    RANDOM_STATE,
    LOW_CARDINALITY_CATS,
    HIGH_CARDINALITY_CATS,
    NUMERIC_COLS,
)


# ---------------------------------------------------------------------------
# 1.  Drop low-information columns
# ---------------------------------------------------------------------------
def drop_low_info_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop explicitly listed columns and any column with >50 % nulls."""
    # Explicit drop list
    to_drop = [c for c in COLS_TO_DROP if c in df.columns]
    df = df.drop(columns=to_drop)

    # Safety net: drop anything still >50 % missing
    high_null = df.columns[df.isna().mean() > 0.5].tolist()
    if high_null:
        df = df.drop(columns=high_null)

    return df


# ---------------------------------------------------------------------------
# 2.  Standardise Gender
# ---------------------------------------------------------------------------
def standardise_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Map freeform gender strings to Male | Female | Non-Binary | Other."""
    df = df.copy()
    df["gender"] = (
        df["gender"]
        .astype(str)
        .str.lower()
        .str.strip()
        .map(GENDER_MAP)
        .fillna("Other")
    )
    return df


# ---------------------------------------------------------------------------
# 3.  Clip Age outliers
# ---------------------------------------------------------------------------
def clip_age(df: pd.DataFrame, lower: int = 18, upper: int = 90) -> pd.DataFrame:
    """Set ages outside [lower, upper] to NaN; Pipeline will impute later."""
    df = df.copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df.loc[(df["age"] < lower) | (df["age"] > upper), "age"] = np.nan
    return df


# ---------------------------------------------------------------------------
# 4.  Consolidate Geography
# ---------------------------------------------------------------------------
def consolidate_geography(df: pd.DataFrame, min_country: int = 5, min_state: int = 3) -> pd.DataFrame:
    """Replace rare countries / states with 'Other'."""
    df = df.copy()
    for col in ("work_country", "resident_country"):
        if col in df.columns:
            counts = df[col].value_counts()
            rare = counts[counts < min_country].index.tolist()
            df[col] = df[col].replace(rare, "Other")

    for col in ("work_state", "resident_state"):
        if col in df.columns:
            counts = df[col].value_counts()
            rare = counts[counts < min_state].index.tolist()
            df[col] = df[col].replace(rare, "Other")

    return df


# ---------------------------------------------------------------------------
# 5.  Consolidate Company Size
# ---------------------------------------------------------------------------
def consolidate_company_size(df: pd.DataFrame) -> pd.DataFrame:
    """Map all company-size variations to canonical buckets."""
    df = df.copy()
    if "company_size" not in df.columns:
        return df

    df["company_size"] = (
        df["company_size"]
        .astype(str)
        .str.lower()
        .str.strip()
        .map(COMPANY_SIZE_MAP)
        .fillna("Unknown")
    )
    return df


# ---------------------------------------------------------------------------
# 6.  Binarise target
# ---------------------------------------------------------------------------
def binarise_target(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure treatment is binary 1/0.  Handles both Yes/No strings and pre-encoded 0/1."""
    df = df.copy()
    col = df[TARGET_COL]

    # Already numeric 0/1 — nothing to do
    if pd.api.types.is_numeric_dtype(col):
        df[TARGET_COL] = col.astype(int)
        return df

    # String Yes/No
    df[TARGET_COL] = col.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    return df


# ---------------------------------------------------------------------------
# 7.  Master cleaning function  (called by train.py)
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full offline cleaning pipeline in order."""
    df = drop_low_info_columns(df)
    df = standardise_gender(df)
    df = clip_age(df)
    df = consolidate_geography(df)
    df = consolidate_company_size(df)
    df = binarise_target(df)
    return df


# ---------------------------------------------------------------------------
# 8.  Split into features / target  +  train / test
# ---------------------------------------------------------------------------
def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """All columns except the target."""
    return [c for c in df.columns if c != TARGET_COL]


def split_data(df: pd.DataFrame):
    """Stratified 80/20 split.  Returns X_train, X_test, y_train, y_test."""
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test
