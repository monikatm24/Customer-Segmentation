
import csv
from pathlib import Path

import pandas as pd
import streamlit as st


# ========================================
# Dataset configuration
# ========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATASET_PATH = (
    BASE_DIR / "data" / "Mall_Customers.csv"
)

EXPECTED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

NUMERICAL_FEATURES = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

DEFAULT_CLUSTERING_FEATURES = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


# ========================================
# Custom dataset exception
# ========================================

class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded."""
    pass


# ========================================
# Standardize column names
# ========================================

def standardize_columns(df):
    """Standardize known column naming variations."""

    df = df.copy()

    df.columns = df.columns.str.strip()

    column_mapping = {
        "SpendingScore (1-100)": "Spending Score (1-100)",
        "AnnualIncome (k$)": "Annual Income (k$)",
        "Customer ID": "CustomerID"
    }

    df = df.rename(columns=column_mapping)

    if df.columns.duplicated().any():
        raise DatasetLoadError(
            "Duplicate column names found after standardization."
        )

    return df


# ========================================
# Read CSV dataset
# ========================================


def validate_csv_headers(source):
    """Reject duplicate or empty CSV column names."""

    if hasattr(source, "read"):
        source.seek(0)

        try:
            content = source.readline()

            if isinstance(content, bytes):
                content = content.decode("utf-8-sig")

            header = next(csv.reader([content], strict=True), [])

        finally:
            source.seek(0)

    else:
        with open(
            source,
            encoding="utf-8-sig",
            newline=""
        ) as file:
            header = next(csv.reader(file, strict=True), [])

    columns = [
        column.lstrip("\ufeff").strip()
        for column in header
    ]

    if not columns:
        raise DatasetLoadError("The CSV file is empty.")

    if any(not column for column in columns):
        raise DatasetLoadError(
            "CSV contains empty column names."
        )

    if len(columns) != len(set(columns)):
        raise DatasetLoadError(
            "Duplicate column names found in CSV header."
        )


def load_csv(source):
    """Load a CSV file from a path or file-like object."""

    try:

        if hasattr(source, "seek"):
            source.seek(0)

        validate_csv_headers(source)

        df = pd.read_csv(
            source,
            encoding="utf-8-sig"
        )

        if df.empty:
            raise DatasetLoadError(
                "The dataset contains no customer records."
            )

        df = standardize_columns(df)

        return df

    except FileNotFoundError as error:

        raise DatasetLoadError(
            "Dataset file could not be found."
        ) from error

    except pd.errors.EmptyDataError as error:

        raise DatasetLoadError(
            "The CSV file is empty."
        ) from error

    except (pd.errors.ParserError, csv.Error) as error:

        raise DatasetLoadError(
            "The CSV file has an invalid format."
        ) from error

    except UnicodeDecodeError as error:

        raise DatasetLoadError(
            "Unable to read the file. Please use UTF-8 encoding."
        ) from error

    except OSError as error:

        raise DatasetLoadError(
            f"Unable to access the dataset: {error}"
        ) from error


# ========================================
# Cached default dataset loader
# ========================================

@st.cache_data(show_spinner=False)
def _load_cached_dataset(file_path, modified_time):
    """Cache the dataset until the file changes."""

    return load_csv(file_path)


def load_default_dataset():
    """Load the default Mall Customers dataset."""

    if not DEFAULT_DATASET_PATH.is_file():

        raise DatasetLoadError(
            f"Default dataset not found: "
            f"{DEFAULT_DATASET_PATH}"
        )

    return _load_cached_dataset(
        str(DEFAULT_DATASET_PATH),
        DEFAULT_DATASET_PATH.stat().st_mtime_ns
    )


# ========================================
# Dataset metadata
# ========================================

def get_dataset_metadata(df):
    """Return basic information about a dataset."""

    return {
        "total_records": int(df.shape[0]),

        "total_columns": int(df.shape[1]),

        "column_names": df.columns.tolist(),

        "missing_values": int(
            df.isna().sum().sum()
        ),

        "duplicate_records": int(
            df.duplicated().sum()
        ),

        "numerical_columns": df.select_dtypes(
            include="number"
        ).columns.tolist(),

        "categorical_columns": df.select_dtypes(
            exclude="number"
        ).columns.tolist(),

        "memory_usage_kb": round(
            df.memory_usage(deep=True).sum() / 1024,
            2
        )
    }
