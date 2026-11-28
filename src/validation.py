
import numpy as np
import pandas as pd

from src.data_loader import EXPECTED_COLUMNS


# ========================================
# Validation configuration
# ========================================

NUMERIC_RULES = {
    "CustomerID": {
        "minimum": 1,
        "maximum": None,
        "integer": True
    },
    "Age": {
        "minimum": 1,
        "maximum": 120,
        "integer": True
    },
    "Annual Income (k$)": {
        "minimum": 0,
        "maximum": None,
        "integer": False
    },
    "Spending Score (1-100)": {
        "minimum": 1,
        "maximum": 100,
        "integer": False
    }
}

VALID_GENDERS = {
    "male",
    "female",
    "other",
    "prefer not to say"
}


# ========================================
# Missing column validation
# ========================================

def check_missing_columns(df):
    """Identify required columns that are missing."""

    return [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]


# ========================================
# Missing value validation
# ========================================

def check_missing_values(df):
    """Count missing and blank values in each column."""

    counts = {}

    for column in df.columns:

        values = df[column]

        blank_mask = (
            values.astype("string")
            .str.strip()
            .eq("")
            .fillna(False)
        )

        missing_mask = values.isna() | blank_mask

        counts[column] = int(missing_mask.sum())

    return counts


# ========================================
# Numerical value validation
# ========================================

def check_invalid_numeric_values(df):
    """Detect invalid numerical values."""

    invalid_counts = {}

    for column, rules in NUMERIC_RULES.items():

        if column not in df.columns:
            continue

        original = df[column]

        missing_mask = (
            original.isna()
            | original.astype("string")
            .str.strip()
            .eq("")
            .fillna(False)
        )

        numeric = pd.to_numeric(
            original,
            errors="coerce"
        ).astype(float)

        finite_mask = pd.Series(
            np.isfinite(numeric),
            index=df.index
        )

        invalid_mask = ~finite_mask

        minimum = rules["minimum"]
        maximum = rules["maximum"]

        if minimum is not None:
            invalid_mask |= numeric < minimum

        if maximum is not None:
            invalid_mask |= numeric > maximum

        if rules["integer"]:

            finite_values = numeric.where(finite_mask)

            invalid_mask |= (
                finite_mask
                & (finite_values % 1 != 0)
            )

        # Missing values are reported separately.
        invalid_mask &= ~missing_mask

        invalid_counts[column] = int(
            invalid_mask.sum()
        )

    return invalid_counts


# ========================================
# Gender validation
# ========================================

def check_invalid_gender(df):
    """Detect unsupported gender values."""

    if "Gender" not in df.columns:
        return 0

    gender = (
        df["Gender"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    present_mask = (
        gender.notna()
        & gender.ne("").fillna(False)
    )

    invalid_mask = (
        present_mask
        & ~gender.isin(VALID_GENDERS)
    )

    return int(invalid_mask.sum())


# ========================================
# Duplicate customer ID validation
# ========================================

def check_duplicate_customer_ids(df):
    """Count repeated customer identifiers."""

    if "CustomerID" not in df.columns:
        return 0

    customer_ids = pd.to_numeric(
        df["CustomerID"],
        errors="coerce"
    ).dropna()

    return int(
        customer_ids.duplicated().sum()
    )


# ========================================
# Complete dataset validation
# ========================================

def validate_dataset(df):
    """Perform all dataset quality checks."""

    missing_columns = check_missing_columns(df)

    missing_values = check_missing_values(df)

    invalid_numeric_values = (
        check_invalid_numeric_values(df)
    )

    invalid_gender = check_invalid_gender(df)

    duplicate_records = int(
        df.duplicated().sum()
    )

    duplicate_customer_ids = (
        check_duplicate_customer_ids(df)
    )

    total_missing = sum(
        missing_values.values()
    )

    total_invalid = (
        sum(invalid_numeric_values.values())
        + invalid_gender
    )

    errors = []
    warnings = []

    if df.empty:
        errors.append(
            "The dataset contains no customer records."
        )

    if missing_columns:

        errors.append(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    if total_missing > 0:

        warnings.append(
            f"Found {total_missing} missing values."
        )

    if duplicate_records > 0:

        warnings.append(
            f"Found {duplicate_records} duplicate records."
        )

    if duplicate_customer_ids > 0:

        warnings.append(
            f"Found {duplicate_customer_ids} "
            "repeated customer IDs."
        )

    if total_invalid > 0:

        warnings.append(
            f"Found {total_invalid} invalid values."
        )

    is_valid = (
        not errors
        and not warnings
    )

    return {
        "is_valid": is_valid,
        "total_records": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "missing_columns": missing_columns,
        "missing_values": missing_values,
        "total_missing_values": total_missing,
        "duplicate_records": duplicate_records,
        "duplicate_customer_ids": duplicate_customer_ids,
        "invalid_numeric_values": invalid_numeric_values,
        "invalid_gender_values": invalid_gender,
        "total_invalid_values": total_invalid,
        "errors": errors,
        "warnings": warnings
    }
