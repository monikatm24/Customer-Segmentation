
import numpy as np
import pandas as pd

from src.data_loader import standardize_columns

from src.validation import (
    validate_dataset,
    NUMERIC_RULES,
    VALID_GENDERS
)


# ========================================
# Custom cleaning exception
# ========================================

class DatasetCleaningError(Exception):
    """Raised when a dataset cannot be cleaned."""
    pass


# ========================================
# Normalize dataset values
# ========================================

def normalize_values(df):
    """Standardize text and numerical values."""

    df = df.copy()

    # Remove unnecessary whitespace.
    for column in df.columns:

        if not pd.api.types.is_numeric_dtype(
            df[column]
        ):

            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .replace("", pd.NA)
            )

    # Standardize gender capitalization.
    if "Gender" in df.columns:

        df["Gender"] = (
            df["Gender"]
            .astype("string")
            .str.lower()
            .replace({
                "male": "Male",
                "female": "Female",
                "other": "Other",
                "prefer not to say":
                    "Prefer not to say"
            })
        )

    # Convert numerical columns.
    for column in NUMERIC_RULES:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


# ========================================
# Identify invalid numerical records
# ========================================

def get_invalid_numeric_mask(df):
    """Identify rows with invalid numerical values."""

    invalid_mask = pd.Series(
        False,
        index=df.index
    )

    for column, rules in NUMERIC_RULES.items():

        if column not in df.columns:
            continue

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).astype(float)

        finite_mask = pd.Series(
            np.isfinite(values),
            index=df.index
        )

        column_invalid = ~finite_mask

        minimum = rules["minimum"]
        maximum = rules["maximum"]

        if minimum is not None:

            column_invalid |= (
                values < minimum
            )

        if maximum is not None:

            column_invalid |= (
                values > maximum
            )

        if rules["integer"]:

            finite_values = values.where(
                finite_mask
            )

            column_invalid |= (
                finite_mask
                & (finite_values % 1 != 0)
            )

        invalid_mask |= column_invalid

    return invalid_mask


# ========================================
# Complete dataset cleaning
# ========================================

def clean_dataset(df):
    """Clean customer data and return a report."""

    # Preserve the original DataFrame.
    cleaned_df = standardize_columns(df)

    initial_validation = validate_dataset(
        cleaned_df
    )

    if initial_validation["errors"]:

        raise DatasetCleaningError(
            " ".join(
                initial_validation["errors"]
            )
        )

    original_records = len(cleaned_df)

    # ------------------------------------
    # Step 1: Normalize values
    # ------------------------------------

    cleaned_df = normalize_values(
        cleaned_df
    )

    # ------------------------------------
    # Step 2: Remove missing values
    # ------------------------------------

    before = len(cleaned_df)

    cleaned_df = cleaned_df.dropna()

    missing_rows_removed = (
        before - len(cleaned_df)
    )

    # ------------------------------------
    # Step 3: Remove invalid values
    # ------------------------------------

    before = len(cleaned_df)

    invalid_numeric_mask = (
        get_invalid_numeric_mask(cleaned_df)
    )

    invalid_gender_mask = (
        ~cleaned_df["Gender"]
        .astype("string")
        .str.lower()
        .isin(VALID_GENDERS)
    )

    invalid_mask = (
        invalid_numeric_mask
        | invalid_gender_mask
    )

    cleaned_df = cleaned_df.loc[
        ~invalid_mask
    ].copy()

    invalid_rows_removed = (
        before - len(cleaned_df)
    )

    # ------------------------------------
    # Step 4: Remove exact duplicates
    # ------------------------------------

    before = len(cleaned_df)

    cleaned_df = (
        cleaned_df.drop_duplicates()
    )

    duplicate_rows_removed = (
        before - len(cleaned_df)
    )

    # ------------------------------------
    # Step 5: Remove conflicting IDs
    # ------------------------------------

    before = len(cleaned_df)

    cleaned_df = cleaned_df.drop_duplicates(
        subset=["CustomerID"],
        keep=False
    ).copy()

    duplicate_id_rows_removed = (
        before - len(cleaned_df)
    )

    # ------------------------------------
    # Step 6: Reset row index
    # ------------------------------------

    cleaned_df = cleaned_df.reset_index(
        drop=True
    )

    # ------------------------------------
    # Step 7: Final validation
    # ------------------------------------

    final_validation = validate_dataset(
        cleaned_df
    )

    if not final_validation["is_valid"]:

        messages = (
            final_validation["errors"]
            + final_validation["warnings"]
        )

        raise DatasetCleaningError(
            "Cleaning could not produce a valid "
            "dataset. " + " ".join(messages)
        )

    # ------------------------------------
    # Step 8: Generate cleaning report
    # ------------------------------------

    final_records = len(cleaned_df)

    total_removed = (
        original_records - final_records
    )

    retention_percentage = (
        final_records / original_records * 100
        if original_records > 0
        else 0
    )

    cleaning_report = {

        "original_records": original_records,

        "final_records": final_records,

        "missing_rows_removed":
            missing_rows_removed,

        "invalid_rows_removed":
            invalid_rows_removed,

        "duplicate_rows_removed":
            duplicate_rows_removed,

        "duplicate_id_rows_removed":
            duplicate_id_rows_removed,

        "total_rows_removed": total_removed,

        "retention_percentage": round(
            retention_percentage,
            2
        ),

        "initial_validation":
            initial_validation,

        "final_validation":
            final_validation
    }

    return cleaned_df, cleaning_report
