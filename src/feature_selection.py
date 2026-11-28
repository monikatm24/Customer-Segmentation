
import numpy as np
import pandas as pd

from src.data_loader import (
    NUMERICAL_FEATURES,
    DEFAULT_CLUSTERING_FEATURES
)


# ========================================
# Feature selection exception
# ========================================

class FeatureSelectionError(Exception):
    """Raised when selected features are invalid."""
    pass


# ========================================
# Available clustering features
# ========================================

def get_available_features(df):
    """Return supported numerical features."""

    return [
        feature
        for feature in NUMERICAL_FEATURES
        if feature in df.columns
        and pd.api.types.is_numeric_dtype(
            df[feature]
        )
    ]


# ========================================
# Recommended features
# ========================================

def get_recommended_features(df):
    """Return recommended clustering features."""

    available = get_available_features(df)

    return [
        feature
        for feature in DEFAULT_CLUSTERING_FEATURES
        if feature in available
    ]


# ========================================
# Validate selected features
# ========================================

def validate_feature_selection(df, features):
    """Validate the selected clustering features."""

    errors = []

    available = get_available_features(df)

    if len(features) < 2:

        errors.append(
            "Select at least two clustering features."
        )

    if len(features) != len(set(features)):

        errors.append(
            "Duplicate features are not allowed."
        )

    unsupported = [
        feature
        for feature in features
        if feature not in available
    ]

    if unsupported:

        errors.append(
            "Unsupported features: "
            + ", ".join(unsupported)
        )

    if len(df) < 3:

        errors.append(
            "At least three customer records "
            "are required for clustering evaluation."
        )

    for feature in features:

        if feature not in available:
            continue

        values = df[feature]

        if values.isna().any():

            errors.append(
                f"{feature} contains missing values."
            )

        if not np.isfinite(
            values.to_numpy(dtype=float)
        ).all():

            errors.append(
                f"{feature} contains non-finite values."
            )

        if values.nunique() < 2:

            errors.append(
                f"{feature} has no variation."
            )

    return {
        "is_valid": len(errors) == 0,
        "selected_features": list(features),
        "feature_count": len(features),
        "errors": errors
    }


# ========================================
# Prepare feature matrix
# ========================================

def prepare_feature_matrix(df, features):
    """Extract validated numerical features."""

    validation = validate_feature_selection(
        df,
        features
    )

    if not validation["is_valid"]:

        raise FeatureSelectionError(
            " ".join(validation["errors"])
        )

    feature_matrix = (
        df.loc[:, features]
        .copy()
        .astype(float)
    )

    if len(feature_matrix.drop_duplicates()) < 3:

        raise FeatureSelectionError(
            "At least three distinct feature "
            "combinations are required."
        )

    return feature_matrix


# ========================================
# Feature statistics
# ========================================

def get_feature_statistics(df, features):
    """Calculate descriptive feature statistics."""

    matrix = prepare_feature_matrix(
        df,
        features
    )

    statistics = pd.DataFrame({
        "Feature": matrix.columns,
        "Minimum": matrix.min().values,
        "Maximum": matrix.max().values,
        "Mean": matrix.mean().values,
        "Median": matrix.median().values,
        "Std. Deviation": matrix.std().values
    })

    return statistics.round(2)
