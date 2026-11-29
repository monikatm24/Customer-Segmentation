
"""
Machine learning preprocessing for SegmentIQ.

Responsibilities:
- Prepare numerical clustering features.
- Fit and apply StandardScaler.
- Preserve feature order.
- Transform new customer records.
- Restore scaled values to their original units.
- Generate preprocessing statistics.
"""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

from src.feature_selection import (
    prepare_feature_matrix
)

from src.ml_config import (
    DEFAULT_FEATURES,
    SUPPORTED_FEATURES,
    get_valid_cluster_range
)


# ========================================
# Custom preprocessing exception
# ========================================

class MLPreprocessingError(Exception):
    """Raised when ML preprocessing fails."""
    pass


# ========================================
# 1. Prepare training features
# ========================================

def prepare_training_features(
    df,
    features=None
):
    """
    Validate and prepare the selected training features.

    Returns a numerical DataFrame containing only
    the selected clustering features.
    """

    if not isinstance(df, pd.DataFrame):
        raise MLPreprocessingError(
            "Training data must be a pandas DataFrame."
        )

    if df.empty:
        raise MLPreprocessingError(
            "Training dataset cannot be empty."
        )

    if features is None:
        features = list(DEFAULT_FEATURES)

    if not isinstance(features, (list, tuple)):
        raise MLPreprocessingError(
            "Features must be provided as a list or tuple."
        )

    features = list(features)

    try:

        feature_matrix = prepare_feature_matrix(
            df,
            features
        )

        feature_matrix = feature_matrix.astype(
            float
        ).copy()

        if not np.isfinite(
            feature_matrix.to_numpy()
        ).all():

            raise MLPreprocessingError(
                "Training features contain non-finite values."
            )

        return feature_matrix

    except MLPreprocessingError:
        raise

    except (ValueError, TypeError, KeyError) as error:

        raise MLPreprocessingError(
            f"Feature preparation failed: {error}"
        ) from error


# ========================================
# 2. Validate numerical feature matrix
# ========================================

def validate_numeric_matrix(feature_matrix):
    """
    Validate a numerical feature matrix before scaling.
    """

    if not isinstance(
        feature_matrix,
        pd.DataFrame
    ):

        raise MLPreprocessingError(
            "Feature matrix must be a pandas DataFrame."
        )

    if feature_matrix.empty:

        raise MLPreprocessingError(
            "Feature matrix cannot be empty."
        )

    if feature_matrix.columns.duplicated().any():

        raise MLPreprocessingError(
            "Feature matrix contains duplicate columns."
        )

    if not all(
        pd.api.types.is_numeric_dtype(
            feature_matrix[column]
        )
        for column in feature_matrix.columns
    ):

        raise MLPreprocessingError(
            "All feature columns must be numerical."
        )

    try:

        values = feature_matrix.to_numpy(
            dtype=float
        )

    except (ValueError, TypeError) as error:

        raise MLPreprocessingError(
            "Feature matrix cannot be converted "
            "to numerical values."
        ) from error

    if not np.isfinite(values).all():

        raise MLPreprocessingError(
            "Feature matrix contains missing "
            "or non-finite values."
        )

    return True


# ========================================
# 3. Fit StandardScaler
# ========================================

def fit_feature_scaler(feature_matrix):
    """
    Fit StandardScaler using training features.

    Returns
    -------
    scaled_matrix : pandas.DataFrame
        Standardized training features.

    scaler : StandardScaler
        Fitted scaler for future transformations.
    """

    validate_numeric_matrix(
        feature_matrix
    )

    scaler = StandardScaler().set_output(transform="pandas")

    try:

        scaled_values = scaler.fit_transform(
            feature_matrix
        )

        if not np.isfinite(np.asarray(scaled_values)).all():

            raise MLPreprocessingError(
                "Scaling produced non-finite values."
            )

    except (ValueError, TypeError) as error:

        raise MLPreprocessingError(
            f"Feature scaling failed: {error}"
        ) from error

    scaled_matrix = pd.DataFrame(
        scaled_values,
        columns=feature_matrix.columns,
        index=feature_matrix.index
    )

    return scaled_matrix, scaler


# ========================================
# 4. Validate fitted scaler
# ========================================

def validate_fitted_scaler(scaler):
    """
    Ensure that the supplied scaler is fitted.
    """

    if not isinstance(
        scaler,
        StandardScaler
    ):

        raise MLPreprocessingError(
            "A StandardScaler instance is required."
        )

    try:

        check_is_fitted(scaler)

    except NotFittedError as error:

        raise MLPreprocessingError(
            "The feature scaler has not been fitted."
        ) from error

    if not hasattr(
        scaler,
        "feature_names_in_"
    ):

        raise MLPreprocessingError(
            "Scaler must be fitted using a DataFrame "
            "with named feature columns."
        )

    return True


# ========================================
# 5. Transform new feature records
# ========================================

def transform_features(
    feature_matrix,
    scaler
):
    """
    Transform customer features using an existing
    fitted StandardScaler.

    The scaler is not fitted again.
    """

    validate_fitted_scaler(scaler)

    validate_numeric_matrix(
        feature_matrix
    )

    expected_features = list(
        scaler.feature_names_in_
    )

    actual_features = list(
        feature_matrix.columns
    )

    if actual_features != expected_features:

        raise MLPreprocessingError(
            "Feature columns or feature order do not "
            "match the fitted scaler."
        )

    try:

        scaled_values = scaler.transform(
            feature_matrix
        )

    except (ValueError, TypeError) as error:

        raise MLPreprocessingError(
            f"Feature transformation failed: {error}"
        ) from error

    if not np.isfinite(np.asarray(scaled_values)).all():

        raise MLPreprocessingError(
            "Transformation produced non-finite values."
        )

    return pd.DataFrame(
        scaled_values,
        columns=expected_features,
        index=feature_matrix.index
    )


# ========================================
# 6. Restore original feature values
# ========================================

def inverse_transform_features(
    scaled_matrix,
    scaler
):
    """
    Convert standardized features back to
    their original measurement units.

    This will also be useful when displaying
    K-Means cluster centroids.
    """

    validate_fitted_scaler(scaler)

    validate_numeric_matrix(
        scaled_matrix
    )

    expected_features = list(
        scaler.feature_names_in_
    )

    if list(scaled_matrix.columns) != expected_features:

        raise MLPreprocessingError(
            "Scaled feature columns do not match "
            "the fitted scaler."
        )

    try:

        original_values = scaler.inverse_transform(
            scaled_matrix
        )

    except (ValueError, TypeError) as error:

        raise MLPreprocessingError(
            f"Inverse transformation failed: {error}"
        ) from error

    if not np.isfinite(original_values).all():

        raise MLPreprocessingError(
            "Inverse transformation produced "
            "non-finite values."
        )

    return pd.DataFrame(
        original_values,
        columns=expected_features,
        index=scaled_matrix.index
    )


# ========================================
# 7. Prepare new customer input
# ========================================

def prepare_prediction_features(
    customer_data,
    scaler
):
    """
    Prepare one new customer for prediction.

    Accepts a dictionary of customer feature values.
    Uses the feature order learned during training.

    Unlike training, prediction can use one record.
    """

    validate_fitted_scaler(scaler)

    if not isinstance(customer_data, dict):

        raise MLPreprocessingError(
            "Customer data must be a dictionary."
        )

    expected_features = list(
        scaler.feature_names_in_
    )

    missing_features = [
        feature
        for feature in expected_features
        if feature not in customer_data
    ]

    if missing_features:

        raise MLPreprocessingError(
            "Missing customer features: "
            + ", ".join(missing_features)
        )

    if not set(expected_features).issubset(
        SUPPORTED_FEATURES
    ):

        raise MLPreprocessingError(
            "The scaler contains unsupported "
            "customer features."
        )

    prepared_values = {}

    for feature in expected_features:

        raw_value = customer_data[feature]

        if isinstance(
            raw_value,
            (bool, np.bool_)
        ):

            raise MLPreprocessingError(
                f"{feature} must be a numerical value."
            )

        try:

            value = float(raw_value)

        except (ValueError, TypeError, OverflowError) as error:

            raise MLPreprocessingError(
                f"{feature} must be a numerical value."
            ) from error

        if not np.isfinite(value):

            raise MLPreprocessingError(
                f"{feature} must be a finite value."
            )

        if feature == "Age":

            if not 1 <= value <= 120:

                raise MLPreprocessingError(
                    "Age must be between 1 and 120."
                )

            if not value.is_integer():

                raise MLPreprocessingError(
                    "Age must be a whole number."
                )

        elif feature == "Annual Income (k$)":

            if value < 0:

                raise MLPreprocessingError(
                    "Annual income cannot be negative."
                )

        elif feature == "Spending Score (1-100)":

            if not 1 <= value <= 100:

                raise MLPreprocessingError(
                    "Spending score must be "
                    "between 1 and 100."
                )

        prepared_values[feature] = value

    feature_matrix = pd.DataFrame(
        [prepared_values],
        columns=expected_features,
        dtype=float
    )

    return feature_matrix


# ========================================
# 8. Generate scaling statistics
# ========================================

def get_scaling_statistics(
    original_matrix,
    scaled_matrix
):
    """
    Compare feature statistics before and after scaling.

    Population standard deviation is used to match
    StandardScaler's calculation.
    """

    validate_numeric_matrix(
        original_matrix
    )

    validate_numeric_matrix(
        scaled_matrix
    )

    if (
        original_matrix.shape != scaled_matrix.shape
        or list(original_matrix.columns)
        != list(scaled_matrix.columns)
        or not original_matrix.index.equals(
            scaled_matrix.index
        )
    ):

        raise MLPreprocessingError(
            "Original and scaled feature matrices "
            "must have matching shapes, columns and indexes."
        )

    statistics = []

    for feature in original_matrix.columns:

        statistics.append({

            "Feature": feature,

            "Original Mean": float(
                original_matrix[feature].mean()
            ),

            "Original Standard Deviation": float(
                original_matrix[feature].std(ddof=0)
            ),

            "Scaled Mean": float(
                scaled_matrix[feature].mean()
            ),

            "Scaled Standard Deviation": float(
                scaled_matrix[feature].std(ddof=0)
            ),

            "Original Minimum": float(
                original_matrix[feature].min()
            ),

            "Original Maximum": float(
                original_matrix[feature].max()
            ),

            "Scaled Minimum": float(
                scaled_matrix[feature].min()
            ),

            "Scaled Maximum": float(
                scaled_matrix[feature].max()
            )
        })

    return pd.DataFrame(
        statistics
    ).round(6)


# ========================================
# 9. Complete ML preprocessing workflow
# ========================================

def prepare_ml_data(
    df,
    features=None
):
    """
    Execute the complete ML preprocessing workflow.

    Returns a dictionary containing original features,
    scaled features, fitted scaler, scaling statistics
    and dataset-aware candidate cluster values.
    """

    feature_matrix = prepare_training_features(
        df,
        features
    )

    n_samples = int(
        len(feature_matrix)
    )

    n_unique_samples = int(
        len(feature_matrix.drop_duplicates())
    )

    try:

        candidate_clusters = get_valid_cluster_range(
            n_samples=n_samples,
            n_unique_samples=n_unique_samples
        )

    except ValueError as error:

        raise MLPreprocessingError(
            str(error)
        ) from error

    scaled_matrix, scaler = fit_feature_scaler(
        feature_matrix
    )

    statistics = get_scaling_statistics(
        feature_matrix,
        scaled_matrix
    )

    return {
        "features": list(
            feature_matrix.columns
        ),

        "original_matrix": feature_matrix,

        "scaled_matrix": scaled_matrix,

        "scaler": scaler,

        "scaling_statistics": statistics,

        "n_samples": n_samples,

        "n_features": int(
            feature_matrix.shape[1]
        ),

        "n_unique_samples": n_unique_samples,

        "candidate_clusters": candidate_clusters
    }
