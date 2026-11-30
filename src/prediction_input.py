
"""Customer input validation and prediction preparation."""

import math
from numbers import Real

import numpy as np
import pandas as pd

from src.prediction_config import (
    PREDICTION_FEATURES,
    DEFAULT_PREDICTION_FEATURES,
    SUPPORTED_GENDERS,
    DEFAULT_GENDER,
    validate_prediction_features,
    get_input_rules
)

from src.segmentation_config import (
    GENDER_COLUMN
)

from src.ml_preprocessing import (
    prepare_prediction_features,
    transform_features,
    validate_fitted_scaler
)


class PredictionInputError(ValueError):
    """Raised when customer input is invalid."""


# 1. Validate numerical input

def validate_numeric_input(value, feature):

    rules = get_input_rules(feature)

    if isinstance(value, (bool, np.bool_)):

        raise PredictionInputError(
            f"{feature} must be numerical."
        )

    if not isinstance(value, (Real, str)):

        raise PredictionInputError(
            f"{feature} must be numerical."
        )

    try:

        number = float(value)

    except (ValueError, TypeError, OverflowError):

        raise PredictionInputError(
            f"{feature} must be a valid number."
        )

    if not math.isfinite(number):

        raise PredictionInputError(
            f"{feature} must be finite."
        )

    minimum = rules["minimum"]

    maximum = rules["maximum"]

    if number < minimum:

        raise PredictionInputError(
            f"{feature} must be at least {minimum}."
        )

    if maximum is not None and number > maximum:

        raise PredictionInputError(
            f"{feature} cannot exceed {maximum}."
        )

    if rules["integer"]:

        if not number.is_integer():

            raise PredictionInputError(
                f"{feature} must be a whole number."
            )

        return int(number)

    return number


# 2. Validate optional gender

def validate_gender_input(value=None):

    if value is None:

        return DEFAULT_GENDER

    if not isinstance(value, str):

        raise PredictionInputError(
            "Gender must be text."
        )

    normalized = value.strip().casefold()

    for gender in SUPPORTED_GENDERS:

        if gender.casefold() == normalized:

            return gender

    raise PredictionInputError(
        f"Unsupported gender: {value}"
    )


# 3. Validate complete customer input

def validate_customer_input(
    customer_data,
    features=None
):

    if not isinstance(customer_data, dict):

        raise PredictionInputError(
            "Customer input must be a dictionary."
        )

    if features is None:

        features = DEFAULT_PREDICTION_FEATURES

    features = validate_prediction_features(features)

    missing = [
        feature
        for feature in features
        if feature not in customer_data
        or customer_data[feature] is None
    ]

    if missing:

        raise PredictionInputError(
            "Missing required features: "
            + ", ".join(missing)
        )

    validated = {}

    # Required model features

    for feature in features:

        validated[feature] = validate_numeric_input(
            customer_data[feature],
            feature
        )

    # Optional numerical information

    for feature in PREDICTION_FEATURES:

        if (
            feature not in features
            and feature in customer_data
            and customer_data[feature] is not None
        ):

            validated[feature] = validate_numeric_input(
                customer_data[feature],
                feature
            )

    validated[GENDER_COLUMN] = validate_gender_input(
        customer_data.get(GENDER_COLUMN)
    )

    return validated


# 4. Check training data ranges

def check_training_ranges(
    customer_data,
    training_df,
    features
):

    if (
        not isinstance(training_df, pd.DataFrame)
        or training_df.empty
    ):

        raise PredictionInputError(
            "Training dataset must not be empty."
        )

    features = validate_prediction_features(features)

    warnings = []

    for feature in features:

        if feature not in training_df.columns:

            raise PredictionInputError(
                f"Training feature missing: {feature}"
            )

        values = pd.to_numeric(
            training_df[feature],
            errors="coerce"
        ).to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise PredictionInputError(
                f"Invalid training values for {feature}."
            )

        minimum = float(values.min())

        maximum = float(values.max())

        value = validate_numeric_input(
            customer_data.get(feature),
            feature
        )

        if value < minimum or value > maximum:

            warnings.append({
                "feature": feature,
                "customer_value": value,
                "training_minimum": minimum,
                "training_maximum": maximum,
                "message": (
                    f"{feature} is outside the observed "
                    f"training range ({minimum:g} to "
                    f"{maximum:g})."
                )
            })

    return warnings


# 5. Prepare customer feature matrix

def prepare_customer_features(
    customer_data,
    features=None
):

    if features is None:

        features = DEFAULT_PREDICTION_FEATURES

    features = validate_prediction_features(features)

    validated = validate_customer_input(
        customer_data,
        features
    )

    return pd.DataFrame(
        [[validated[feature] for feature in features]],
        columns=features,
        dtype=float
    )


# 6. Complete input preparation pipeline

def run_prediction_input(
    customer_data,
    scaler,
    features=None,
    training_df=None
):

    validate_fitted_scaler(scaler)

    if not hasattr(scaler, "feature_names_in_"):

        raise PredictionInputError(
            "Scaler does not contain fitted feature names."
        )

    fitted_features = list(
        scaler.feature_names_in_
    )

    if features is None:

        features = fitted_features

    features = validate_prediction_features(features)

    if features != fitted_features:

        raise PredictionInputError(
            "Prediction features must match the "
            "fitted scaler's feature order."
        )

    validated = validate_customer_input(
        customer_data,
        features
    )

    original_matrix = prepare_prediction_features(
        validated,
        scaler
    )

    scaled_matrix = transform_features(
        original_matrix,
        scaler
    )

    warnings = []

    if training_df is not None:

        warnings = check_training_ranges(
            validated,
            training_df,
            features
        )

    return {
        "status": "success",

        "customer_data": validated,

        "features": features,

        "original_matrix": original_matrix,

        "scaled_matrix": scaled_matrix,

        "range_warnings": warnings,

        "range_check_performed":
            training_df is not None,

        "outside_training_range":
            bool(warnings),

        "n_features": len(features)
    }
