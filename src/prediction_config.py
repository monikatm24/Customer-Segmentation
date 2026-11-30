
"""Configuration for customer segment prediction."""

from src.segmentation_config import (
    AGE_COLUMN,
    GENDER_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    CUSTOMER_ID_COLUMN
)

from src.ml_config import (
    SUPPORTED_FEATURES,
    DEFAULT_FEATURES
)


PREDICTION_METHOD = "Nearest Centroid"

PREDICTION_ALGORITHM = "K-Means Clustering"

PREDICTION_DISTANCE_METRIC = "Euclidean Distance"

PREDICTION_SCALING_METHOD = "StandardScaler"

PREDICTION_FEATURES = tuple(SUPPORTED_FEATURES)

DEFAULT_PREDICTION_FEATURES = tuple(DEFAULT_FEATURES)

EXCLUDED_PREDICTION_FEATURES = (
    CUSTOMER_ID_COLUMN,
    GENDER_COLUMN
)

SUPPORTED_GENDERS = (
    "Male",
    "Female",
    "Other",
    "Prefer not to say"
)

INPUT_RULES = {
    AGE_COLUMN: {
        "minimum": 1,
        "maximum": 120,
        "default": 30,
        "step": 1,
        "integer": True,
        "label": "Age (years)"
    },

    INCOME_COLUMN: {
        "minimum": 0.0,
        "maximum": None,
        "default": 50.0,
        "step": 1.0,
        "integer": False,
        "label": "Annual Income (k$)"
    },

    SPENDING_COLUMN: {
        "minimum": 1.0,
        "maximum": 100.0,
        "default": 50.0,
        "step": 1.0,
        "integer": False,
        "label": "Spending Score (1-100)"
    }
}

DISTANCE_DECIMAL_PLACES = 4

DISPLAY_DECIMAL_PLACES = 2

DEFAULT_GENDER = "Prefer not to say"

PREDICTION_DISCLAIMER = (
    "The predicted segment represents the nearest "
    "cluster in standardized feature space. "
    "It is not a classification probability."
)


class PredictionConfigError(ValueError):
    """Raised when prediction configuration is invalid."""


def validate_prediction_features(features):

    if not isinstance(features, (list, tuple)):

        raise PredictionConfigError(
            "Features must be a list or tuple."
        )

    if not 2 <= len(features) <= 3:

        raise PredictionConfigError(
            "Prediction requires two or three features."
        )

    if not all(
        isinstance(feature, str)
        for feature in features
    ):

        raise PredictionConfigError(
            "Feature names must be strings."
        )

    if len(set(features)) != len(features):

        raise PredictionConfigError(
            "Duplicate prediction features are not allowed."
        )

    for feature in features:

        if feature not in PREDICTION_FEATURES:

            raise PredictionConfigError(
                f"Unsupported prediction feature: {feature}"
            )

    # Preserve the fitted model's feature order.

    return list(features)


def get_input_rules(feature):

    if feature not in INPUT_RULES:

        raise PredictionConfigError(
            f"No input rules available for: {feature}"
        )

    return INPUT_RULES[feature].copy()


def get_prediction_form_config(features=None):

    if features is None:

        features = DEFAULT_PREDICTION_FEATURES

    validated = validate_prediction_features(features)

    return {
        "features": validated,

        "required_inputs": {
            feature: get_input_rules(feature)
            for feature in validated
        },

        "optional_inputs": {
            feature: get_input_rules(feature)
            for feature in PREDICTION_FEATURES
            if feature not in validated
        },

        "gender_options": list(SUPPORTED_GENDERS),

        "default_gender": DEFAULT_GENDER
    }


def get_prediction_configuration():

    return {
        "algorithm": PREDICTION_ALGORITHM,

        "method": PREDICTION_METHOD,

        "distance_metric": PREDICTION_DISTANCE_METRIC,

        "scaling_method": PREDICTION_SCALING_METHOD,

        "supported_features": list(PREDICTION_FEATURES),

        "default_features": list(
            DEFAULT_PREDICTION_FEATURES
        ),

        "excluded_features": list(
            EXCLUDED_PREDICTION_FEATURES
        ),

        "input_rules": {
            feature: rules.copy()
            for feature, rules in INPUT_RULES.items()
        },

        "supported_genders": list(SUPPORTED_GENDERS),

        "distance_decimal_places":
            DISTANCE_DECIMAL_PLACES,

        "display_decimal_places":
            DISPLAY_DECIMAL_PLACES,

        "requires_trained_model": True,

        "requires_retraining": False,

        "disclaimer": PREDICTION_DISCLAIMER
    }
