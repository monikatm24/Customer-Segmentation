
"""Tests for customer prediction configuration."""

import pytest

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    CUSTOMER_ID_COLUMN
)

from src.prediction_config import (
    PredictionConfigError,
    PREDICTION_FEATURES,
    DEFAULT_PREDICTION_FEATURES,
    validate_prediction_features,
    get_input_rules,
    get_prediction_form_config,
    get_prediction_configuration
)


def test_supported_features():

    assert set(PREDICTION_FEATURES) == {
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    }


def test_default_features():

    assert DEFAULT_PREDICTION_FEATURES == (
        INCOME_COLUMN,
        SPENDING_COLUMN
    )


@pytest.mark.parametrize(
    "features",
    [
        [INCOME_COLUMN, SPENDING_COLUMN],
        [AGE_COLUMN, INCOME_COLUMN],
        [AGE_COLUMN, SPENDING_COLUMN],
        [AGE_COLUMN, INCOME_COLUMN, SPENDING_COLUMN]
    ]
)
def test_valid_features(features):

    assert validate_prediction_features(
        features
    ) == features


@pytest.mark.parametrize(
    "features",
    [
        None,
        [],
        [AGE_COLUMN],
        [AGE_COLUMN, AGE_COLUMN],
        [AGE_COLUMN, CUSTOMER_ID_COLUMN],
        [AGE_COLUMN, GENDER_COLUMN],
        [AGE_COLUMN, "Unknown"],
        [AGE_COLUMN, 123],
        [AGE_COLUMN, INCOME_COLUMN,
         SPENDING_COLUMN, GENDER_COLUMN]
    ]
)
def test_invalid_features(features):

    with pytest.raises(PredictionConfigError):

        validate_prediction_features(features)


def test_feature_order_preserved():

    features = [
        SPENDING_COLUMN,
        AGE_COLUMN,
        INCOME_COLUMN
    ]

    assert validate_prediction_features(
        features
    ) == features


def test_age_rules():

    rules = get_input_rules(AGE_COLUMN)

    assert rules["minimum"] == 1

    assert rules["maximum"] == 120

    assert rules["integer"] is True


def test_income_rules():

    rules = get_input_rules(INCOME_COLUMN)

    assert rules["minimum"] == 0

    assert rules["maximum"] is None


def test_spending_rules():

    rules = get_input_rules(SPENDING_COLUMN)

    assert rules["minimum"] == 1

    assert rules["maximum"] == 100


def test_invalid_input_rules():

    with pytest.raises(PredictionConfigError):

        get_input_rules("Unknown")


def test_default_form_configuration():

    config = get_prediction_form_config()

    assert list(config["required_inputs"]) == [
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    assert AGE_COLUMN in config["optional_inputs"]


def test_three_feature_form():

    config = get_prediction_form_config([
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ])

    assert len(config["required_inputs"]) == 3

    assert config["optional_inputs"] == {}


def test_gender_options():

    config = get_prediction_form_config()

    assert len(config["gender_options"]) == 4

    assert config["default_gender"] in (
        config["gender_options"]
    )


def test_configuration_copies():

    rules = get_input_rules(AGE_COLUMN)

    rules["minimum"] = -100

    assert get_input_rules(
        AGE_COLUMN
    )["minimum"] == 1


def test_prediction_configuration():

    config = get_prediction_configuration()

    assert config["algorithm"] == "K-Means Clustering"

    assert config["scaling_method"] == "StandardScaler"

    assert config["requires_trained_model"] is True

    assert config["requires_retraining"] is False


def test_configuration_independence():

    config = get_prediction_configuration()

    config["input_rules"][AGE_COLUMN]["minimum"] = -1

    updated = get_prediction_configuration()

    assert updated["input_rules"][
        AGE_COLUMN
    ]["minimum"] == 1


def test_excluded_features():

    config = get_prediction_configuration()

    assert CUSTOMER_ID_COLUMN in (
        config["excluded_features"]
    )

    assert GENDER_COLUMN in (
        config["excluded_features"]
    )
