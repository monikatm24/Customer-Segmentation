
"""Tests for customer prediction input preparation."""

import numpy as np
import pandas as pd
import pytest

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN
)

from src.ml_preprocessing import (
    fit_feature_scaler
)

from src.prediction_input import (
    PredictionInputError,
    validate_numeric_input,
    validate_gender_input,
    validate_customer_input,
    check_training_ranges,
    prepare_customer_features,
    run_prediction_input
)


FEATURES = [
    INCOME_COLUMN,
    SPENDING_COLUMN
]


@pytest.fixture
def training_df():

    return pd.DataFrame({
        AGE_COLUMN: [20, 30, 40, 50, 60],
        INCOME_COLUMN: [20, 40, 60, 80, 100],
        SPENDING_COLUMN: [10, 30, 50, 70, 90]
    })


@pytest.fixture
def customer():

    return {
        AGE_COLUMN: 35,
        INCOME_COLUMN: 60,
        SPENDING_COLUMN: 50,
        GENDER_COLUMN: "Female"
    }


@pytest.fixture
def scaler(training_df):

    _, fitted_scaler = fit_feature_scaler(
        training_df[FEATURES].astype(float)
    )

    return fitted_scaler


# Numerical validation

@pytest.mark.parametrize(
    "feature,value,expected",
    [
        (AGE_COLUMN, 30, 30),
        (AGE_COLUMN, "30", 30),
        (AGE_COLUMN, 1, 1),
        (AGE_COLUMN, 120, 120),
        (INCOME_COLUMN, 0, 0.0),
        (INCOME_COLUMN, "75.5", 75.5),
        (SPENDING_COLUMN, 1, 1.0),
        (SPENDING_COLUMN, 100, 100.0)
    ]
)
def test_valid_numeric_inputs(
    feature,
    value,
    expected
):

    assert validate_numeric_input(
        value, feature
    ) == expected


@pytest.mark.parametrize(
    "feature,value",
    [
        (AGE_COLUMN, 0),
        (AGE_COLUMN, 121),
        (AGE_COLUMN, 25.5),
        (INCOME_COLUMN, -1),
        (SPENDING_COLUMN, 0),
        (SPENDING_COLUMN, 101),
        (INCOME_COLUMN, float("nan")),
        (INCOME_COLUMN, float("inf")),
        (INCOME_COLUMN, True),
        (INCOME_COLUMN, "abc"),
        (INCOME_COLUMN, ""),
        (INCOME_COLUMN, None)
    ]
)
def test_invalid_numeric_inputs(feature, value):

    with pytest.raises(PredictionInputError):

        validate_numeric_input(value, feature)


# Gender validation

@pytest.mark.parametrize(
    "value,expected",
    [
        ("female", "Female"),
        (" MALE ", "Male"),
        ("Other", "Other"),
        (None, "Prefer not to say")
    ]
)
def test_gender_validation(value, expected):

    assert validate_gender_input(value) == expected


def test_invalid_gender():

    with pytest.raises(PredictionInputError):

        validate_gender_input("Unknown")


# Complete customer validation

def test_valid_customer(customer):

    result = validate_customer_input(
        customer, FEATURES
    )

    assert result[INCOME_COLUMN] == 60

    assert result[SPENDING_COLUMN] == 50

    assert result[AGE_COLUMN] == 35

    assert result[GENDER_COLUMN] == "Female"


def test_missing_required_feature(customer):

    del customer[INCOME_COLUMN]

    with pytest.raises(PredictionInputError):

        validate_customer_input(customer, FEATURES)


def test_optional_age_not_required(customer):

    del customer[AGE_COLUMN]

    result = validate_customer_input(
        customer, FEATURES
    )

    assert AGE_COLUMN not in result


def test_age_required_for_three_features(customer):

    del customer[AGE_COLUMN]

    with pytest.raises(PredictionInputError):

        validate_customer_input(
            customer,
            [AGE_COLUMN, *FEATURES]
        )


def test_invalid_optional_age(customer):

    customer[AGE_COLUMN] = -10

    with pytest.raises(PredictionInputError):

        validate_customer_input(customer, FEATURES)


def test_invalid_customer_type():

    with pytest.raises(PredictionInputError):

        validate_customer_input([30, 60, 50])


# Feature preparation

def test_feature_matrix(customer):

    matrix = prepare_customer_features(
        customer, FEATURES
    )

    assert matrix.shape == (1, 2)

    assert matrix.columns.tolist() == FEATURES

    assert matrix.iloc[0].tolist() == [
        60.0, 50.0
    ]


def test_feature_order(customer):

    features = [
        SPENDING_COLUMN,
        AGE_COLUMN,
        INCOME_COLUMN
    ]

    matrix = prepare_customer_features(
        customer, features
    )

    assert matrix.columns.tolist() == features

    assert matrix.iloc[0].tolist() == [
        50.0, 35.0, 60.0
    ]


# Training range checks

def test_within_training_range(
    customer,
    training_df
):

    warnings = check_training_ranges(
        customer, training_df, FEATURES
    )

    assert warnings == []


def test_outside_training_range(
    customer,
    training_df
):

    customer[INCOME_COLUMN] = 150

    warnings = check_training_ranges(
        customer, training_df, FEATURES
    )

    assert len(warnings) == 1

    assert warnings[0]["feature"] == INCOME_COLUMN

    assert warnings[0]["training_maximum"] == 100


# Complete input pipeline

def test_prediction_input_pipeline(
    customer,
    scaler,
    training_df
):

    result = run_prediction_input(
        customer,
        scaler,
        training_df=training_df
    )

    assert result["status"] == "success"

    assert result["features"] == FEATURES

    assert result["n_features"] == 2

    assert result["original_matrix"].shape == (1, 2)

    assert result["scaled_matrix"].shape == (1, 2)

    assert result["outside_training_range"] is False

    np.testing.assert_allclose(
        result["scaled_matrix"].to_numpy(),
        [[0.0, 0.0]],
        atol=1e-10
    )


def test_scaling_matches_fitted_scaler(
    customer,
    scaler
):

    customer[INCOME_COLUMN] = 80

    result = run_prediction_input(
        customer, scaler
    )

    expected = scaler.transform(
        result["original_matrix"]
    )

    np.testing.assert_allclose(
        result["scaled_matrix"],
        expected
    )


def test_mismatched_feature_order(customer, scaler):

    with pytest.raises(PredictionInputError):

        run_prediction_input(
            customer,
            scaler,
            features=list(reversed(FEATURES))
        )


def test_scaler_not_refitted(customer, scaler):

    original_mean = scaler.mean_.copy()

    original_scale = scaler.scale_.copy()

    run_prediction_input(customer, scaler)

    np.testing.assert_array_equal(
        scaler.mean_, original_mean
    )

    np.testing.assert_array_equal(
        scaler.scale_, original_scale
    )


def test_outside_range_pipeline(
    customer,
    scaler,
    training_df
):

    customer[INCOME_COLUMN] = 150

    result = run_prediction_input(
        customer,
        scaler,
        training_df=training_df
    )

    assert result["status"] == "success"

    assert result["outside_training_range"] is True

    assert len(result["range_warnings"]) == 1


def test_three_feature_pipeline(customer, training_df):

    features = [
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    _, scaler = fit_feature_scaler(
        training_df[features].astype(float)
    )

    result = run_prediction_input(
        customer, scaler
    )

    assert result["n_features"] == 3

    assert result["scaled_matrix"].shape == (1, 3)


def test_customer_input_unchanged(customer, scaler):

    original = customer.copy()

    run_prediction_input(customer, scaler)

    assert customer == original


def test_range_check_not_performed(customer, scaler):

    result = run_prediction_input(
        customer, scaler
    )

    assert result["range_check_performed"] is False
