
"""Tests for the customer prediction engine."""

import numpy as np
import pandas as pd
import pytest

from src.clustering import train_kmeans
from src.filters import get_dataset_signature
from src.segment_naming import run_segment_naming

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    CLUSTER_COLUMN,
    get_cluster_color
)

from src.prediction_engine import (
    PredictionEngineError,
    validate_prediction_model,
    validate_prediction_dataset,
    get_predicted_segment_details,
    run_customer_prediction
)


FEATURES = [
    INCOME_COLUMN,
    SPENDING_COLUMN
]


@pytest.fixture(scope="module")
def training_df():

    return pd.DataFrame({
        "CustomerID": range(1, 10),

        GENDER_COLUMN: [
            "Male", "Female", "Male",
            "Female", "Male", "Female",
            "Male", "Female", "Male"
        ],

        AGE_COLUMN: [
            22, 24, 26,
            35, 37, 39,
            48, 50, 52
        ],

        INCOME_COLUMN: [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104
        ],

        SPENDING_COLUMN: [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84
        ]
    })


@pytest.fixture(scope="module")
def trained(training_df):

    result = train_kmeans(
        training_df,
        features=FEATURES,
        n_clusters=3
    )

    result["status"] = "success"

    result["metadata"] = {
        "dataset_signature":
            get_dataset_signature(training_df)
    }

    return result


@pytest.fixture
def customer():

    return {
        AGE_COLUMN: 24,
        INCOME_COLUMN: 22,
        SPENDING_COLUMN: 22,
        GENDER_COLUMN: "Female"
    }


def test_valid_model(trained):

    assert validate_prediction_model(trained)


@pytest.mark.parametrize(
    "invalid_result",
    [
        None,
        {},
        {"status": "failed"},
        {"status": "success"}
    ]
)
def test_invalid_model(invalid_result):

    with pytest.raises(PredictionEngineError):

        validate_prediction_model(
            invalid_result
        )


def test_invalid_pipeline(trained):

    invalid = trained.copy()

    invalid["pipeline"] = None

    with pytest.raises(PredictionEngineError):

        validate_prediction_model(invalid)


def test_invalid_feature_order(trained):

    invalid = trained.copy()

    invalid["features"] = list(
        reversed(FEATURES)
    )

    with pytest.raises(PredictionEngineError):

        validate_prediction_model(invalid)


def test_missing_cluster_assignments(trained):

    invalid = trained.copy()

    invalid["segmented_dataset"] = trained[
        "segmented_dataset"
    ].drop(columns=CLUSTER_COLUMN)

    with pytest.raises(PredictionEngineError):

        validate_prediction_model(invalid)


def test_dataset_compatibility(
    trained,
    training_df
):

    assert validate_prediction_dataset(
        trained,
        training_df
    )


def test_stale_dataset(trained, training_df):

    changed = training_df.copy()

    changed.loc[0, AGE_COLUMN] = 30

    with pytest.raises(PredictionEngineError):

        validate_prediction_dataset(
            trained,
            changed
        )


def test_successful_prediction(
    customer,
    trained,
    training_df
):

    result = run_customer_prediction(
        customer,
        trained,
        training_df
    )

    assert result["status"] == "success"

    assert result["n_clusters"] == 3

    assert result["n_features"] == 2

    assert result["features"] == FEATURES


def test_prediction_matches_pipeline(
    customer,
    trained
):

    result = run_customer_prediction(
        customer,
        trained
    )

    expected = trained["pipeline"].predict(
        result["original_matrix"]
    )[0]

    assert result["cluster_id"] == expected


@pytest.mark.parametrize(
    "income,spending",
    [
        (22, 22),
        (62, 52),
        (102, 82)
    ]
)
def test_nearest_centroid(
    trained,
    income,
    spending
):

    customer = {
        INCOME_COLUMN: income,
        SPENDING_COLUMN: spending
    }

    result = run_customer_prediction(
        customer,
        trained
    )

    point = result[
        "scaled_matrix"
    ].to_numpy()[0]

    centers = trained["model"].cluster_centers_

    distances = np.linalg.norm(
        centers - point,
        axis=1
    )

    assert result["cluster_id"] == int(
        np.argmin(distances)
    )


def test_dynamic_segment_name(
    customer,
    trained
):

    result = run_customer_prediction(
        customer,
        trained
    )

    naming = run_segment_naming(
        trained["segmented_dataset"]
    )

    expected = naming["segment_mapping"][
        result["cluster_id"]
    ]

    assert result["segment_name"] == expected


def test_segment_population(
    customer,
    trained
):

    result = run_customer_prediction(
        customer,
        trained
    )

    details = result["segment_details"]

    assert details["segment_customers"] == 3

    assert details[
        "segment_percentage"
    ] == pytest.approx(33.33)


def test_segment_color(customer, trained):

    result = run_customer_prediction(
        customer,
        trained
    )

    assert result[
        "segment_details"
    ]["color"] == get_cluster_color(
        result["cluster_id"]
    )


def test_unknown_segment(trained):

    with pytest.raises(PredictionEngineError):

        get_predicted_segment_details(
            trained["segmented_dataset"],
            99
        )


def test_centroid_coordinates(customer, trained):

    result = run_customer_prediction(
        customer,
        trained
    )

    assert list(
        result["original_centroid"]
    ) == FEATURES

    assert list(
        result["scaled_centroid"]
    ) == FEATURES

    assert result[
        "original_centroid"
    ][INCOME_COLUMN] == pytest.approx(22)

    assert result[
        "original_centroid"
    ][SPENDING_COLUMN] == pytest.approx(22)


def test_outside_training_range(
    customer,
    trained,
    training_df
):

    customer[INCOME_COLUMN] = 150

    result = run_customer_prediction(
        customer,
        trained,
        training_df
    )

    assert result["status"] == "success"

    assert result["outside_training_range"]

    assert len(result["range_warnings"]) == 1


def test_gender_does_not_change_prediction(
    customer,
    trained
):

    first = run_customer_prediction(
        customer,
        trained
    )

    customer[GENDER_COLUMN] = "Male"

    second = run_customer_prediction(
        customer,
        trained
    )

    assert first["cluster_id"] == second["cluster_id"]


def test_unused_age_does_not_change_prediction(
    customer,
    trained
):

    first = run_customer_prediction(
        customer,
        trained
    )

    customer[AGE_COLUMN] = 80

    second = run_customer_prediction(
        customer,
        trained
    )

    assert first["cluster_id"] == second["cluster_id"]


def test_model_not_modified(customer, trained):

    model = trained["model"]

    scaler = trained["scaler"]

    original_centers = model.cluster_centers_.copy()

    original_mean = scaler.mean_.copy()

    original_labels = model.labels_.copy()

    run_customer_prediction(customer, trained)

    np.testing.assert_array_equal(
        model.cluster_centers_,
        original_centers
    )

    np.testing.assert_array_equal(
        scaler.mean_,
        original_mean
    )

    np.testing.assert_array_equal(
        model.labels_,
        original_labels
    )


def test_customer_records_not_modified(
    customer,
    trained
):

    original = trained[
        "segmented_dataset"
    ].copy(deep=True)

    run_customer_prediction(customer, trained)

    pd.testing.assert_frame_equal(
        original,
        trained["segmented_dataset"]
    )


def test_three_feature_prediction(
    customer,
    training_df
):

    features = [
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    trained = train_kmeans(
        training_df,
        features=features,
        n_clusters=3
    )

    trained["status"] = "success"

    result = run_customer_prediction(
        customer,
        trained
    )

    assert result["n_features"] == 3

    assert result["scaled_matrix"].shape == (1, 3)

    expected = trained["pipeline"].predict(
        result["original_matrix"]
    )[0]

    assert result["cluster_id"] == expected


def test_no_classification_probability(
    customer,
    trained
):

    result = run_customer_prediction(
        customer,
        trained
    )

    assert "probability" not in result

    assert "confidence" not in result

    assert "not a classification probability" in (
        result["disclaimer"]
    )
