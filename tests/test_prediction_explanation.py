
"""Tests for prediction explanations and recommendations."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.clustering import train_kmeans
from src.filters import get_dataset_signature

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN
)

from src.prediction_explanation import (
    PredictionExplanationError,
    get_segment_recommendations,
    build_customer_comparison,
    explain_feature_distances,
    build_prediction_explanation,
    run_prediction_explanation
)


FEATURES = [INCOME_COLUMN, SPENDING_COLUMN]


@pytest.fixture(scope="module")
def training_df():

    return pd.DataFrame({
        "CustomerID": range(1, 10),
        GENDER_COLUMN: ["Male", "Female", "Male"] * 3,
        AGE_COLUMN: [22, 24, 26, 35, 37, 39, 48, 50, 52],
        INCOME_COLUMN: [20, 22, 24, 60, 62, 64, 100, 102, 104],
        SPENDING_COLUMN: [20, 22, 24, 50, 52, 54, 80, 82, 84]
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
        AGE_COLUMN: 25,
        INCOME_COLUMN: 25,
        SPENDING_COLUMN: 28
    }


@pytest.fixture
def result(customer, trained, training_df):

    return run_prediction_explanation(
        customer,
        trained,
        training_df
    )


@pytest.mark.parametrize(
    "income,spending",
    list(product(
        ["Low", "Moderate", "High"],
        repeat=2
    ))
)
def test_all_behavior_recommendations(income, spending):

    recommendation = get_segment_recommendations(
        income, spending
    )

    assert recommendation["objective"]

    assert len(recommendation["strategies"]) == 3

    assert recommendation["type"] == (
        "Rule-based business suggestions"
    )


def test_invalid_behavior():

    with pytest.raises(PredictionExplanationError):

        get_segment_recommendations("Unknown", "High")


def test_recommendation_independence():

    first = get_segment_recommendations("High", "High")

    first["strategies"].clear()

    second = get_segment_recommendations("High", "High")

    assert len(second["strategies"]) == 3


def test_successful_explanation(result):

    assert result["status"] == "success"

    assert result["explanation"]["assignment_explanation"]


def test_segment_name_in_explanation(result):

    assert result["prediction"]["segment_name"] in (
        result["explanation"]["assignment_explanation"]
    )


def test_alternative_explanation(result):

    alternative = result[
        "distance_analysis"
    ]["summary"]["alternative_segment"]

    assert alternative in result[
        "explanation"
    ]["alternative_explanation"]


def test_segment_profile(result):

    customers = result[
        "prediction"
    ]["segment_details"]["segment_customers"]

    assert f"{customers} existing customers" in (
        result["explanation"]["segment_profile"]
    )


def test_customer_comparison(result):

    table = result["comparison_table"]

    assert table["Feature"].tolist() == FEATURES

    np.testing.assert_allclose(
        table["Difference"],
        table["Customer Value"] - table["Centroid Value"]
    )


def test_centroid_relationship(result):

    table = result["comparison_table"]

    assert table["Relationship"].tolist() == [
        "Above centroid",
        "Above centroid"
    ]


def test_equal_centroid(trained, training_df):

    result = run_prediction_explanation(
        {
            INCOME_COLUMN: 22,
            SPENDING_COLUMN: 22
        },
        trained,
        training_df
    )

    assert result[
        "comparison_table"
    ]["Relationship"].tolist() == [
        "Approximately equal",
        "Approximately equal"
    ]

    assert result[
        "explanation"
    ]["feature_explanation"]["largest_contributor"] is None


def test_largest_feature_contribution(result):

    table = result[
        "distance_analysis"
    ]["feature_distances"]

    expected = table.loc[
        table["Contribution (%)"].idxmax()
    ]

    explanation = result[
        "explanation"
    ]["feature_explanation"]

    assert explanation["largest_contributor"] == (
        expected["Feature"]
    )

    assert explanation[
        "contribution_percentage"
    ] == pytest.approx(
        expected["Contribution (%)"]
    )


def test_tie_explanation(result):

    analysis = result["distance_analysis"].copy()

    analysis["summary"] = {
        **analysis["summary"],
        "equidistant_centroids": True
    }

    explanation = build_prediction_explanation(analysis)

    assert "equidistant" in (
        explanation["alternative_explanation"]
    )


def test_outside_range_warning(trained, training_df):

    result = run_prediction_explanation(
        {
            INCOME_COLUMN: 150,
            SPENDING_COLUMN: 80
        },
        trained,
        training_df
    )

    assert result["prediction"]["outside_training_range"]

    assert len(result["explanation"]["warnings"]) >= 2


def test_missing_range_check(customer, trained):

    result = run_prediction_explanation(
        customer, trained
    )

    assert "Training range compatibility was not checked." in (
        result["explanation"]["warnings"]
    )


def test_recommendations_match_segment(result):

    segment = result["prediction"]["segment_details"]

    expected = get_segment_recommendations(
        segment["income_level"],
        segment["spending_level"]
    )

    assert result["recommendations"] == expected


def test_recommendation_disclaimer(result):

    assert "has not been measured" in (
        result["recommendations"]["disclaimer"]
    )


def test_prediction_limitations(result):

    limitations = result["explanation"]["limitations"]

    assert "Centroid distance is not prediction confidence." in (
        limitations
    )


def test_three_feature_explanation(customer, training_df):

    trained = train_kmeans(
        training_df,
        features=[AGE_COLUMN, *FEATURES],
        n_clusters=3
    )

    trained["status"] = "success"

    result = run_prediction_explanation(
        customer, trained
    )

    assert len(result["comparison_table"]) == 3

    assert result["explanation"]["used_features"] == [
        AGE_COLUMN, *FEATURES
    ]


def test_model_unchanged(customer, trained):

    original = trained["model"].cluster_centers_.copy()

    run_prediction_explanation(customer, trained)

    np.testing.assert_array_equal(
        original,
        trained["model"].cluster_centers_
    )
