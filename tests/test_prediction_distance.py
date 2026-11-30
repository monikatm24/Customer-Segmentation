
"""Tests for centroid distance analysis."""

import numpy as np
import pandas as pd
import pytest

from src.clustering import train_kmeans

from src.filters import get_dataset_signature

from src.prediction_engine import run_customer_prediction

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN
)

from src.prediction_distance import (
    PredictionDistanceError,
    calculate_centroid_distances,
    build_distance_table,
    get_distance_summary,
    build_feature_distance_table,
    run_centroid_distance_analysis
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
def analysis(customer, trained, training_df):

    return run_centroid_distance_analysis(
        customer,
        trained,
        training_df
    )


def test_distances_match_euclidean(customer, trained):

    prediction = run_customer_prediction(
        customer, trained
    )

    matrix = prediction["scaled_matrix"]

    model = trained["model"]

    actual = calculate_centroid_distances(
        matrix, model
    )

    expected = np.linalg.norm(
        model.cluster_centers_ - matrix.to_numpy()[0],
        axis=1
    )

    np.testing.assert_allclose(
        actual, expected, atol=1e-7
    )


def test_distance_count(analysis):

    assert len(analysis["distance_table"]) == 3


def test_nonnegative_distances(analysis):

    assert (
        analysis["distance_table"]["Distance"] >= 0
    ).all()


def test_rank_order(analysis):

    table = analysis["distance_table"]

    assert table["Rank"].tolist() == [1, 2, 3]

    assert table["Distance"].is_monotonic_increasing


def test_nearest_matches_prediction(analysis):

    assert (
        analysis["summary"]["nearest_cluster"]
        == analysis["prediction"]["cluster_id"]
    )


def test_only_one_predicted_cluster(analysis):

    assert analysis[
        "distance_table"
    ]["Is Predicted"].sum() == 1


def test_alternative_cluster(analysis):

    summary = analysis["summary"]

    assert (
        summary["alternative_cluster"]
        != summary["nearest_cluster"]
    )

    assert (
        summary["alternative_distance"]
        >= summary["nearest_distance"]
    )


def test_distance_gap(analysis):

    summary = analysis["summary"]

    assert summary["distance_gap"] == pytest.approx(
        summary["alternative_distance"]
        - summary["nearest_distance"]
    )


def test_relative_gap(analysis):

    summary = analysis["summary"]

    assert 0 <= summary["relative_distance_gap"] <= 1

    assert summary["relative_distance_gap"] == pytest.approx(
        summary["distance_gap"]
        / summary["alternative_distance"]
    )


def test_feature_contributions(analysis):

    table = analysis["feature_distances"]

    assert table["Feature"].tolist() == FEATURES

    assert table["Contribution (%)"].sum() == pytest.approx(
        100.0
    )


def test_feature_distance_reconstruction(analysis):

    table = analysis["feature_distances"]

    distance = np.sqrt(
        table["Squared Difference"].sum()
    )

    assert distance == pytest.approx(
        analysis["summary"]["nearest_distance"],
        abs=1e-7
    )


def test_zero_feature_distance():

    matrix = pd.DataFrame(
        [[1.0, 2.0]],
        columns=FEATURES
    )

    centroid = {
        INCOME_COLUMN: 1.0,
        SPENDING_COLUMN: 2.0
    }

    table = build_feature_distance_table(
        matrix, centroid
    )

    assert table["Contribution (%)"].sum() == 0

    assert table["Squared Difference"].sum() == 0


def test_equidistant_centroids():

    table = build_distance_table(
        [1.0, 1.0, 3.0],
        {0: "A", 1: "B", 2: "C"},
        predicted_cluster=1
    )

    summary = get_distance_summary(table)

    assert summary["nearest_cluster"] == 1

    assert summary["equidistant_centroids"] is True

    assert summary["distance_gap"] == 0


def test_zero_distance_tie():

    table = build_distance_table(
        [0.0, 0.0],
        {0: "A", 1: "B"},
        predicted_cluster=0
    )

    summary = get_distance_summary(table)

    assert summary["relative_distance_gap"] == 0

    assert summary["equidistant_centroids"] is True


@pytest.mark.parametrize(
    "distances",
    [
        [],
        [1.0],
        [-1.0, 2.0],
        [float("nan"), 1.0],
        [float("inf"), 1.0]
    ]
)
def test_invalid_distances(distances):

    with pytest.raises(PredictionDistanceError):

        build_distance_table(
            distances,
            {0: "A", 1: "B"},
            predicted_cluster=0
        )


def test_invalid_segment_mapping():

    with pytest.raises(PredictionDistanceError):

        build_distance_table(
            [1.0, 2.0],
            {0: "A"},
            predicted_cluster=0
        )


def test_invalid_predicted_cluster():

    with pytest.raises(PredictionDistanceError):

        build_distance_table(
            [1.0, 2.0],
            {0: "A", 1: "B"},
            predicted_cluster=5
        )


def test_prediction_not_nearest():

    with pytest.raises(PredictionDistanceError):

        build_distance_table(
            [1.0, 2.0],
            {0: "A", 1: "B"},
            predicted_cluster=1
        )


def test_outside_training_range(trained, training_df):

    result = run_centroid_distance_analysis(
        {
            INCOME_COLUMN: 150,
            SPENDING_COLUMN: 80
        },
        trained,
        training_df
    )

    assert result["status"] == "success"

    assert result[
        "prediction"
    ]["outside_training_range"] is True


def test_three_feature_analysis(customer, training_df):

    trained = train_kmeans(
        training_df,
        features=[AGE_COLUMN, *FEATURES],
        n_clusters=3
    )

    trained["status"] = "success"

    result = run_centroid_distance_analysis(
        customer,
        trained
    )

    assert len(result["feature_distances"]) == 3


def test_model_unchanged(customer, trained):

    original = trained["model"].cluster_centers_.copy()

    run_centroid_distance_analysis(
        customer, trained
    )

    np.testing.assert_array_equal(
        original,
        trained["model"].cluster_centers_
    )


def test_analysis_metadata(analysis):

    assert analysis["status"] == "success"

    assert analysis["distance_metric"] == "Euclidean Distance"

    assert analysis["distance_space"] == (
        "Standardized feature space"
    )

    assert "confidence" not in analysis
