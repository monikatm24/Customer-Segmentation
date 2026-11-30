
"""Tests for interactive prediction visualizations."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.clustering import train_kmeans
from src.filters import get_dataset_signature

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN
)

from src.prediction_visualization import (
    PredictionVisualizationError,
    create_centroid_distance_chart,
    create_feature_contribution_chart,
    export_prediction_chart_html,
    run_prediction_visualizations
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


@pytest.fixture(scope="module")
def result(trained, training_df):

    return run_prediction_visualizations(
        {
            AGE_COLUMN: 25,
            INCOME_COLUMN: 25,
            SPENDING_COLUMN: 28
        },
        trained,
        training_df
    )


def test_successful_visualization(result):

    assert result["status"] == "success"

    assert result["visualization_dimensions"] == 2


def test_chart_collection(result):

    assert set(result["charts"]) == {
        "customer_position",
        "centroid_distances",
        "centroid_comparison",
        "feature_contributions"
    }


@pytest.mark.parametrize(
    "chart_name",
    [
        "customer_position",
        "centroid_distances",
        "centroid_comparison",
        "feature_contributions"
    ]
)
def test_valid_plotly_figures(result, chart_name):

    figure = result["charts"][chart_name]

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0

    assert figure.to_json()


def test_new_customer_position(result):

    figure = result["charts"]["customer_position"]

    trace = next(
        trace for trace in figure.data
        if trace.name == "New Customer"
    )

    assert trace.type == "scatter"

    assert list(trace.x) == [25.0]

    assert list(trace.y) == [28.0]


def test_centroid_connection(result):

    figure = result["charts"]["customer_position"]

    trace = next(
        trace for trace in figure.data
        if trace.name == "Assigned Centroid Connection"
    )

    centroid = result["prediction"]["original_centroid"]

    assert trace.x[-1] == pytest.approx(
        centroid[INCOME_COLUMN]
    )

    assert trace.y[-1] == pytest.approx(
        centroid[SPENDING_COLUMN]
    )


def test_distance_chart_values(result):

    figure = result["charts"]["centroid_distances"]

    expected = result[
        "distance_analysis"
    ]["distance_table"]["Distance"]

    np.testing.assert_allclose(
        figure.data[0].x,
        expected
    )


def test_distance_chart_cluster_count(result):

    figure = result["charts"]["centroid_distances"]

    assert len(figure.data[0].x) == 3


def test_comparison_chart_values(result):

    figure = result["charts"]["centroid_comparison"]

    prediction = result["prediction"]

    np.testing.assert_allclose(
        figure.data[0].y,
        prediction["scaled_matrix"].iloc[0]
    )

    np.testing.assert_allclose(
        figure.data[1].y,
        list(prediction["scaled_centroid"].values())
    )


def test_feature_contribution_values(result):

    figure = result["charts"]["feature_contributions"]

    assert sum(figure.data[0].x) == pytest.approx(
        100.0
    )


def test_empty_distance_table():

    with pytest.raises(PredictionVisualizationError):

        create_centroid_distance_chart(pd.DataFrame())


def test_empty_feature_table():

    with pytest.raises(PredictionVisualizationError):

        create_feature_contribution_chart(pd.DataFrame())


def test_zero_contribution_chart():

    table = pd.DataFrame({
        "Feature": FEATURES,
        "Squared Difference": [0.0, 0.0],
        "Contribution (%)": [0.0, 0.0]
    })

    figure = create_feature_contribution_chart(table)

    assert sum(figure.data[0].x) == 0

    assert len(figure.layout.annotations) > 0


def test_html_export(result):

    html = export_prediction_chart_html(
        result["charts"]["customer_position"]
    )

    assert "<html>" in html

    assert "Plotly.newPlot" in html

    assert "New Customer" in html


def test_invalid_html_export():

    with pytest.raises(PredictionVisualizationError):

        export_prediction_chart_html(None)


def test_three_feature_visualization(
    customer,
    training_df
):

    trained = train_kmeans(
        training_df,
        features=[AGE_COLUMN, *FEATURES],
        n_clusters=3
    )

    trained["status"] = "success"

    result = run_prediction_visualizations(
        customer,
        trained
    )

    assert result["visualization_dimensions"] == 3

    figure = result["charts"]["customer_position"]

    trace = next(
        trace for trace in figure.data
        if trace.name == "New Customer"
    )

    assert trace.type == "scatter3d"

    assert list(trace.x) == [25.0]

    assert list(trace.y) == [25.0]

    assert list(trace.z) == [28.0]


def test_chart_configuration(result):

    assert result["chart_config"]["responsive"]

    assert result["chart_config"]["displaylogo"] is False


def test_visualization_note(result):

    assert "standardized" in result["visualization_note"]


def test_training_data_unchanged(
    customer,
    trained
):

    original = trained[
        "segmented_dataset"
    ].copy(deep=True)

    run_prediction_visualizations(
        customer,
        trained
    )

    pd.testing.assert_frame_equal(
        original,
        trained["segmented_dataset"]
    )
