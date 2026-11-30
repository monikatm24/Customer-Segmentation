
"""Tests for interactive dashboard visualizations."""

import pandas as pd
import pytest
import plotly.graph_objects as go

from src.model_training import run_model_training

from src.dashboard_visualizations import (
    run_dashboard_visualizations,
    export_dashboard_chart_html
)


CHART_NAMES = [
    "gender_distribution",
    "age_distribution",
    "segment_distribution",
    "segment_positioning",
    "opportunity_ranking",
    "priority_distribution"
]


@pytest.fixture(scope="module")
def dataset():

    return pd.DataFrame({
        "CustomerID": range(1, 10),

        "Gender": ["Male", "Female", "Male"] * 3,

        "Age": [
            22, 24, 26,
            35, 37, 39,
            48, 50, 52
        ],

        "Annual Income (k$)": [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104
        ],

        "Spending Score (1-100)": [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84
        ]
    })


@pytest.fixture(scope="module")
def trained_model(dataset):

    return run_model_training(
        dataset,
        mode="manual",
        manual_k=3
    )


@pytest.fixture(scope="module")
def result(dataset, trained_model):

    return run_dashboard_visualizations(
        dataset,
        trained_model
    )


def test_empty_dashboard():

    result = run_dashboard_visualizations()

    assert result["state"] == "empty"

    assert result["total_charts"] == 0

    assert result["charts"] == {}


def test_dataset_only_dashboard(dataset):

    result = run_dashboard_visualizations(dataset)

    assert result["state"] == "dataset_ready"

    assert result["total_charts"] == 2

    assert set(result["charts"]) == {
        "gender_distribution",
        "age_distribution"
    }


def test_complete_dashboard(result):

    assert result["status"] == "success"

    assert result["state"] == "model_ready"

    assert result["total_charts"] == 6

    assert set(result["charts"]) == set(CHART_NAMES)


@pytest.mark.parametrize("name", CHART_NAMES)
def test_valid_charts(result, name):

    figure = result["charts"][name]

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0

    assert figure.layout.title.text


def test_gender_customer_coverage(result, dataset):

    figure = result["charts"]["gender_distribution"]

    assert sum(figure.data[0].values) == len(dataset)


def test_age_customer_coverage(result, dataset):

    figure = result["charts"]["age_distribution"]

    assert sum(figure.data[0].y) == len(dataset)


def test_segment_customer_coverage(result, dataset):

    figure = result["charts"]["segment_distribution"]

    assert sum(figure.data[0].values) == len(dataset)


def test_segment_positioning(result):

    figure = result["charts"]["segment_positioning"]

    assert sum(
        len(trace.x) for trace in figure.data
    ) == 3


def test_opportunity_scores(result):

    figure = result["charts"]["opportunity_ranking"]

    actual = [
        float(value)
        for trace in figure.data
        for value in trace.x
    ]

    expected = result["business_summary"][
        "opportunity_table"
    ]["Opportunity Score"].tolist()

    assert sorted(actual) == sorted(expected)


def test_priority_distribution(result):

    figure = result["charts"]["priority_distribution"]

    assert sum(
        sum(trace.y)
        for trace in figure.data
    ) == 3


def test_chart_export(result):

    html = export_dashboard_chart_html(
        result["charts"]["segment_distribution"]
    )

    assert "<html>" in html

    assert "Plotly.newPlot" in html


def test_chart_configuration(result):

    assert result["chart_config"]["displaylogo"] is False

    assert result["chart_config"]["responsive"] is True


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    result = run_dashboard_visualizations(
        modified,
        trained_model
    )

    assert result["state"] == "dataset_ready"

    assert result["total_charts"] == 2

    assert "segment_distribution" not in result["charts"]


def test_dataset_not_modified(dataset, trained_model):

    original = dataset.copy(deep=True)

    run_dashboard_visualizations(
        dataset,
        trained_model
    )

    pd.testing.assert_frame_equal(
        dataset,
        original
    )
