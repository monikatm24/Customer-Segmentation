
"""Tests for interactive business visualizations."""

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from src.business_visualizations import (
    run_business_visualizations,
    export_business_chart_html
)


CHART_NAMES = [
    "segment_comparison",
    "segment_differences",
    "marketing_focus",
    "opportunity_ranking",
    "priority_distribution",
    "score_breakdown"
]


@pytest.fixture(scope="module")
def dataset():

    return pd.DataFrame({
        "CustomerID": range(1, 10),
        "Gender": ["Male", "Female", "Male"] * 3,
        "Age": [22, 24, 26, 35, 37, 39, 48, 50, 52],
        "Annual Income (k$)": [
            20, 22, 24, 60, 62, 64, 100, 102, 104
        ],
        "Spending Score (1-100)": [
            20, 22, 24, 50, 52, 54, 80, 82, 84
        ],
        "Cluster": [0, 0, 0, 1, 1, 1, 2, 2, 2]
    })


@pytest.fixture(scope="module")
def result(dataset):

    return run_business_visualizations(dataset)


def test_complete_workflow(result):

    assert result["status"] == "success"

    assert result["total_charts"] == 6

    assert set(result["charts"]) == set(CHART_NAMES)


@pytest.mark.parametrize("name", CHART_NAMES)
def test_valid_charts(result, name):

    figure = result["charts"][name]

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0

    assert figure.layout.title.text


def test_segment_comparison(result):

    figure = result["charts"]["segment_comparison"]

    assert sum(
        len(trace.x) for trace in figure.data
    ) == 3


def test_segment_differences(result):

    figure = result["charts"]["segment_differences"]

    assert len(figure.data) == 2

    assert figure.data[1].yaxis == "y2"


def test_marketing_coverage(result):

    figure = result["charts"]["marketing_focus"]

    assert sum(figure.data[0].x) == 9


def test_opportunity_ranking(result):

    figure = result["charts"]["opportunity_ranking"]

    scores = [
        float(value)
        for trace in figure.data
        for value in trace.x
    ]

    expected = result[
        "opportunity_table"
    ]["Opportunity Score"].tolist()

    assert sorted(scores) == sorted(expected)


def test_priority_distribution(result):

    figure = result["charts"]["priority_distribution"]

    assert sum(figure.data[0].values) == 3


def test_score_breakdown(result):

    figure = result["charts"]["score_breakdown"]

    assert len(figure.data) == 3

    totals = np.sum(
        [list(trace.x) for trace in figure.data],
        axis=0
    )

    expected = result[
        "opportunity_table"
    ]["Opportunity Score"].to_numpy()

    np.testing.assert_allclose(
        totals,
        expected,
        atol=0.02
    )


def test_chart_export(result):

    html = export_business_chart_html(
        result["charts"]["opportunity_ranking"]
    )

    assert "<html>" in html

    assert "Plotly.newPlot" in html


def test_chart_configuration(result):

    assert result["chart_config"]["displaylogo"] is False

    assert result["chart_config"]["responsive"] is True


def test_dataset_not_modified(dataset):

    original = dataset.copy(deep=True)

    run_business_visualizations(dataset)

    pd.testing.assert_frame_equal(dataset, original)


def test_visualization_disclaimer(result):

    assert "heuristic" in result["visualization_note"]

    assert "not probabilities" in (
        result["opportunity_disclaimer"]
    )
