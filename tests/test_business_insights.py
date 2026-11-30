
"""Tests for the customer business insights engine."""

import pandas as pd
import pytest

from src.business_insights import (
    BusinessInsightsError,
    validate_business_dataset,
    get_business_overview,
    build_segment_insights,
    build_segment_rankings,
    describe_difference,
    build_customer_observations,
    build_business_highlights,
    run_business_insights
)


@pytest.fixture
def dataset():

    return pd.DataFrame({

        "CustomerID": range(1, 10),

        "Gender": [
            "Male", "Female", "Male",
            "Female", "Male", "Female",
            "Female", "Female", "Male"
        ],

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
        ],

        "Cluster": [
            0, 0, 0,
            1, 1, 1,
            2, 2, 2
        ]
    })


def test_valid_dataset(dataset):

    assert validate_business_dataset(dataset)


@pytest.mark.parametrize(
    "invalid",
    [None, [], pd.DataFrame()]
)
def test_invalid_dataset(invalid):

    with pytest.raises(BusinessInsightsError):

        validate_business_dataset(invalid)


@pytest.mark.parametrize(
    "column",
    [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
        "Gender",
        "Cluster"
    ]
)
def test_missing_columns(dataset, column):

    with pytest.raises(BusinessInsightsError):

        validate_business_dataset(
            dataset.drop(columns=[column])
        )


def test_business_overview(dataset):

    overview = get_business_overview(dataset)

    assert overview["total_customers"] == 9

    assert overview["total_segments"] == 3

    assert overview["average_age"] == 37

    assert overview["average_income"] == 62

    assert overview["average_spending"] == 52


def test_segment_insight_count(dataset):

    insights = build_segment_insights(dataset)

    assert len(insights) == 3


def test_customer_counts(dataset):

    insights = build_segment_insights(dataset)

    assert insights["Customers"].sum() == len(dataset)


def test_segment_percentages(dataset):

    insights = build_segment_insights(dataset)

    assert insights["Percentage"].sum() == pytest.approx(
        100,
        abs=0.02
    )


def test_segment_averages(dataset):

    insights = build_segment_insights(dataset)

    first = insights.iloc[0]

    assert first["Average Age"] == 24

    assert first["Average Income (k$)"] == 22

    assert first["Average Spending Score"] == 22


def test_segment_differences(dataset):

    insights = build_segment_insights(dataset)

    first = insights.iloc[0]

    assert first["Age Difference"] == -13

    assert first["Income Difference"] == -40

    assert first["Spending Difference"] == -30


def test_segment_names(dataset):

    insights = build_segment_insights(dataset)

    assert insights["Segment Name"].is_unique

    assert insights["Segment Name"].notna().all()


def test_dominant_gender(dataset):

    insights = build_segment_insights(dataset)

    first = insights.iloc[0]

    assert first["Dominant Gender"] == "Male"

    assert first["Dominant Gender Share"] == 66.67


def test_highest_income_segment(dataset):

    rankings = build_segment_rankings(
        build_segment_insights(dataset)
    )

    assert rankings[
        "highest_income_segment"
    ]["cluster_ids"] == [2]


def test_highest_spending_segment(dataset):

    rankings = build_segment_rankings(
        build_segment_insights(dataset)
    )

    assert rankings[
        "highest_spending_segment"
    ]["cluster_ids"] == [2]


def test_age_rankings(dataset):

    rankings = build_segment_rankings(
        build_segment_insights(dataset)
    )

    assert rankings[
        "youngest_segment"
    ]["cluster_ids"] == [0]

    assert rankings[
        "oldest_segment"
    ]["cluster_ids"] == [2]


def test_tied_rankings(dataset):

    rankings = build_segment_rankings(
        build_segment_insights(dataset)
    )

    largest = rankings["largest_segment"]

    assert largest["is_tied"]

    assert largest["cluster_ids"] == [0, 1, 2]


@pytest.mark.parametrize(
    "value,expected",
    [
        (10, "above"),
        (-10, "below"),
        (0, "approximately equal")
    ]
)
def test_difference_description(value, expected):

    description = describe_difference(
        value,
        "Average income",
        "k$"
    )

    assert expected in description


def test_customer_observations(dataset):

    observations = build_customer_observations(
        build_segment_insights(dataset)
    )

    assert len(observations) == 3

    assert all(
        len(item["observations"]) == 4
        for item in observations
    )


def test_business_highlights(dataset):

    rankings = build_segment_rankings(
        build_segment_insights(dataset)
    )

    highlights = build_business_highlights(rankings)

    assert len(highlights) == 5

    assert all(
        item["segments"]
        for item in highlights
    )


def test_complete_workflow(dataset):

    result = run_business_insights(dataset)

    assert result["status"] == "success"

    assert result["overview"]["total_customers"] == 9

    assert len(result["segment_insights"]) == 3

    assert len(result["observations"]) == 3

    assert len(result["highlights"]) == 5

    assert result["disclaimer"]


def test_dataset_not_modified(dataset):

    original = dataset.copy(deep=True)

    run_business_insights(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original
    )


def test_reproducible_insights(dataset):

    first = run_business_insights(dataset)

    second = run_business_insights(dataset)

    pd.testing.assert_frame_equal(
        first["segment_insights"],
        second["segment_insights"]
    )

    assert first["rankings"] == second["rankings"]


def test_business_limitations(dataset):

    result = run_business_insights(dataset)

    assert len(result["limitations"]) == 6

    assert "not measured" in result["disclaimer"]
