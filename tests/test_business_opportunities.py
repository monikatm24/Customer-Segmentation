
"""Tests for business opportunity prioritization."""

from itertools import product

import pandas as pd
import pytest

from src.business_config import BUSINESS_OPPORTUNITY_TYPES

from src.business_opportunities import (
    BusinessOpportunityError,
    get_opportunity_rule,
    calculate_opportunity_score,
    classify_priority,
    build_opportunity_table,
    run_business_opportunities
)


@pytest.fixture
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
        ],

        "Cluster": [
            0, 0, 0,
            1, 1, 1,
            2, 2, 2
        ]
    })


@pytest.mark.parametrize(
    "income,spending",
    list(product(
        ["Low", "Moderate", "High"],
        repeat=2
    ))
)
def test_opportunity_rules(income, spending):

    result = get_opportunity_rule(
        income,
        spending
    )

    assert result["opportunity"] in (
        BUSINESS_OPPORTUNITY_TYPES
    )

    assert result["suggested_action"]


@pytest.mark.parametrize(
    "share,income,spending,expected",
    [
        (0, "Low", "Low", 0),
        (50, "Moderate", "Moderate", 50),
        (100, "High", "High", 100),
        (25, "High", "Low", 40),
        (25, "High", "High", 70)
    ]
)
def test_score_calculation(
    share,
    income,
    spending,
    expected
):

    result = calculate_opportunity_score(
        share,
        income,
        spending
    )

    assert result["score"] == expected

    assert sum(
        result["components"].values()
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "score,expected",
    [
        (0, "Low"),
        (39.99, "Low"),
        (40, "Medium"),
        (69.99, "Medium"),
        (70, "High"),
        (100, "High")
    ]
)
def test_priority_thresholds(score, expected):

    assert classify_priority(score) == expected


@pytest.mark.parametrize(
    "value",
    [-1, 101, float("nan"), float("inf"), True]
)
def test_invalid_scores(value):

    with pytest.raises(BusinessOpportunityError):

        calculate_opportunity_score(
            value,
            "High",
            "High"
        )


def test_invalid_behavior():

    with pytest.raises(BusinessOpportunityError):

        get_opportunity_rule("Unknown", "High")


def test_invalid_insights():

    with pytest.raises(BusinessOpportunityError):

        build_opportunity_table(pd.DataFrame())


def test_complete_workflow(dataset):

    result = run_business_opportunities(dataset)

    assert result["status"] == "success"

    assert result["summary"]["total_opportunities"] == 3

    assert len(result["opportunity_table"]) == 3


def test_opportunity_ranking(dataset):

    result = run_business_opportunities(dataset)

    table = result["opportunity_table"]

    assert table[
        "Opportunity Score"
    ].is_monotonic_decreasing

    assert table["Rank"].tolist() == [1, 2, 3]

    assert table.iloc[0]["Cluster"] == 2


def test_priority_summary(dataset):

    result = run_business_opportunities(dataset)

    summary = result["priority_summary"]

    assert summary["Segments"].sum() == 3

    assert summary["Customers"].sum() == len(dataset)

    assert summary["Percentage"].sum() == pytest.approx(
        100,
        abs=0.02
    )


def test_priority_counts(dataset):

    result = run_business_opportunities(dataset)

    summary = result["summary"]

    assert (
        summary["high_priority"]
        + summary["medium_priority"]
        + summary["low_priority"]
    ) == 3


def test_tied_opportunities(dataset):

    result = run_business_opportunities(dataset)

    insights = result["strategy_results"][
        "insights"
    ]["segment_insights"].copy()

    insights["Income Level"] = "Moderate"

    insights["Spending Level"] = "Moderate"

    table = build_opportunity_table(insights)

    assert table["Rank"].tolist() == [1, 1, 1]


def test_dataset_not_modified(dataset):

    original = dataset.copy(deep=True)

    run_business_opportunities(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original
    )


def test_reproducibility(dataset):

    first = run_business_opportunities(dataset)

    second = run_business_opportunities(dataset)

    pd.testing.assert_frame_equal(
        first["opportunity_table"],
        second["opportunity_table"]
    )


def test_disclaimer(dataset):

    result = run_business_opportunities(dataset)

    assert "not probabilities" in (
        result["opportunity_disclaimer"]
    )
