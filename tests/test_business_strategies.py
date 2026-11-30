
"""Tests for segment-specific marketing strategies."""

from itertools import product

import pandas as pd
import pytest

from src.business_strategies import (
    BusinessStrategyError,
    get_campaign_strategy,
    build_segment_strategies,
    run_business_strategies
)

from src.business_config import BUSINESS_OBJECTIVES

from src.prediction_explanation import (
    get_segment_recommendations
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
def test_all_behavior_combinations(income, spending):

    strategy = get_campaign_strategy(
        income, spending
    )

    assert strategy["focus"] in BUSINESS_OBJECTIVES

    assert strategy["campaign"]

    assert strategy["channel"]

    assert strategy["offer"]

    assert strategy["kpi"]

    assert strategy["kpi_formula"]

    assert strategy["measurement_status"] == "Not measured"

    expected = get_segment_recommendations(
        income, spending
    )

    assert strategy["strategies"] == expected["strategies"]

    assert strategy["objective"] == expected["objective"]


@pytest.mark.parametrize(
    "income,spending",
    [
        ("Invalid", "High"),
        ("High", "Invalid")
    ]
)
def test_invalid_behavior(income, spending):

    with pytest.raises(BusinessStrategyError):

        get_campaign_strategy(income, spending)


def test_strategy_independence():

    first = get_campaign_strategy("High", "High")

    first["strategies"].clear()

    second = get_campaign_strategy("High", "High")

    assert second["strategies"]


def test_invalid_insights():

    with pytest.raises(BusinessStrategyError):

        build_segment_strategies(pd.DataFrame())


def test_missing_insight_columns():

    with pytest.raises(BusinessStrategyError):

        build_segment_strategies(
            pd.DataFrame({"Cluster": [0]})
        )


def test_complete_workflow(dataset):

    result = run_business_strategies(dataset)

    assert result["status"] == "success"

    assert result["total_strategies"] == 3

    assert len(result["strategies"]) == 3

    assert len(result["strategy_table"]) == 3


def test_segment_name_consistency(dataset):

    result = run_business_strategies(dataset)

    expected = result["insights"][
        "segment_insights"
    ]["Segment Name"].tolist()

    actual = result[
        "strategy_table"
    ]["Segment Name"].tolist()

    assert actual == expected


def test_customer_coverage(dataset):

    result = run_business_strategies(dataset)

    assert result[
        "strategy_table"
    ]["Customers"].sum() == len(dataset)

    assert result[
        "strategy_summary"
    ]["Customers"].sum() == len(dataset)


def test_summary_percentages(dataset):

    result = run_business_strategies(dataset)

    assert result[
        "strategy_summary"
    ]["Percentage"].sum() == pytest.approx(
        100,
        abs=0.02
    )


def test_summary_segment_count(dataset):

    result = run_business_strategies(dataset)

    assert result[
        "strategy_summary"
    ]["Segments"].sum() == 3


def test_kpis_not_measured(dataset):

    result = run_business_strategies(dataset)

    assert (
        result["strategy_table"]["Measurement Status"]
        == "Not measured"
    ).all()


def test_disclaimer(dataset):

    result = run_business_strategies(dataset)

    assert "not proven" in result["strategy_disclaimer"]

    assert "not measured" in result["disclaimer"]


def test_dataset_not_modified(dataset):

    original = dataset.copy(deep=True)

    run_business_strategies(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original
    )


def test_reproducibility(dataset):

    first = run_business_strategies(dataset)

    second = run_business_strategies(dataset)

    pd.testing.assert_frame_equal(
        first["strategy_table"],
        second["strategy_table"]
    )

    assert first["strategies"] == second["strategies"]
