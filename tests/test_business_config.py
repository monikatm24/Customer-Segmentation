
"""Tests for Business Intelligence configuration."""

from itertools import product

import pytest

from src.business_config import (
    BUSINESS_METRICS,
    BUSINESS_OBJECTIVES,
    BUSINESS_LIMITATIONS,
    BUSINESS_DISCLAIMER,
    SUPPORTED_ANALYSIS_COLUMNS,
    PRIORITY_LEVELS,
    PRIORITY_THRESHOLDS,
    BusinessConfigError,
    validate_behavior_levels,
    get_business_metric,
    get_priority_color,
    get_opportunity_weights,
    get_business_configuration
)


def test_business_configuration():

    config = get_business_configuration()

    assert config["module_name"] == "Business Intelligence"

    assert config["analysis_method"] == (
        "Segment-based descriptive analytics"
    )

    assert config["recommendation_method"] == (
        "Rule-based recommendations"
    )


def test_business_objectives():

    assert len(BUSINESS_OBJECTIVES) == 5

    assert len(set(BUSINESS_OBJECTIVES)) == 5


@pytest.mark.parametrize(
    "metric_name",
    list(BUSINESS_METRICS)
)
def test_supported_metrics(metric_name):

    metric = get_business_metric(metric_name)

    assert metric["label"]

    assert metric["unit"]


def test_unsupported_metric():

    with pytest.raises(BusinessConfigError):

        get_business_metric("actual_revenue")


def test_metric_independence():

    metric = get_business_metric("total_customers")

    metric["label"] = "Changed"

    assert get_business_metric(
        "total_customers"
    )["label"] == "Total Customers"


@pytest.mark.parametrize(
    "income,spending",
    list(product(
        ["Low", "Moderate", "High"],
        repeat=2
    ))
)
def test_valid_behavior_levels(income, spending):

    assert validate_behavior_levels(
        income, spending
    ) == (income, spending)


@pytest.mark.parametrize(
    "income,spending",
    [
        ("Unknown", "High"),
        ("High", "Unknown")
    ]
)
def test_invalid_behavior_levels(income, spending):

    with pytest.raises(BusinessConfigError):

        validate_behavior_levels(income, spending)


@pytest.mark.parametrize(
    "priority",
    PRIORITY_LEVELS
)
def test_priority_colors(priority):

    color = get_priority_color(priority)

    assert color.startswith("#")

    assert len(color) == 7


def test_invalid_priority():

    with pytest.raises(BusinessConfigError):

        get_priority_color("Unknown")


def test_opportunity_weights():

    weights = get_opportunity_weights()

    assert sum(weights.values()) == pytest.approx(1.0)

    assert all(
        0 <= weight <= 1
        for weight in weights.values()
    )


def test_priority_thresholds():

    assert (
        0 <= PRIORITY_THRESHOLDS["medium"]
        < PRIORITY_THRESHOLDS["high"]
        <= 100
    )


def test_supported_columns():

    assert "CustomerID" not in SUPPORTED_ANALYSIS_COLUMNS

    assert "Cluster" in SUPPORTED_ANALYSIS_COLUMNS

    assert "Annual Income (k$)" in (
        SUPPORTED_ANALYSIS_COLUMNS
    )


def test_business_limitations():

    assert len(BUSINESS_LIMITATIONS) == 6

    assert "not measured" in BUSINESS_DISCLAIMER


def test_configuration_independence():

    first = get_business_configuration()

    first["objectives"].clear()

    first["metrics"]["total_customers"]["label"] = "Changed"

    first["opportunity_weights"]["segment_share"] = 0

    second = get_business_configuration()

    assert len(second["objectives"]) == 5

    assert second["metrics"][
        "total_customers"
    ]["label"] == "Total Customers"

    assert sum(
        second["opportunity_weights"].values()
    ) == pytest.approx(1.0)
