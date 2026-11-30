
"""Tests for the dashboard KPI engine."""

import pandas as pd
import pytest

from src.dashboard_kpis import (
    DashboardKPIError,
    validate_dashboard_dataset,
    has_active_model,
    calculate_customer_kpis,
    calculate_dataset_kpis,
    format_metric_value,
    build_metric_cards,
    run_dashboard_kpis
)

from src.model_training import run_model_training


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


def test_valid_dataset(dataset):

    assert validate_dashboard_dataset(dataset)


@pytest.mark.parametrize(
    "invalid",
    [None, [], pd.DataFrame()]
)
def test_invalid_dataset(invalid):

    with pytest.raises(DashboardKPIError):

        validate_dashboard_dataset(invalid)


def test_missing_columns(dataset):

    invalid = dataset.drop(columns=["Age"])

    with pytest.raises(DashboardKPIError):

        validate_dashboard_dataset(invalid)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), "invalid"]
)
def test_invalid_numeric_values(dataset, value):

    invalid = dataset.copy()

    invalid["Age"] = invalid["Age"].astype(object)

    invalid.loc[0, "Age"] = value

    with pytest.raises(DashboardKPIError):

        validate_dashboard_dataset(invalid)


def test_customer_kpis(dataset):

    result = calculate_customer_kpis(dataset)

    assert result["total_customers"] == 9

    assert result["average_age"] == pytest.approx(37)

    assert result["average_income"] == pytest.approx(62)

    assert result["average_spending"] == pytest.approx(52)


def test_dataset_kpis(dataset):

    result = calculate_dataset_kpis(dataset)

    assert result["total_records"] == 9

    assert result["total_columns"] == 5

    assert result["missing_values"] == 0

    assert result["duplicate_records"] == 0

    assert result["memory_usage_kb"] > 0


@pytest.mark.parametrize(
    "group,metric,value,expected",
    [
        (
            "customer", "total_customers",
            200, "200"
        ),
        (
            "customer", "average_age",
            37, "37.0 years"
        ),
        (
            "customer", "average_income",
            62, "$62.00k"
        ),
        (
            "customer", "average_spending",
            52, "52.00"
        ),
        (
            "segmentation", "largest_segment_share",
            25, "25.00%"
        ),
        (
            "business", "highest_score",
            70, "70.00/100"
        ),
        (
            "model", "silhouette_score",
            0.55321, "0.553"
        ),
        (
            "customer", "total_customers",
            None, "Not available"
        ),
        (
            "model", "inertia",
            float("nan"), "Not available"
        )
    ]
)
def test_metric_formatting(
    group, metric, value, expected
):

    assert format_metric_value(
        group,
        metric,
        value
    ) == expected


def test_metric_cards(dataset):

    values = calculate_customer_kpis(dataset)

    cards = build_metric_cards(
        "customer",
        values
    )

    assert len(cards) == 4

    assert cards[0]["label"] == "Total Customers"

    assert cards[0]["value"] == "9"


def test_empty_dashboard():

    result = run_dashboard_kpis()

    assert result["state"] == "empty"

    assert result["has_dataset"] is False

    assert result["has_model"] is False

    assert all(
        card["value"] == "Not available"
        for card in result["customer_cards"]
    )


def test_dataset_ready_dashboard(dataset):

    result = run_dashboard_kpis(dataset)

    assert result["state"] == "dataset_ready"

    assert result["has_dataset"] is True

    assert result["has_model"] is False


def test_active_model(dataset, trained_model):

    assert has_active_model(
        dataset,
        trained_model
    )


def test_model_ready_dashboard(dataset, trained_model):

    result = run_dashboard_kpis(
        dataset,
        trained_model
    )

    assert result["state"] == "model_ready"

    assert result["has_model"] is True

    assert result["model_warning"] is None


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    result = run_dashboard_kpis(
        modified,
        trained_model
    )

    assert result["state"] == "dataset_ready"

    assert result["has_model"] is False

    assert result["model_warning"]


def test_feature_mismatch(dataset, trained_model):

    assert not has_active_model(
        dataset,
        trained_model,
        selected_features=[
            "Age",
            "Annual Income (k$)"
        ]
    )


def test_invalid_model(dataset):

    assert not has_active_model(
        dataset,
        {"status": "failed"}
    )


def test_dataset_not_modified(dataset, trained_model):

    original = dataset.copy(deep=True)

    run_dashboard_kpis(
        dataset,
        trained_model
    )

    pd.testing.assert_frame_equal(
        dataset,
        original
    )
