
"""Tests for dashboard customer and segment summaries."""

import pandas as pd
import pytest

from src.model_training import run_model_training

from src.dashboard_summaries import (
    DashboardSummaryError,
    build_gender_summary,
    build_age_summary,
    build_customer_summary,
    build_segment_summary,
    run_dashboard_summaries
)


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

    return run_dashboard_summaries(
        dataset,
        trained_model
    )


def test_gender_distribution(dataset):

    summary = build_gender_summary(dataset)

    counts = dict(zip(
        summary["Gender"],
        summary["Customers"]
    ))

    assert counts == {
        "Male": 6,
        "Female": 3
    }


def test_gender_percentage(dataset):

    summary = build_gender_summary(dataset)

    assert summary["Percentage"].sum() == pytest.approx(
        100,
        abs=0.02
    )


def test_missing_gender(dataset):

    invalid = dataset.drop(columns=["Gender"])

    with pytest.raises(DashboardSummaryError):
        build_gender_summary(invalid)


def test_age_distribution(dataset):

    summary = build_age_summary(dataset)

    assert summary["Customers"].sum() == len(dataset)

    assert len(summary) == 6


def test_age_group_counts(dataset):

    summary = build_age_summary(dataset)

    assert summary["Customers"].tolist() == [
        0, 2, 2, 2, 3, 0
    ]


def test_age_percentage(dataset):

    summary = build_age_summary(dataset)

    assert summary["Percentage"].sum() == pytest.approx(
        100,
        abs=0.03
    )


@pytest.mark.parametrize("age", [0, 121])
def test_invalid_age(dataset, age):

    invalid = dataset.copy()

    invalid.loc[0, "Age"] = age

    with pytest.raises(DashboardSummaryError):
        build_age_summary(invalid)


def test_customer_summary(dataset):

    summary = build_customer_summary(dataset)

    assert set(summary) == {
        "gender_distribution",
        "age_distribution"
    }


def test_empty_dashboard():

    result = run_dashboard_summaries()

    assert result["state"] == "empty"

    assert result["customer_summary"] is None

    assert result["segment_summary"] is None

    assert result["business_summary"] is None


def test_dataset_only_dashboard(dataset):

    result = run_dashboard_summaries(dataset)

    assert result["state"] == "dataset_ready"

    assert result["customer_summary"] is not None

    assert result["segment_summary"] is None

    assert result["business_summary"] is None


def test_model_ready_dashboard(result):

    assert result["status"] == "success"

    assert result["state"] == "model_ready"

    assert result["customer_summary"] is not None

    assert result["segment_summary"] is not None

    assert result["business_summary"] is not None


def test_segment_customer_coverage(result, dataset):

    summary = result["segment_summary"]

    assert summary["total_customers"] == len(dataset)

    assert summary["segment_table"][
        "Customers"
    ].sum() == len(dataset)


def test_segment_metrics(result):

    summary = result["segment_summary"]

    assert summary["metrics"]["total_segments"] == 3

    assert summary["metrics"][
        "largest_segment_share"
    ] == pytest.approx(33.33)


def test_largest_segment_ties(result):

    summary = result["segment_summary"]

    assert summary["largest_segment_tied"] is True

    assert len(summary["largest_segments"]) == 3


def test_segment_cards(result):

    cards = result["segment_summary"]["cards"]

    assert len(cards) == 3

    assert cards[0]["value"] == "3"


def test_invalid_segment_summary():

    with pytest.raises(DashboardSummaryError):
        build_segment_summary(pd.DataFrame())


def test_business_metrics(result):

    summary = result["business_summary"]

    assert summary["metrics"][
        "total_opportunities"
    ] == 3

    assert 0 <= summary["metrics"]["highest_score"] <= 100

    assert len(summary["cards"]) == 3


def test_business_priority_coverage(result, dataset):

    summary = result["business_summary"][
        "priority_summary"
    ]

    assert summary["Customers"].sum() == len(dataset)


def test_business_disclaimer(result):

    assert "not probabilities" in (
        result["business_summary"]["disclaimer"]
    )


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    result = run_dashboard_summaries(
        modified,
        trained_model
    )

    assert result["state"] == "dataset_ready"

    assert result["segment_summary"] is None

    assert result["business_summary"] is None


def test_dataset_not_modified(dataset, trained_model):

    original = dataset.copy(deep=True)

    run_dashboard_summaries(
        dataset,
        trained_model
    )

    pd.testing.assert_frame_equal(dataset, original)
