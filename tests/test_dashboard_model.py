
"""Tests for dashboard model performance integration."""

import pandas as pd
import pytest

from src.model_training import run_model_training

from src.dashboard_model import (
    DashboardModelError,
    get_model_metric,
    build_model_metrics,
    build_training_summary,
    build_model_quality_summary,
    build_model_overview,
    run_dashboard_model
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

    return run_dashboard_model(
        dataset,
        trained_model
    )


def test_valid_metric():

    assert get_model_metric(
        {"score": 0.75},
        "score"
    ) == 0.75


@pytest.mark.parametrize(
    "value",
    [None, True, "invalid", float("nan"), float("inf")]
)
def test_invalid_metric(value):

    assert get_model_metric(
        {"score": value},
        "score"
    ) is None


def test_missing_metric():

    assert get_model_metric({}, "score") is None


@pytest.mark.parametrize(
    "model",
    [None, {}, {"metrics": []}]
)
def test_invalid_model(model):

    with pytest.raises(DashboardModelError):

        build_model_metrics(model)


def test_actual_model_metrics(trained_model):

    metrics = build_model_metrics(trained_model)

    assert len(metrics) == 4

    for name, value in metrics.items():

        assert value == pytest.approx(
            trained_model["metrics"][name]
        )


def test_training_summary(trained_model):

    summary = build_training_summary(trained_model)

    assert summary["algorithm"] == "K-Means Clustering"

    assert summary["selected_k"] == 3

    assert summary["training_mode"] == "manual"

    assert summary["training_samples"] == 9

    assert summary["total_features"] == 2

    assert summary["features"] == trained_model["features"]


def test_quality_summary(trained_model):

    summary = build_model_quality_summary(
        trained_model
    )

    assert -1 <= summary["silhouette_score"] <= 1

    assert (
        0 <= summary["negative_silhouette_percentage"] <= 100
    )

    assert summary["interpretation"]


@pytest.mark.parametrize(
    "score,expected",
    [
        (-0.2, "negative"),
        (0, "zero"),
        (0.7, "positive"),
        (None, "unavailable")
    ]
)
def test_quality_interpretation(score, expected):

    result = build_model_quality_summary({
        "metrics": {
            "silhouette_score": score
        }
    })

    assert expected in result["interpretation"]


def test_model_overview(trained_model):

    overview = build_model_overview(trained_model)

    assert len(overview["cards"]) == 4

    assert len(overview["metric_interpretations"]) == 4

    assert "Classification accuracy is not applicable" in (
        overview["evaluation_note"]
    )


def test_empty_dashboard():

    result = run_dashboard_model()

    assert result["state"] == "empty"

    assert result["model_overview"] is None


def test_dataset_only_dashboard(dataset):

    result = run_dashboard_model(dataset)

    assert result["state"] == "dataset_ready"

    assert result["model_overview"] is None


def test_complete_dashboard(result):

    assert result["status"] == "success"

    assert result["state"] == "model_ready"

    assert result["customer_summary"] is not None

    assert result["segment_summary"] is not None

    assert result["business_summary"] is not None

    assert result["model_overview"] is not None


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    result = run_dashboard_model(
        modified,
        trained_model
    )

    assert result["state"] == "dataset_ready"

    assert result["model_overview"] is None


def test_restored_model_flag(trained_model):

    model = {
        **trained_model,
        "restored": True
    }

    summary = build_training_summary(model)

    assert summary["restored"] is True


def test_dataset_not_modified(dataset, trained_model):

    original = dataset.copy(deep=True)

    run_dashboard_model(
        dataset,
        trained_model
    )

    pd.testing.assert_frame_equal(
        dataset,
        original
    )
