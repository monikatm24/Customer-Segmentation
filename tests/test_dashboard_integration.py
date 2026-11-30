
"""End-to-end integration tests for the SegmentIQ dashboard."""

import pandas as pd
import pytest

from src.data_loader import load_default_dataset
from src.preprocessing import clean_dataset
from src.model_training import run_model_training

from src.model_persistence import (
    save_model,
    load_model,
    restore_model_results
)

from src.dashboard_visualizations import (
    run_dashboard_visualizations,
    export_dashboard_chart_html
)


@pytest.fixture(scope="module")
def dataset():

    raw = load_default_dataset()

    cleaned, _ = clean_dataset(raw)

    return cleaned


@pytest.fixture(scope="module")
def trained_model(dataset):

    return run_model_training(
        dataset,
        mode="manual",
        manual_k=5
    )


@pytest.fixture(scope="module")
def dashboard(dataset, trained_model):

    return run_dashboard_visualizations(
        dataset,
        trained_model,
        trained_model["features"]
    )


@pytest.fixture(scope="module")
def custom_dataset(dataset):

    return dataset.sample(
        n=60,
        random_state=42
    ).reset_index(drop=True)


@pytest.fixture(scope="module")
def custom_model(custom_dataset):

    return run_model_training(
        custom_dataset,
        mode="manual",
        manual_k=3
    )


def test_original_dataset_workflow(dataset, dashboard):

    assert dashboard["status"] == "success"

    assert dashboard["state"] == "model_ready"

    assert dashboard["has_dataset"] is True

    assert dashboard["has_model"] is True

    assert dashboard["customer_kpis"][
        "total_customers"
    ] == len(dataset)

    assert dashboard["total_charts"] == 6


def test_actual_customer_statistics(dataset, dashboard):

    metrics = dashboard["customer_kpis"]

    assert metrics["average_age"] == pytest.approx(
        dataset["Age"].mean()
    )

    assert metrics["average_income"] == pytest.approx(
        dataset["Annual Income (k$)"].mean()
    )

    assert metrics["average_spending"] == pytest.approx(
        dataset["Spending Score (1-100)"].mean()
    )


def test_demographic_coverage(dataset, dashboard):

    summary = dashboard["customer_summary"]

    assert summary["gender_distribution"][
        "Customers"
    ].sum() == len(dataset)

    assert summary["age_distribution"][
        "Customers"
    ].sum() == len(dataset)


def test_segment_coverage(dataset, dashboard):

    summary = dashboard["segment_summary"]

    table = summary["segment_table"]

    assert table["Customers"].sum() == len(dataset)

    assert table["Percentage"].sum() == pytest.approx(
        100,
        abs=0.05
    )

    assert summary["metrics"]["total_segments"] == 5


def test_segment_counts_match_model(
    dashboard,
    trained_model
):

    table = dashboard["segment_summary"][
        "segment_table"
    ]

    actual = dict(zip(
        table["Cluster"],
        table["Customers"]
    ))

    expected = trained_model["segmented_dataset"][
        "Cluster"
    ].value_counts().to_dict()

    assert actual == expected


def test_model_metrics_consistency(
    dashboard,
    trained_model
):

    metrics = dashboard["model_overview"]["metrics"]

    for name, value in metrics.items():

        assert value == pytest.approx(
            trained_model["metrics"][name]
        )


def test_business_summary_consistency(
    dataset,
    dashboard
):

    business = dashboard["business_summary"]

    table = business["opportunity_table"]

    assert len(table) == 5

    assert table["Customers"].sum() == len(dataset)

    assert table["Opportunity Score"].between(
        0, 100
    ).all()

    assert business["metrics"][
        "highest_score"
    ] == pytest.approx(
        table["Opportunity Score"].max()
    )


def test_custom_dataset_workflow(
    custom_dataset,
    custom_model
):

    result = run_dashboard_visualizations(
        custom_dataset,
        custom_model
    )

    assert result["state"] == "model_ready"

    assert result["customer_kpis"][
        "total_customers"
    ] == 60

    assert result["segment_summary"]["metrics"][
        "total_segments"
    ] == 3

    assert result["total_charts"] == 6


def test_three_feature_model(custom_dataset):

    features = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    model = run_model_training(
        custom_dataset,
        features=features,
        mode="manual",
        manual_k=3
    )

    result = run_dashboard_visualizations(
        custom_dataset,
        model,
        features
    )

    training = result["model_overview"][
        "training_summary"
    ]

    assert result["state"] == "model_ready"

    assert training["total_features"] == 3

    assert training["features"] == features

    assert result["total_charts"] == 6


def test_retrained_model_updates_dashboard(
    custom_dataset,
    custom_model
):

    before = run_dashboard_visualizations(
        custom_dataset,
        custom_model
    )

    retrained = run_model_training(
        custom_dataset,
        mode="manual",
        manual_k=4
    )

    after = run_dashboard_visualizations(
        custom_dataset,
        retrained
    )

    assert before["segment_summary"]["metrics"][
        "total_segments"
    ] == 3

    assert after["segment_summary"]["metrics"][
        "total_segments"
    ] == 4

    assert after["model_overview"]["training_summary"][
        "selected_k"
    ] == 4


def test_dataset_replacement(
    custom_dataset,
    trained_model
):

    result = run_dashboard_visualizations(
        custom_dataset,
        trained_model
    )

    assert result["state"] == "dataset_ready"

    assert result["has_model"] is False

    assert result["model_warning"]

    assert result["segment_summary"] is None

    assert result["model_overview"] is None

    assert result["business_summary"] is None

    assert result["total_charts"] == 2


def test_feature_selection_change(
    dataset,
    trained_model
):

    result = run_dashboard_visualizations(
        dataset,
        trained_model,
        selected_features=[
            "Age",
            "Annual Income (k$)"
        ]
    )

    assert result["state"] == "dataset_ready"

    assert result["has_model"] is False

    assert result["total_charts"] == 2


def test_restored_model_workflow(
    dataset,
    trained_model,
    dashboard,
    tmp_path
):

    path = tmp_path / "dashboard_model.joblib"

    save_model(
        trained_model,
        path=path
    )

    artifact = load_model(
        path=path,
        trusted=True
    )

    restored = restore_model_results(
        artifact,
        dataset,
        trained_model["features"]
    )

    result = run_dashboard_visualizations(
        dataset,
        restored
    )

    assert result["state"] == "model_ready"

    assert result["total_charts"] == 6

    assert result["model_overview"][
        "training_summary"
    ]["restored"] is True

    assert result["model_overview"][
        "metrics"
    ] == pytest.approx(
        dashboard["model_overview"]["metrics"]
    )


def test_all_chart_exports(dashboard):

    for figure in dashboard["charts"].values():

        html = export_dashboard_chart_html(figure)

        assert "<html>" in html

        assert "Plotly.newPlot" in html


def test_dashboard_does_not_modify_inputs(
    dataset,
    trained_model
):

    original_dataset = dataset.copy(deep=True)

    original_segmented = trained_model[
        "segmented_dataset"
    ].copy(deep=True)

    original_metrics = trained_model[
        "metrics"
    ].copy()

    run_dashboard_visualizations(
        dataset,
        trained_model
    )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    pd.testing.assert_frame_equal(
        trained_model["segmented_dataset"],
        original_segmented
    )

    assert trained_model["metrics"] == original_metrics
