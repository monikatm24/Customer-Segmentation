
"""Automated tests for the dashboard interface."""

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.model_training import run_model_training


APP_SCRIPT = """
from views.dashboard import render
render()
"""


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


@pytest.fixture
def empty_app():

    return AppTest.from_string(
        APP_SCRIPT,
        default_timeout=60
    )


@pytest.fixture
def dataset_app(empty_app, dataset):

    empty_app.session_state[
        "cleaned_dataset"
    ] = dataset.copy()

    empty_app.session_state[
        "dataset_source"
    ] = "Test Dataset"

    return empty_app


@pytest.fixture
def active_app(dataset_app, trained_model):

    dataset_app.session_state[
        "model_results"
    ] = trained_model

    dataset_app.session_state[
        "selected_features"
    ] = trained_model["features"].copy()

    dataset_app.session_state[
        "trained_model"
    ] = trained_model["pipeline"]

    dataset_app.session_state[
        "segmented_dataset"
    ] = trained_model["segmented_dataset"].copy()

    return dataset_app


def get_metrics(app):

    return {
        metric.label: metric.value
        for metric in app.metric
    }


def test_empty_dashboard(empty_app):

    app = empty_app.run()

    assert len(app.exception) == 0

    assert len(app.error) == 0

    assert len(app.get("plotly_chart")) == 0

    assert get_metrics(app)[
        "Total Customers"
    ] == "Not available"


def test_empty_dashboard_actions(empty_app):

    app = empty_app.run()

    assert not app.button(
        key="dashboard_action_0"
    ).disabled

    assert app.button(
        key="dashboard_action_2"
    ).disabled


def test_dataset_ready_dashboard(dataset_app):

    app = dataset_app.run()

    assert len(app.exception) == 0

    assert len(app.error) == 0

    assert len(app.get("plotly_chart")) == 2

    assert get_metrics(app)["Total Customers"] == "9"


def test_dataset_ready_actions(dataset_app):

    app = dataset_app.run()

    assert not app.button(
        key="dashboard_action_2"
    ).disabled

    assert app.button(
        key="dashboard_action_3"
    ).disabled


def test_complete_dashboard(active_app):

    app = active_app.run()

    assert len(app.exception) == 0

    assert len(app.error) == 0

    assert len(app.get("plotly_chart")) == 6


def test_customer_metrics(active_app):

    app = active_app.run()

    metrics = get_metrics(app)

    assert metrics["Total Customers"] == "9"

    assert metrics["Average Age"] == "37.0 years"

    assert metrics["Average Annual Income"] == "$62.00k"

    assert metrics["Average Spending Score"] == "52.00"


def test_segmentation_metrics(active_app):

    app = active_app.run()

    metrics = get_metrics(app)

    assert metrics["Customer Segments"] == "3"

    assert metrics["Largest Segment Share"] == "33.33%"


def test_model_metrics(active_app):

    app = active_app.run()

    metrics = get_metrics(app)

    assert metrics["Selected K"] == "3"

    assert metrics["Training Samples"] == "9"

    assert "Silhouette Score" in metrics

    assert "Inertia (WCSS)" in metrics


def test_business_metrics(active_app):

    app = active_app.run()

    metrics = get_metrics(app)

    assert metrics["Suggested Opportunities"] == "3"

    assert "High Priority Segments" in metrics


def test_dashboard_tables(active_app):

    app = active_app.run()

    assert len(app.dataframe) == 2


def test_quick_actions(active_app):

    app = active_app.run()

    buttons = [
        button for button in app.button
        if button.key.startswith("dashboard_action_")
    ]

    assert len(buttons) == 7

    assert all(
        not button.disabled
        for button in buttons
    )


def test_chart_download(active_app):

    app = active_app.run()

    selector = app.selectbox(
        key="dashboard_export_chart"
    )

    assert len(selector.options) == 6

    assert len(app.get("download_button")) == 1


def test_evaluation_explanation(active_app):

    app = active_app.run()

    assert any(
        "Classification accuracy is not applicable"
        in message.value
        for message in app.info
    )


def test_stale_model(active_app, dataset):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    active_app.session_state[
        "cleaned_dataset"
    ] = modified

    app = active_app.run()

    assert len(app.exception) == 0

    assert len(app.get("plotly_chart")) == 2

    assert "Silhouette Score" not in get_metrics(app)

    assert len(app.warning) >= 1


def test_navigation(empty_app):

    app = empty_app.run()

    app.button(
        key="dashboard_action_0"
    ).click().run()

    assert app.session_state[
        "current_page"
    ] == "Dataset Management"
