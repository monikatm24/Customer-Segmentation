
"""Automated tests for the Business Intelligence interface."""

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.model_training import run_model_training


APP_SCRIPT = """
from views.business import render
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
def active_app(dataset, trained_model):

    app = AppTest.from_string(
        APP_SCRIPT,
        default_timeout=60
    )

    app.session_state["cleaned_dataset"] = dataset.copy()

    app.session_state["selected_features"] = (
        trained_model["features"].copy()
    )

    app.session_state["model_results"] = trained_model

    app.session_state["trained_model"] = (
        trained_model["pipeline"]
    )

    app.session_state["segmented_dataset"] = (
        trained_model["segmented_dataset"].copy()
    )

    return app


def test_empty_state():

    app = AppTest.from_string(
        APP_SCRIPT,
        default_timeout=60
    ).run()

    assert len(app.exception) == 0

    assert any(
        button.label == "Go to Model Training"
        for button in app.button
    )


def test_interface_renders(active_app):

    app = active_app.run()

    assert len(app.exception) == 0

    assert len(app.error) == 0


def test_business_tabs(active_app):

    app = active_app.run()

    labels = [tab.label for tab in app.tabs]

    assert labels == [
        "Customer Insights",
        "Marketing Strategies",
        "Business Opportunities"
    ]


def test_overview_metrics(active_app):

    app = active_app.run()

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Customers Analyzed"] == "9"

    assert metrics["Customer Segments"] == "3"

    assert metrics["Suggested Opportunities"] == "3"


def test_business_charts(active_app):

    app = active_app.run()

    assert len(app.get("plotly_chart")) == 6


def test_business_tables(active_app):

    app = active_app.run()

    assert len(app.dataframe) == 3


def test_marketing_disclaimer(active_app):

    app = active_app.run()

    assert any(
        "suggested strategies" in item.value
        for item in app.info
    )


def test_opportunity_disclaimer(active_app):

    app = active_app.run()

    assert any(
        "not probabilities" in item.value
        for item in app.info
    )


def test_methodology_section(active_app):

    app = active_app.run()

    labels = [
        expander.label
        for expander in app.expander
    ]

    assert "Analysis Methodology and Limitations" in labels

    assert "How opportunity scores are calculated" in labels


def test_chart_export(active_app):

    app = active_app.run()

    selector = app.selectbox(
        key="business_export_chart"
    )

    assert len(selector.options) == 6

    assert len(app.get("download_button")) == 1


def test_reports_navigation(active_app):

    app = active_app.run()

    assert any(
        button.label == "Proceed to Reports & Export"
        for button in app.button
    )


def test_stale_model_rejected(active_app, dataset):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    active_app.session_state["cleaned_dataset"] = modified

    app = active_app.run()

    assert len(app.exception) == 0

    assert len(app.get("plotly_chart")) == 0

    assert any(
        button.label == "Go to Model Training"
        for button in app.button
    )
