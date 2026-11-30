
"""Tests for the Streamlit prediction interface."""

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.clustering import train_kmeans
from src.filters import get_dataset_signature

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN
)


FEATURES = [INCOME_COLUMN, SPENDING_COLUMN]

APP_CODE = """
from views.prediction import render
render()
"""


@pytest.fixture(scope="module")
def dataset():

    return pd.DataFrame({
        "CustomerID": range(1, 10),
        GENDER_COLUMN: ["Male", "Female", "Male"] * 3,
        AGE_COLUMN: [22, 24, 26, 35, 37, 39, 48, 50, 52],
        INCOME_COLUMN: [20, 22, 24, 60, 62, 64, 100, 102, 104],
        SPENDING_COLUMN: [20, 22, 24, 50, 52, 54, 80, 82, 84]
    })


@pytest.fixture(scope="module")
def trained(dataset):

    result = train_kmeans(
        dataset,
        features=FEATURES,
        n_clusters=3
    )

    result["status"] = "success"

    result["metadata"] = {
        "dataset_signature": get_dataset_signature(dataset),
        "trained_at_utc": "test-model"
    }

    return result


@pytest.fixture
def app(dataset, trained):

    at = AppTest.from_string(
        APP_CODE,
        default_timeout=60
    )

    at.session_state["cleaned_dataset"] = dataset.copy()

    at.session_state["selected_features"] = FEATURES.copy()

    at.session_state["model_results"] = trained

    at.session_state["trained_model"] = trained["pipeline"]

    return at.run()


def find_button(app, label):

    return next(
        button for button in app.button
        if button.label == label
    )


def submit_prediction(app, income=22.0, spending=22.0):

    app.number_input(
        key=f"prediction_input_{INCOME_COLUMN}"
    ).set_value(income)

    app.number_input(
        key=f"prediction_input_{SPENDING_COLUMN}"
    ).set_value(spending)

    find_button(
        app,
        "Predict Customer Segment"
    ).click()

    return app.run()


def test_no_dataset():

    at = AppTest.from_string(APP_CODE).run()

    assert not at.exception

    assert find_button(
        at, "Go to Dataset Management"
    )


def test_no_model(dataset):

    at = AppTest.from_string(APP_CODE)

    at.session_state["cleaned_dataset"] = dataset

    at.run()

    assert not at.exception

    assert find_button(
        at, "Go to Model Training"
    )


def test_prediction_form(app):

    assert not app.exception

    assert find_button(
        app, "Predict Customer Segment"
    )

    assert len(app.number_input) == 3


def test_model_overview(app):

    labels = [
        metric.label for metric in app.metric
    ]

    assert "Model Status" in labels

    assert "Customer Segments" in labels


def test_successful_prediction(app):

    submit_prediction(app)

    assert not app.exception

    assert not app.error

    result = app.session_state["prediction_result"]

    assert result["status"] == "success"


def test_prediction_matches_model(app, trained):

    submit_prediction(app)

    result = app.session_state["prediction_result"]

    prediction = result["prediction"]

    expected = trained["pipeline"].predict(
        prediction["original_matrix"]
    )[0]

    assert prediction["cluster_id"] == expected


def test_prediction_result_tabs(app):

    submit_prediction(app)

    labels = [tab.label for tab in app.tabs]

    assert labels == [
        "Prediction Summary",
        "Customer Position",
        "Distance Analysis",
        "Feature Analysis",
        "Recommendations"
    ]


def test_four_prediction_charts(app):

    submit_prediction(app)

    assert len(app.get("plotly_chart")) == 4


def test_prediction_persists(app):

    submit_prediction(app)

    original = app.session_state[
        "prediction_result"
    ]["prediction"]["cluster_id"]

    app.run()

    assert app.session_state[
        "prediction_result"
    ]["prediction"]["cluster_id"] == original


def test_clear_prediction(app):

    submit_prediction(app)

    find_button(
        app, "Clear Prediction"
    ).click().run()

    assert "prediction_result" not in app.session_state

    assert not app.exception


def test_second_prediction(app):

    submit_prediction(app, 22.0, 22.0)

    first = app.session_state[
        "prediction_result"
    ]["prediction"]["cluster_id"]

    submit_prediction(app, 102.0, 82.0)

    second = app.session_state[
        "prediction_result"
    ]["prediction"]["cluster_id"]

    assert first != second


def test_outside_training_range(app):

    submit_prediction(app, 150.0, 80.0)

    result = app.session_state["prediction_result"]

    assert result["prediction"]["outside_training_range"]

    assert len(app.warning) > 0


def test_stale_dataset_clears_prediction(app, dataset):

    submit_prediction(app)

    changed = dataset.copy()

    changed.loc[0, AGE_COLUMN] = 30

    app.session_state["cleaned_dataset"] = changed

    app.run()

    assert "prediction_result" not in app.session_state

    assert find_button(
        app, "Go to Model Training"
    )


def test_feature_change_invalidates_prediction(app):

    submit_prediction(app)

    app.session_state["selected_features"] = [
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    app.run()

    assert "prediction_result" not in app.session_state

    assert find_button(
        app, "Go to Model Training"
    )


def test_three_feature_interface(dataset):

    features = [
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    result = train_kmeans(
        dataset,
        features=features,
        n_clusters=3
    )

    result["status"] = "success"

    result["metadata"] = {
        "dataset_signature": get_dataset_signature(dataset),
        "trained_at_utc": "three-feature-model"
    }

    at = AppTest.from_string(
        APP_CODE,
        default_timeout=60
    )

    at.session_state["cleaned_dataset"] = dataset

    at.session_state["selected_features"] = features

    at.session_state["model_results"] = result

    at.run()

    submit_prediction(at)

    assert not at.exception

    assert not at.error

    prediction = at.session_state["prediction_result"]

    assert prediction["visualization_dimensions"] == 3


def test_business_navigation_button(app):

    submit_prediction(app)

    assert find_button(
        app, "Proceed to Business Intelligence"
    )
