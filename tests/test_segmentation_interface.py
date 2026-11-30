
"""Integration tests for the segmentation interface."""

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.filters import get_dataset_signature

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    CLUSTER_COLUMN
)


APP_CODE = """
from views.segmentation import render
render()
"""


@pytest.fixture
def customer_df():

    return pd.DataFrame({
        "CustomerID": range(1, 10),
        "Gender": [
            "Male", "Female", "Male",
            "Female", "Male", "Female",
            "Male", "Female", "Male"
        ],
        AGE_COLUMN: [
            22, 24, 26,
            35, 37, 39,
            48, 50, 52
        ],
        INCOME_COLUMN: [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104
        ],
        SPENDING_COLUMN: [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84
        ]
    })


@pytest.fixture
def active_app(customer_df):

    segmented = customer_df.copy()

    segmented[CLUSTER_COLUMN] = [
        0, 0, 0,
        1, 1, 1,
        2, 2, 2
    ]

    features = [
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    centroids = segmented.groupby(
        CLUSTER_COLUMN
    )[features].mean()

    result = {
        "status": "success",
        "features": features,
        "selected_k": 3,
        "segmented_dataset": segmented,
        "original_centroids": centroids,
        "metadata": {
            "dataset_signature":
                get_dataset_signature(customer_df),
            "trained_at_utc":
                "2026-11-30T10:00:00+00:00"
        }
    }

    app = AppTest.from_string(
        APP_CODE,
        default_timeout=60
    )

    app.session_state["cleaned_dataset"] = (
        customer_df.copy()
    )

    app.session_state["selected_features"] = features

    app.session_state["model_results"] = result

    app.session_state["segmented_dataset"] = segmented

    return app


def assert_no_errors(app):

    assert len(app.exception) == 0

    assert len(app.error) == 0


def test_no_dataset():

    app = AppTest.from_string(APP_CODE).run()

    assert_no_errors(app)

    assert any(
        button.label == "Go to Dataset Management"
        for button in app.button
    )


def test_no_active_model(customer_df):

    app = AppTest.from_string(APP_CODE)

    app.session_state["cleaned_dataset"] = customer_df

    app.run()

    assert_no_errors(app)

    assert any(
        button.label == "Go to Model Training"
        for button in app.button
    )


def test_active_segmentation_page(active_app):

    app = active_app.run()

    assert_no_errors(app)

    assert [tab.label for tab in app.tabs] == [
        "Cluster Visualization",
        "Segment Profiles",
        "Segment Analytics",
        "Customer Records"
    ]


def test_overview_metrics(active_app):

    app = active_app.run()

    assert_no_errors(app)

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Total Customers"] == "9"

    assert metrics["Customer Segments"] == "3"


def test_default_2d_visualization(active_app):

    app = active_app.run()

    assert_no_errors(app)

    assert app.radio(
        key="seg_visualization_mode"
    ).value == "2D Scatter Plot"


def test_switch_to_3d(active_app):

    app = active_app.run()

    app.radio(
        key="seg_visualization_mode"
    ).set_value("3D Scatter Plot").run()

    assert_no_errors(app)

    assert app.selectbox(
        key="seg_camera"
    ).value == "default"


def test_camera_selection(active_app):

    app = active_app.run()

    app.radio(
        key="seg_visualization_mode"
    ).set_value("3D Scatter Plot").run()

    app.selectbox(
        key="seg_camera"
    ).set_value("top").run()

    assert_no_errors(app)


def test_hide_centroids(active_app):

    app = active_app.run()

    app.checkbox(
        key="seg_show_centroids"
    ).uncheck().run()

    assert_no_errors(app)


def test_segment_profile_selection(active_app):

    app = active_app.run()

    selector = app.selectbox(
        key="seg_profile_selection"
    )

    selector.set_value(
        selector.options[-1]
    ).run()

    assert_no_errors(app)


def test_gender_filter(active_app):

    app = active_app.run()

    app.multiselect(
        key="seg_filter_genders"
    ).set_value(["Female"]).run()

    assert_no_errors(app)

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Matching Customers"] == "4"


def test_customer_search(active_app):

    app = active_app.run()

    app.text_input(
        key="seg_search"
    ).set_value("5").run()

    assert_no_errors(app)

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Matching Customers"] == "1"


def test_no_matching_customers(active_app):

    app = active_app.run()

    app.text_input(
        key="seg_search"
    ).set_value("No matching customer").run()

    assert_no_errors(app)

    assert any(
        "No customers match" in warning.value
        for warning in app.warning
    )


def test_empty_segment_selection(active_app):

    app = active_app.run()

    app.multiselect(
        key="seg_filter_segments"
    ).set_value([]).run()

    assert_no_errors(app)

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Matching Customers"] == "0"


def test_sort_order(active_app):

    app = active_app.run()

    app.selectbox(
        key="seg_sort_order"
    ).set_value("Descending").run()

    assert_no_errors(app)


def test_gender_percentage_chart(active_app):

    app = active_app.run()

    app.checkbox(
        key="seg_gender_percentage"
    ).check().run()

    assert_no_errors(app)


def test_stale_dataset_rejected(active_app):

    df = active_app.session_state[
        "cleaned_dataset"
    ].copy()

    df.loc[0, AGE_COLUMN] = 30

    active_app.session_state[
        "cleaned_dataset"
    ] = df

    app = active_app.run()

    assert_no_errors(app)

    assert any(
        button.label == "Go to Model Training"
        for button in app.button
    )


def test_changed_features_rejected(active_app):

    active_app.session_state[
        "selected_features"
    ] = [
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN
    ]

    app = active_app.run()

    assert_no_errors(app)

    assert any(
        button.label == "Go to Model Training"
        for button in app.button
    )


def test_prediction_navigation_available(active_app):

    app = active_app.run()

    assert_no_errors(app)

    assert any(
        button.label == "Proceed to Customer Prediction"
        for button in app.button
    )


def test_dataset_not_modified(active_app):

    original = active_app.session_state[
        "segmented_dataset"
    ].copy(deep=True)

    app = active_app.run()

    app.multiselect(
        key="seg_filter_genders"
    ).set_value(["Female"]).run()

    assert_no_errors(app)

    pd.testing.assert_frame_equal(
        original,
        app.session_state["segmented_dataset"]
    )
