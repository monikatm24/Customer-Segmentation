
"""
Automated Streamlit interface tests.

Phase 5 - Step 5.9
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.model_training import run_model_training


# ========================================
# Test application
# ========================================

TEST_APP = """
from views.training import render
render()
"""


# ========================================
# Fixtures
# ========================================

@pytest.fixture(scope="module")
def sample_customers():

    return pd.DataFrame({

        "CustomerID": list(range(1, 10)),

        "Gender": [
            "Male", "Female", "Male",
            "Female", "Male", "Female",
            "Male", "Female", "Male"
        ],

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
def trained_result(sample_customers):

    return run_model_training(
        sample_customers
    )


@pytest.fixture
def empty_app():

    return AppTest.from_string(

        TEST_APP,

        default_timeout=120
    ).run()


@pytest.fixture
def dataset_app(sample_customers):

    app = AppTest.from_string(

        TEST_APP,

        default_timeout=120
    )

    app.session_state[
        "cleaned_dataset"
    ] = sample_customers.copy()

    app.session_state[
        "selected_features"
    ] = [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    return app.run()


@pytest.fixture
def trained_app(
    dataset_app,
    trained_result
):

    dataset_app.session_state[
        "trained_model"
    ] = trained_result["pipeline"]

    dataset_app.session_state[
        "model_results"
    ] = trained_result

    dataset_app.session_state[
        "segmented_dataset"
    ] = trained_result[
        "segmented_dataset"
    ].copy()

    return dataset_app.run()


# ========================================
# 1. Empty dataset behavior
# ========================================

def test_empty_page_no_exception(empty_app):

    assert len(empty_app.exception) == 0


def test_dataset_navigation_button(empty_app):

    button = empty_app.button(
        key="training_load_dataset"
    )

    assert button.label == (
        "Go to Dataset Management"
    )


def test_empty_page_has_no_training_tabs(
    empty_app
):

    assert len(empty_app.tabs) == 0


def test_empty_page_no_active_model(
    empty_app
):

    assert empty_app.session_state[
        "trained_model"
    ] is None


# ========================================
# 2. Configuration interface
# ========================================

def test_dataset_page_no_exception(
    dataset_app
):

    assert len(dataset_app.exception) == 0


def test_five_training_tabs(dataset_app):

    assert len(dataset_app.tabs) == 5


@pytest.mark.parametrize(
    "label",
    [
        "Configuration",
        "Model Evaluation",
        "Model Details",
        "Save & Restore",
        "How K-Means Works"
    ]
)
def test_tab_labels(dataset_app, label):

    labels = [
        tab.label
        for tab in dataset_app.tabs
    ]

    assert label in labels


def test_default_automatic_mode(
    dataset_app
):

    radio = dataset_app.radio(
        key="training_mode_widget"
    )

    assert radio.value == (
        "Automatic recommendation"
    )


def test_training_button_enabled(
    dataset_app
):

    assert not dataset_app.button(
        key="training_train_button"
    ).disabled


def test_feature_navigation_button(
    dataset_app
):

    assert dataset_app.button(
        key="training_change_features"
    ).label == "Change Selected Features"


def test_save_disabled_before_training(
    dataset_app
):

    assert dataset_app.button(
        key="training_save_model"
    ).disabled


def test_load_disabled_without_saved_file(
    dataset_app
):

    assert dataset_app.button(
        key="training_load_model"
    ).disabled


def test_delete_disabled_without_saved_file(
    dataset_app
):

    assert dataset_app.button(
        key="training_delete_model"
    ).disabled


# ========================================
# 3. Manual selection
# ========================================

def test_manual_selection_visible(
    dataset_app
):

    dataset_app.radio(
        key="training_mode_widget"
    ).set_value(
        "Manual selection"
    ).run()

    assert len(dataset_app.exception) == 0

    assert len(dataset_app.selectbox) == 1


def test_manual_candidate_range(
    dataset_app
):

    dataset_app.radio(
        key="training_mode_widget"
    ).set_value(
        "Manual selection"
    ).run()

    options = dataset_app.selectbox[0].options

    assert list(map(int, options)) == list(
        range(2, 9)
    )


def test_manual_k_selection(
    dataset_app
):

    dataset_app.radio(
        key="training_mode_widget"
    ).set_value(
        "Manual selection"
    ).run()

    dataset_app.selectbox[0].set_value(
        3
    ).run()

    assert dataset_app.selectbox[0].value == 3


# ========================================
# 4. Actual model training
# ========================================

def test_automatic_training(dataset_app):

    dataset_app.button(
        key="training_train_button"
    ).click().run()

    assert len(dataset_app.exception) == 0

    result = dataset_app.session_state[
        "model_results"
    ]

    assert result["status"] == "success"

    assert result["selected_k"] == (
        result["recommended_k"]
    )


def test_manual_training(dataset_app):

    dataset_app.radio(
        key="training_mode_widget"
    ).set_value(
        "Manual selection"
    ).run()

    dataset_app.selectbox[0].set_value(
        2
    ).run()

    dataset_app.button(
        key="training_train_button"
    ).click().run()

    assert len(dataset_app.exception) == 0

    result = dataset_app.session_state[
        "model_results"
    ]

    assert result["selected_k"] == 2

    assert result["training_mode"] == "manual"


def test_trained_pipeline_in_session(
    trained_app
):

    pipeline = trained_app.session_state[
        "trained_model"
    ]

    assert pipeline is not None

    assert list(pipeline.named_steps) == [
        "scaler",
        "kmeans"
    ]


def test_segmented_records_in_session(
    trained_app
):

    segmented = trained_app.session_state[
        "segmented_dataset"
    ]

    assert len(segmented) == 9

    assert "Cluster" in segmented.columns


def test_trained_page_no_exception(
    trained_app
):

    assert len(trained_app.exception) == 0


def test_model_survives_rerun(
    trained_app
):

    trained_app.run()

    assert trained_app.session_state[
        "model_results"
    ] is not None


# ========================================
# 5. Evaluation interface
# ========================================

@pytest.mark.parametrize(
    "label",
    [
        "Selected K",
        "Recommended K",
        "Silhouette Score",
        "WCSS / Inertia",
        "Davies-Bouldin Index",
        "Calinski-Harabasz Score",
        "Training Iterations",
        "Negative Silhouette"
    ]
)
def test_evaluation_metric_visible(
    trained_app,
    label
):

    labels = [
        metric.label
        for metric in trained_app.metric
    ]

    assert label in labels


def test_five_evaluation_charts(
    trained_app
):

    charts = trained_app.get(
        "plotly_chart"
    )

    assert len(charts) == 5


def test_model_details_navigation(
    trained_app
):

    button = trained_app.button(
        key="training_proceed_segmentation"
    )

    assert not button.disabled


def test_save_enabled_after_training(
    trained_app
):

    assert not trained_app.button(
        key="training_save_model"
    ).disabled


# ========================================
# 6. Session-specific persistence
# ========================================

def get_saved_path(app):

    directory = app.session_state[
        "training_model_directory"
    ].name

    return (
        Path(directory)
        / "segmentiq_model.joblib"
    )


def test_save_model_interface(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    assert len(trained_app.exception) == 0

    assert get_saved_path(
        trained_app
    ).is_file()


def test_overwrite_protection(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    assert trained_app.button(
        key="training_save_model"
    ).disabled


def test_enable_overwrite(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    trained_app.checkbox(
        key="training_overwrite_model"
    ).set_value(True).run()

    assert not trained_app.button(
        key="training_save_model"
    ).disabled


def test_load_saved_model(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    trained_app.button(
        key="training_load_model"
    ).click().run()

    assert len(trained_app.exception) == 0

    assert trained_app.session_state[
        "model_results"
    ]["restored"] is True


def test_restored_model_labels(
    trained_app,
    trained_result
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    trained_app.button(
        key="training_load_model"
    ).click().run()

    restored = trained_app.session_state[
        "model_results"
    ]

    np.testing.assert_array_equal(

        restored["labels"],

        trained_result["labels"]
    )


def test_restored_model_charts(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    trained_app.button(
        key="training_load_model"
    ).click().run()

    assert len(
        trained_app.get("plotly_chart")
    ) == 2


def test_delete_requires_confirmation(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    assert trained_app.button(
        key="training_delete_model"
    ).disabled


def test_confirmed_delete(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    trained_app.checkbox(
        key="training_confirm_delete"
    ).set_value(True).run()

    trained_app.button(
        key="training_delete_model"
    ).click().run()

    assert not get_saved_path(
        trained_app
    ).exists()

    assert len(trained_app.exception) == 0


def test_delete_preserves_active_model(
    trained_app
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    trained_app.checkbox(
        key="training_confirm_delete"
    ).set_value(True).run()

    trained_app.button(
        key="training_delete_model"
    ).click().run()

    assert trained_app.session_state[
        "trained_model"
    ] is not None


def test_session_storage_isolation(
    dataset_app,
    sample_customers
):

    second = AppTest.from_string(

        TEST_APP,

        default_timeout=120
    )

    second.session_state[
        "cleaned_dataset"
    ] = sample_customers.copy()

    second.run()

    assert get_saved_path(
        dataset_app
    ) != get_saved_path(second)


# ========================================
# 7. Model compatibility and robustness
# ========================================

def test_dataset_change_invalidates_model(
    trained_app,
    sample_customers
):

    changed = sample_customers.copy()

    changed.loc[0, "Age"] += 1

    trained_app.session_state[
        "cleaned_dataset"
    ] = changed

    trained_app.run()

    assert trained_app.session_state[
        "model_results"
    ] is None


def test_feature_change_invalidates_model(
    trained_app
):

    trained_app.session_state[
        "selected_features"
    ] = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    trained_app.run()

    assert trained_app.session_state[
        "trained_model"
    ] is None


def test_incompatible_saved_model_rejected(
    trained_app,
    sample_customers
):

    trained_app.button(
        key="training_save_model"
    ).click().run()

    changed = sample_customers.copy()

    changed.loc[0, "Age"] += 1

    trained_app.session_state[
        "cleaned_dataset"
    ] = changed

    trained_app.run()

    trained_app.button(
        key="training_load_model"
    ).click().run()

    assert len(trained_app.exception) == 0

    assert len(trained_app.error) >= 1

    assert trained_app.session_state[
        "model_results"
    ] is None


def test_invalid_features_handled(
    dataset_app
):

    dataset_app.session_state[
        "selected_features"
    ] = ["CustomerID", "Age"]

    dataset_app.run()

    assert len(dataset_app.exception) == 0

    assert len(dataset_app.error) >= 1


def test_three_feature_configuration(
    dataset_app
):

    dataset_app.session_state[
        "selected_features"
    ] = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    dataset_app.run()

    assert len(dataset_app.exception) == 0

    assert not dataset_app.button(
        key="training_train_button"
    ).disabled


def test_small_dataset_configuration(
    dataset_app,
    sample_customers
):

    dataset_app.session_state[
        "cleaned_dataset"
    ] = sample_customers.head(3).copy()

    dataset_app.run()

    dataset_app.radio(
        key="training_mode_widget"
    ).set_value(
        "Manual selection"
    ).run()

    assert list(
        map(
            int,
            dataset_app.selectbox[0].options
        )
    ) == [2]


def test_original_dataset_not_modified(
    trained_app,
    sample_customers
):

    pd.testing.assert_frame_equal(

        trained_app.session_state[
            "cleaned_dataset"
        ],

        sample_customers
    )
