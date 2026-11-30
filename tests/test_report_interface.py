
"""Tests for the Reports and Export interface."""

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.model_training import run_model_training

from src.report_config import REPORT_TYPES

from views.reports import (
    ReportInterfaceError,
    get_report_readiness,
    get_report_context_signature,
    generate_selected_report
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


def test_empty_readiness():

    result = get_report_readiness(None)

    assert result["has_dataset"] is False

    assert result["has_model"] is False

    assert result["available_reports"] == []


def test_dataset_readiness(dataset):

    result = get_report_readiness(dataset)

    assert result["has_dataset"] is True

    assert result["has_model"] is False

    assert result["available_reports"] == [
        "customer_data"
    ]


def test_model_readiness(dataset, trained_model):

    result = get_report_readiness(
        dataset,
        trained_model
    )

    assert result["has_model"] is True

    assert set(result["available_reports"]) == (
        set(REPORT_TYPES)
    )


def test_stale_model_readiness(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    result = get_report_readiness(
        modified,
        trained_model
    )

    assert result["has_model"] is False

    assert result["available_reports"] == [
        "customer_data"
    ]


@pytest.mark.parametrize(
    "report_type,export_format",
    [
        ("customer_data", "csv"),
        ("segmented_customers", "csv"),
        ("segment_summary", "csv"),
        ("segment_summary", "json"),
        ("model_evaluation", "csv"),
        ("model_evaluation", "json"),
        ("model_evaluation", "txt"),
        ("business_intelligence", "csv"),
        ("business_intelligence", "json"),
        ("business_intelligence", "txt"),
        ("analytical_report", "html"),
        ("analytical_report", "txt")
    ]
)
def test_report_dispatch(
    dataset,
    trained_model,
    report_type,
    export_format
):

    result = generate_selected_report(
        report_type,
        export_format,
        dataset,
        trained_model
    )

    assert result["status"] == "success"

    assert result["report_type"] == report_type

    assert result["format"] == export_format

    assert result["content"]

    assert result["filename"].endswith(
        f".{export_format}"
    )


def test_unavailable_report(dataset):

    with pytest.raises(ReportInterfaceError):

        generate_selected_report(
            "segment_summary",
            "csv",
            dataset
        )


def test_context_signature_changes(
    dataset,
    trained_model
):

    original = get_report_context_signature(
        dataset,
        trained_model
    )

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    changed = get_report_context_signature(
        modified,
        trained_model
    )

    assert original != changed


def test_analytical_context_forwarding(
    dataset,
    trained_model
):

    result = generate_selected_report(
        "analytical_report",
        "txt",
        dataset,
        trained_model,
        cleaning_report={
            "original_records": 10,
            "final_records": 9
        },
        dataset_source="Test Dataset"
    )

    text = result["content"].decode("utf-8")

    assert "Test Dataset" in text

    assert "Original Records" in text


def create_app():

    return AppTest.from_string(
        """
from views.reports import render
render()
        """,
        default_timeout=60
    )


def test_empty_interface():

    app = create_app().run()

    assert not app.exception

    assert any(
        button.label == "Go to Dataset Management"
        for button in app.button
    )


def test_dataset_only_interface(dataset):

    app = create_app()

    app.session_state["cleaned_dataset"] = dataset

    app.run()

    assert not app.exception

    assert len(app.selectbox[0].options) == 1


def test_model_ready_interface(
    dataset,
    trained_model
):

    app = create_app()

    app.session_state["cleaned_dataset"] = dataset

    app.session_state["model_results"] = trained_model

    app.session_state["selected_features"] = (
        trained_model["features"]
    )

    app.run()

    assert not app.exception

    assert len(app.selectbox[0].options) == 6


def test_generate_report_interface(dataset):

    app = create_app()

    app.session_state["cleaned_dataset"] = dataset

    app.run()

    app.button(
        key="report_generate_button"
    ).click().run()

    assert not app.exception

    result = app.session_state[
        "report_generated_result"
    ]

    assert result["status"] == "success"

    assert result["report_type"] == "customer_data"

    assert result["content"]


def test_report_state_reset(dataset):

    app = create_app()

    app.session_state["cleaned_dataset"] = dataset

    app.run()

    app.button(
        key="report_generate_button"
    ).click().run()

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    app.session_state["cleaned_dataset"] = modified

    app.run()

    assert not app.exception

    assert (
        "report_generated_result"
        not in app.session_state
    )
