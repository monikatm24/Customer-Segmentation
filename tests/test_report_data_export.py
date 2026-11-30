
"""Tests for customer data report exports."""

from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import pytest

from src.model_training import run_model_training

from src.report_data_export import (
    ReportDataExportError,
    prepare_customer_data,
    prepare_segmented_customer_data,
    validate_export_dataframe,
    build_export_summary,
    build_csv_export,
    run_customer_data_export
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
def customer_export(dataset):

    return run_customer_data_export(dataset)


@pytest.fixture(scope="module")
def segmented_export(dataset, trained_model):

    return run_customer_data_export(
        dataset,
        trained_model,
        include_segments=True
    )


def read_export(result):

    return pd.read_csv(
        BytesIO(result["content"]),
        encoding="utf-8-sig"
    )


def test_prepare_customer_data(dataset):

    prepared = prepare_customer_data(dataset)

    pd.testing.assert_frame_equal(
        prepared,
        dataset
    )

    assert prepared is not dataset


def test_valid_export_dataframe(dataset):

    assert validate_export_dataframe(dataset)


@pytest.mark.parametrize(
    "invalid",
    [None, [], pd.DataFrame()]
)
def test_invalid_export_dataframe(invalid):

    with pytest.raises(ReportDataExportError):

        validate_export_dataframe(invalid)


def test_duplicate_columns():

    invalid = pd.DataFrame(
        [[1, 2]],
        columns=["Age", "Age"]
    )

    with pytest.raises(ReportDataExportError):

        validate_export_dataframe(invalid)


def test_export_summary(dataset):

    summary = build_export_summary(dataset)

    assert summary["total_records"] == 9

    assert summary["total_columns"] == 5

    assert summary["missing_values"] == 0

    assert summary["duplicate_records"] == 0


def test_customer_export_metadata(customer_export):

    assert customer_export["status"] == "success"

    assert customer_export["report_type"] == "customer_data"

    assert customer_export["format"] == "csv"

    assert customer_export["mime"] == "text/csv"

    assert customer_export["includes_segments"] is False


def test_customer_csv_content(dataset, customer_export):

    exported = read_export(customer_export)

    pd.testing.assert_frame_equal(
        exported,
        dataset,
        check_dtype=False
    )


def test_csv_encoding(customer_export):

    assert isinstance(
        customer_export["content"],
        bytes
    )

    assert customer_export["content"].startswith(
        b"\xef\xbb\xbf"
    )


def test_export_size(customer_export):

    assert customer_export["size_bytes"] == len(
        customer_export["content"]
    )


def test_export_filename(dataset):

    timestamp = datetime(
        2026, 12, 1, 10, 30,
        tzinfo=timezone.utc
    )

    result = run_customer_data_export(
        dataset,
        timestamp=timestamp
    )

    assert result["filename"] == (
        "segmentiq_customer_data_20261201_103000.csv"
    )

    assert result["generated_at"] == timestamp.isoformat()


def test_export_preview(customer_export):

    assert len(customer_export["preview"]) == 9

    assert customer_export["summary"][
        "total_records"
    ] == 9


def test_segmented_data(dataset, trained_model):

    prepared = prepare_segmented_customer_data(
        dataset,
        trained_model
    )

    assert len(prepared) == len(dataset)

    assert "Cluster" in prepared.columns

    assert "Segment Name" in prepared.columns

    assert prepared["Cluster"].nunique() == 3


def test_segmented_export_metadata(segmented_export):

    assert segmented_export["report_type"] == (
        "segmented_customers"
    )

    assert segmented_export["includes_segments"] is True

    assert segmented_export["filename"].startswith(
        "segmentiq_segmented_customers_"
    )


def test_segmented_csv_content(
    segmented_export,
    trained_model
):

    exported = read_export(segmented_export)

    assert len(exported) == 9

    assert exported["Segment Name"].notna().all()

    assert exported["Cluster"].tolist() == (
        trained_model["segmented_dataset"][
            "Cluster"
        ].tolist()
    )

    assert "Distance to Centroid" in exported.columns

    assert "Silhouette Score" in exported.columns


def test_missing_model(dataset):

    with pytest.raises(ReportDataExportError):

        run_customer_data_export(
            dataset,
            include_segments=True
        )


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    with pytest.raises(ReportDataExportError):

        run_customer_data_export(
            modified,
            trained_model,
            include_segments=True
        )


def test_feature_mismatch(dataset, trained_model):

    with pytest.raises(ReportDataExportError):

        run_customer_data_export(
            dataset,
            trained_model,
            selected_features=[
                "Age",
                "Annual Income (k$)"
            ],
            include_segments=True
        )


def test_invalid_export_type(dataset):

    with pytest.raises(ReportDataExportError):

        build_csv_export(
            dataset,
            "model_evaluation"
        )


def test_invalid_include_segments(dataset):

    with pytest.raises(ReportDataExportError):

        run_customer_data_export(
            dataset,
            include_segments="yes"
        )


def test_csv_formula_protection():

    dataframe = pd.DataFrame({
        "Notes": [
            "=1+1",
            "+123",
            "-123",
            "@SUM(A1)"
        ]
    })

    result = build_csv_export(
        dataframe,
        "customer_data"
    )

    exported = read_export(result)

    assert all(
        value.startswith("'")
        for value in exported["Notes"]
    )


def test_inputs_not_modified(dataset, trained_model):

    original_dataset = dataset.copy(deep=True)

    original_segmented = trained_model[
        "segmented_dataset"
    ].copy(deep=True)

    run_customer_data_export(
        dataset,
        trained_model,
        include_segments=True
    )

    pd.testing.assert_frame_equal(
        dataset,
        original_dataset
    )

    pd.testing.assert_frame_equal(
        trained_model["segmented_dataset"],
        original_segmented
    )
