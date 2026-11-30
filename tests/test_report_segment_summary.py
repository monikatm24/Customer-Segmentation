
"""Tests for customer segment summary reports."""

import json

from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import pytest

from src.model_training import run_model_training

from src.report_config import ReportConfigError

from src.report_segment_summary import (
    SegmentReportError,
    prepare_segment_summary,
    run_segment_summary_report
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
def summary(dataset, trained_model):

    return prepare_segment_summary(
        dataset,
        trained_model
    )


@pytest.fixture(scope="module")
def csv_report(dataset, trained_model):

    return run_segment_summary_report(
        dataset,
        trained_model
    )


@pytest.fixture(scope="module")
def json_report(dataset, trained_model):

    return run_segment_summary_report(
        dataset,
        trained_model,
        export_format="json"
    )


def test_segment_summary(summary):

    assert summary["total_customers"] == 9

    assert summary["total_segments"] == 3


def test_customer_coverage(summary):

    table = summary["segment_table"]

    assert table["Customers"].sum() == 9

    assert table["Percentage"].sum() == pytest.approx(
        100,
        abs=0.03
    )


def test_segment_counts(summary, trained_model):

    table = summary["segment_table"]

    actual = dict(zip(
        table["Cluster"],
        table["Customers"]
    ))

    expected = trained_model["segmented_dataset"][
        "Cluster"
    ].value_counts().to_dict()

    assert actual == expected


def test_segment_characteristics(summary):

    required = {
        "Cluster",
        "Segment Name",
        "Customers",
        "Percentage",
        "Average Age",
        "Average Income (k$)",
        "Average Spending Score",
        "Income Level",
        "Spending Level",
        "Description",
        "Color"
    }

    assert required.issubset(
        summary["segment_table"].columns
    )


def test_largest_segment_ties(summary):

    assert summary["largest_segment_tied"] is True

    assert len(summary["largest_segments"]) == 3

    assert summary["largest_segment_share"] == (
        pytest.approx(33.33)
    )


@pytest.mark.parametrize(
    "export_format",
    ["csv", "json"]
)
def test_report_metadata(
    dataset,
    trained_model,
    export_format
):

    report = run_segment_summary_report(
        dataset,
        trained_model,
        export_format=export_format
    )

    assert report["status"] == "success"

    assert report["report_type"] == "segment_summary"

    assert report["format"] == export_format

    assert report["filename"].endswith(
        f".{export_format}"
    )

    assert isinstance(report["content"], bytes)

    assert report["size_bytes"] == len(
        report["content"]
    )


def test_csv_content(csv_report, summary):

    exported = pd.read_csv(
        BytesIO(csv_report["content"]),
        encoding="utf-8-sig"
    )

    pd.testing.assert_frame_equal(
        exported,
        summary["segment_table"],
        check_dtype=False
    )


def test_csv_encoding(csv_report):

    assert csv_report["content"].startswith(
        b"\xef\xbb\xbf"
    )

    assert csv_report["mime"] == "text/csv"


def test_json_content(json_report):

    payload = json.loads(
        json_report["content"]
    )

    assert payload["total_customers"] == 9

    assert payload["total_segments"] == 3

    assert len(payload["segments"]) == 3

    assert json_report["mime"] == "application/json"


def test_json_customer_coverage(json_report):

    payload = json.loads(
        json_report["content"]
    )

    assert sum(
        segment["Customers"]
        for segment in payload["segments"]
    ) == 9


def test_json_limitations(json_report):

    payload = json.loads(
        json_report["content"]
    )

    assert payload["limitations"]

    assert payload["disclaimer"]

    assert payload["version"] == "1.0"


def test_report_filename(dataset, trained_model):

    timestamp = datetime(
        2026, 12, 1, 10, 30,
        tzinfo=timezone.utc
    )

    result = run_segment_summary_report(
        dataset,
        trained_model,
        export_format="json",
        timestamp=timestamp
    )

    assert result["filename"] == (
        "segmentiq_segment_summary_20261201_103000.json"
    )

    assert result["generated_at"] == timestamp.isoformat()


def test_report_preview(csv_report):

    assert len(csv_report["preview"]) == 3


def test_missing_model(dataset):

    with pytest.raises(SegmentReportError):

        run_segment_summary_report(
            dataset,
            None
        )


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    with pytest.raises(SegmentReportError):

        run_segment_summary_report(
            modified,
            trained_model
        )


def test_feature_mismatch(dataset, trained_model):

    with pytest.raises(SegmentReportError):

        run_segment_summary_report(
            dataset,
            trained_model,
            selected_features=[
                "Age",
                "Annual Income (k$)"
            ]
        )


@pytest.mark.parametrize(
    "export_format",
    ["html", "txt", "invalid"]
)
def test_unsupported_format(
    dataset,
    trained_model,
    export_format
):

    with pytest.raises(ReportConfigError):

        run_segment_summary_report(
            dataset,
            trained_model,
            export_format=export_format
        )


def test_inputs_not_modified(dataset, trained_model):

    original_dataset = dataset.copy(deep=True)

    original_segmented = trained_model[
        "segmented_dataset"
    ].copy(deep=True)

    run_segment_summary_report(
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
