
"""Tests for comprehensive analytical reports."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.model_training import run_model_training

from src.report_config import (
    ReportConfigError,
    ANALYTICAL_REPORT_SECTIONS
)

from src.report_analytical import (
    AnalyticalReportError,
    prepare_analytical_report,
    build_report_sections,
    build_analytical_html,
    run_analytical_report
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

    return prepare_analytical_report(
        dataset,
        trained_model
    )


@pytest.fixture(scope="module")
def reports(dataset, trained_model):

    return {
        export_format: run_analytical_report(
            dataset,
            trained_model,
            export_format=export_format
        )
        for export_format in ("html", "txt")
    }


def test_customer_statistics(summary, dataset):

    assert summary["customer_kpis"][
        "total_customers"
    ] == len(dataset)

    assert summary["customer_kpis"][
        "average_age"
    ] == pytest.approx(dataset["Age"].mean())


def test_segmentation_statistics(summary):

    assert summary["segmentation"][
        "total_segments"
    ] == 3

    assert summary["segmentation"][
        "segment_table"
    ]["Customers"].sum() == 9


def test_model_statistics(summary, trained_model):

    assert summary["model"]["metrics"][
        "silhouette_score"
    ] == pytest.approx(
        trained_model["metrics"]["silhouette_score"]
    )


def test_business_statistics(summary):

    assert len(summary["business"]["strategies"]) == 3

    assert len(
        summary["business"]["opportunity_table"]
    ) == 3


def test_demographics(summary):

    demographics = summary["demographics"]

    assert demographics[
        "gender_distribution"
    ]["Customers"].sum() == 9

    assert demographics[
        "age_distribution"
    ]["Customers"].sum() == 9


def test_report_sections(summary):

    sections = build_report_sections(summary)

    assert tuple(sections) == ANALYTICAL_REPORT_SECTIONS

    assert len(sections) == 12

    assert all(sections.values())


@pytest.mark.parametrize(
    "export_format",
    ["html", "txt"]
)
def test_report_metadata(reports, export_format):

    report = reports[export_format]

    assert report["status"] == "success"

    assert report["report_type"] == "analytical_report"

    assert report["format"] == export_format

    assert report["filename"].endswith(
        f".{export_format}"
    )

    assert isinstance(report["content"], bytes)

    assert report["size_bytes"] == len(
        report["content"]
    )

    assert report["total_sections"] == 12


def test_html_structure(reports):

    html = reports["html"]["content"].decode("utf-8")

    assert "<!DOCTYPE html>" in html

    assert "Table of Contents" in html

    assert "<table" in html

    assert "</html>" in html

    assert reports["html"]["mime"] == "text/html"


def test_html_sections(reports):

    html = reports["html"]["content"].decode("utf-8")

    for title in ANALYTICAL_REPORT_SECTIONS:

        assert title in html


def test_html_navigation(reports):

    html = reports["html"]["content"].decode("utf-8")

    for index in range(1, 13):

        assert f'href="#section-{index}"' in html

        assert f'id="section-{index}"' in html


def test_text_content(reports):

    text = reports["txt"]["content"].decode("utf-8")

    for title in ANALYTICAL_REPORT_SECTIONS:

        assert title.upper() in text

    assert reports["txt"]["mime"] == "text/plain"


def test_report_limitations(reports):

    text = reports["txt"]["content"].decode("utf-8")

    assert "Classification accuracy is not applicable" in text

    assert "not financial forecasts" in text


def test_cleaning_report(dataset, trained_model):

    report = run_analytical_report(
        dataset,
        trained_model,
        export_format="txt",
        cleaning_report={
            "original_records": 10,
            "final_records": 9,
            "missing_rows_removed": 1,
            "retention_percentage": 90.0
        }
    )

    text = report["content"].decode("utf-8")

    assert "Dataset cleaning summary" in text

    assert "Original Records" in text

    assert "Retention Percentage" in text


def test_missing_cleaning_report(reports):

    text = reports["txt"]["content"].decode("utf-8")

    assert (
        "Detailed cleaning statistics are not available."
        in text
    )


def test_html_escaping(dataset, trained_model):

    report = run_analytical_report(
        dataset,
        trained_model,
        dataset_source="<script>alert(1)</script>"
    )

    html = report["content"].decode("utf-8")

    assert "<script>alert(1)</script>" not in html

    assert "&lt;script&gt;" in html


def test_table_html_escaping():

    sections = {
        "Test": [
            pd.DataFrame({
                "Value": ["<script>alert(1)</script>"]
            })
        ]
    }

    html = build_analytical_html(
        sections,
        "2026-12-01T10:30:00+00:00"
    ).decode("utf-8")

    assert "<script>alert(1)</script>" not in html

    assert "&lt;script&gt;" in html


def test_report_filename(dataset, trained_model):

    timestamp = datetime(
        2026, 12, 1, 10, 30,
        tzinfo=timezone.utc
    )

    report = run_analytical_report(
        dataset,
        trained_model,
        timestamp=timestamp
    )

    assert report["filename"] == (
        "segmentiq_analytical_report_20261201_103000.html"
    )

    assert report["generated_at"] == timestamp.isoformat()


def test_missing_model(dataset):

    with pytest.raises(AnalyticalReportError):

        run_analytical_report(dataset, None)


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    with pytest.raises(AnalyticalReportError):

        run_analytical_report(
            modified,
            trained_model
        )


def test_feature_mismatch(dataset, trained_model):

    with pytest.raises(AnalyticalReportError):

        run_analytical_report(
            dataset,
            trained_model,
            selected_features=[
                "Age",
                "Annual Income (k$)"
            ]
        )


@pytest.mark.parametrize(
    "export_format",
    ["csv", "json", "invalid"]
)
def test_unsupported_format(
    dataset,
    trained_model,
    export_format
):

    with pytest.raises(ReportConfigError):

        run_analytical_report(
            dataset,
            trained_model,
            export_format=export_format
        )


def test_inputs_not_modified(dataset, trained_model):

    original_dataset = dataset.copy(deep=True)

    original_segmented = trained_model[
        "segmented_dataset"
    ].copy(deep=True)

    run_analytical_report(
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
