
"""Tests for business intelligence reports."""

import json
from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import pytest

from src.model_training import run_model_training

from src.report_config import ReportConfigError

from src.report_business import (
    BusinessReportError,
    prepare_business_report,
    build_business_report_table,
    run_business_report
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

    return prepare_business_report(
        dataset,
        trained_model
    )


@pytest.fixture(scope="module")
def reports(dataset, trained_model):

    return {
        export_format: run_business_report(
            dataset,
            trained_model,
            export_format=export_format
        )
        for export_format in ("csv", "json", "txt")
    }


def test_business_overview(summary):

    assert summary["overview"]["total_customers"] == 9

    assert summary["overview"]["total_segments"] == 3


def test_customer_observations(summary):

    assert len(summary["observations"]) == 3

    assert all(
        item["observations"]
        for item in summary["observations"]
    )


def test_marketing_strategies(summary):

    assert len(summary["strategies"]) == 3

    assert all(
        strategy["measurement_status"] == "Not measured"
        for strategy in summary["strategies"]
    )


def test_opportunity_summary(summary):

    assert summary["opportunity_summary"][
        "total_opportunities"
    ] == 3

    assert summary["opportunity_table"][
        "Opportunity Score"
    ].between(0, 100).all()


def test_priority_coverage(summary):

    assert summary["priority_summary"][
        "Customers"
    ].sum() == 9

    assert summary["priority_summary"][
        "Segments"
    ].sum() == 3


def test_combined_report_table(summary):

    table = build_business_report_table(summary)

    assert len(table) == 3

    assert table["Customers"].sum() == 9

    assert table["Cluster"].is_unique

    assert table["Rank"].is_monotonic_increasing


def test_report_columns(summary):

    table = build_business_report_table(summary)

    required = {
        "Segment Name",
        "Customers",
        "Percentage",
        "Suggested Campaign",
        "Suggested KPI",
        "Measurement Status",
        "Opportunity Score",
        "Priority",
        "Opportunity Score Note",
        "Recommendation Note"
    }

    assert required.issubset(table.columns)


@pytest.mark.parametrize(
    "export_format",
    ["csv", "json", "txt"]
)
def test_report_metadata(reports, export_format):

    report = reports[export_format]

    assert report["status"] == "success"

    assert report["report_type"] == "business_intelligence"

    assert report["format"] == export_format

    assert report["filename"].endswith(
        f".{export_format}"
    )

    assert isinstance(report["content"], bytes)

    assert report["size_bytes"] == len(
        report["content"]
    )


def test_csv_content(reports):

    table = pd.read_csv(
        BytesIO(reports["csv"]["content"]),
        encoding="utf-8-sig"
    )

    assert len(table) == 3

    assert table["Customers"].sum() == 9

    assert table["Opportunity Score"].between(
        0, 100
    ).all()


def test_csv_encoding(reports):

    assert reports["csv"]["content"].startswith(
        b"\xef\xbb\xbf"
    )

    assert reports["csv"]["mime"] == "text/csv"


def test_json_content(reports):

    payload = json.loads(
        reports["json"]["content"]
    )

    assert len(payload["segment_insights"]) == 3

    assert len(payload["strategies"]) == 3

    assert len(payload["opportunity_table"]) == 3

    assert payload["overview"]["total_customers"] == 9


def test_json_methodology(reports):

    payload = json.loads(
        reports["json"]["content"]
    )

    assert sum(payload["weights"].values()) == (
        pytest.approx(1.0)
    )

    assert payload["thresholds"]["high"] == 70

    assert payload["thresholds"]["medium"] == 40


def test_json_limitations(reports):

    payload = json.loads(
        reports["json"]["content"]
    )

    assert payload["limitations"]

    assert payload["disclaimer"]

    assert "not probabilities" in (
        payload["opportunity_disclaimer"]
    )


def test_text_content(reports):

    text = reports["txt"]["content"].decode("utf-8")

    assert "BUSINESS INTELLIGENCE REPORT" in text

    assert "CUSTOMER OBSERVATIONS" in text

    assert "MARKETING RECOMMENDATIONS" in text

    assert "BUSINESS OPPORTUNITIES" in text

    assert "SCORING METHODOLOGY" in text

    assert "LIMITATIONS" in text


def test_report_filename(dataset, trained_model):

    timestamp = datetime(
        2026, 12, 1, 10, 30,
        tzinfo=timezone.utc
    )

    report = run_business_report(
        dataset,
        trained_model,
        export_format="json",
        timestamp=timestamp
    )

    assert report["filename"] == (
        "segmentiq_business_intelligence_"
        "20261201_103000.json"
    )

    assert report["generated_at"] == timestamp.isoformat()


def test_report_preview(reports):

    assert len(reports["csv"]["preview"]) == 3


def test_missing_model(dataset):

    with pytest.raises(BusinessReportError):

        run_business_report(dataset, None)


def test_stale_model(dataset, trained_model):

    modified = dataset.copy()

    modified.loc[0, "Age"] = 30

    with pytest.raises(BusinessReportError):

        run_business_report(
            modified,
            trained_model
        )


def test_feature_mismatch(dataset, trained_model):

    with pytest.raises(BusinessReportError):

        run_business_report(
            dataset,
            trained_model,
            selected_features=[
                "Age",
                "Annual Income (k$)"
            ]
        )


@pytest.mark.parametrize(
    "export_format",
    ["html", "invalid"]
)
def test_unsupported_format(
    dataset,
    trained_model,
    export_format
):

    with pytest.raises(ReportConfigError):

        run_business_report(
            dataset,
            trained_model,
            export_format=export_format
        )


def test_inputs_not_modified(dataset, trained_model):

    original_dataset = dataset.copy(deep=True)

    original_segmented = trained_model[
        "segmented_dataset"
    ].copy(deep=True)

    run_business_report(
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
