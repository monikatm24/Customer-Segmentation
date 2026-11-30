
"""Tests for reports and export configuration."""

from datetime import datetime, timezone, timedelta

import pytest

from src.report_config import (
    REPORT_TYPES,
    EXPORT_FORMATS,
    ANALYTICAL_REPORT_SECTIONS,
    ReportConfigError,
    get_report_config,
    get_export_format,
    validate_report_format,
    is_report_available,
    get_available_reports,
    generate_report_filename,
    get_reports_configuration
)


@pytest.mark.parametrize(
    "report_type",
    list(REPORT_TYPES)
)
def test_report_configuration(report_type):

    config = get_report_config(report_type)

    assert config["title"]

    assert config["description"]

    assert config["formats"]

    assert config["requires_dataset"] is True


@pytest.mark.parametrize(
    "export_format",
    list(EXPORT_FORMATS)
)
def test_export_configuration(export_format):

    config = get_export_format(export_format)

    assert config["label"]

    assert config["extension"].startswith(".")

    assert config["mime"]


def test_invalid_report_type():

    with pytest.raises(ReportConfigError):

        get_report_config("invalid")


def test_invalid_export_format():

    with pytest.raises(ReportConfigError):

        get_export_format("invalid")


@pytest.mark.parametrize(
    "report_type,export_format",
    [
        ("customer_data", "csv"),
        ("segmented_customers", "csv"),
        ("segment_summary", "json"),
        ("model_evaluation", "txt"),
        ("business_intelligence", "json"),
        ("analytical_report", "html")
    ]
)
def test_supported_report_formats(
    report_type,
    export_format
):

    assert validate_report_format(
        report_type,
        export_format
    )


def test_unsupported_report_format():

    with pytest.raises(ReportConfigError):

        validate_report_format(
            "customer_data",
            "html"
        )


def test_empty_report_availability():

    assert get_available_reports() == []


def test_dataset_ready_reports():

    assert get_available_reports(
        has_dataset=True
    ) == ["customer_data"]


def test_model_ready_reports():

    reports = get_available_reports(
        has_dataset=True,
        has_model=True
    )

    assert set(reports) == set(REPORT_TYPES)

    assert len(reports) == 6


def test_model_without_dataset():

    with pytest.raises(ReportConfigError):

        get_available_reports(
            has_dataset=False,
            has_model=True
        )


def test_invalid_readiness_values():

    with pytest.raises(ReportConfigError):

        is_report_available(
            "customer_data",
            "yes",
            False
        )


def test_report_filename():

    timestamp = datetime(
        2026, 12, 1, 10, 30, 0,
        tzinfo=timezone.utc
    )

    filename = generate_report_filename(
        "customer_data",
        "csv",
        timestamp
    )

    assert filename == (
        "segmentiq_customer_data_"
        "20261201_103000.csv"
    )


def test_filename_timezone_conversion():

    timestamp = datetime(
        2026, 12, 1, 16, 0, 0,
        tzinfo=timezone(
            timedelta(hours=5, minutes=30)
        )
    )

    filename = generate_report_filename(
        "analytical_report",
        "html",
        timestamp
    )

    assert filename == (
        "segmentiq_analytical_report_"
        "20261201_103000.html"
    )


def test_default_filename_timestamp():

    filename = generate_report_filename(
        "segment_summary",
        "json"
    )

    assert filename.startswith(
        "segmentiq_segment_summary_"
    )

    assert filename.endswith(".json")


def test_invalid_timestamp():

    with pytest.raises(ReportConfigError):

        generate_report_filename(
            "customer_data",
            "csv",
            datetime(2026, 12, 1)
        )


def test_report_sections():

    assert len(ANALYTICAL_REPORT_SECTIONS) == 12

    assert ANALYTICAL_REPORT_SECTIONS[0] == (
        "Executive Summary"
    )

    assert ANALYTICAL_REPORT_SECTIONS[-1] == (
        "Conclusion"
    )


def test_configuration_independence():

    config = get_reports_configuration()

    config["report_types"]["customer_data"][
        "title"
    ] = "Modified"

    config["export_formats"]["csv"][
        "extension"
    ] = ".modified"

    assert get_report_config(
        "customer_data"
    )["title"] == "Customer Data Export"

    assert get_export_format(
        "csv"
    )["extension"] == ".csv"


def test_complete_configuration():

    config = get_reports_configuration()

    assert config["module_name"] == "Reports & Export"

    assert config["csv_encoding"] == "utf-8-sig"

    assert len(config["report_types"]) == 6

    assert len(config["export_formats"]) == 4

    assert config["limitations"]

    assert config["disclaimer"]
