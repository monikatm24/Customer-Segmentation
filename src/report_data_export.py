
"""Customer data export engine for SegmentIQ."""

from datetime import datetime, timezone

import pandas as pd

from src.dashboard_kpis import (
    validate_dashboard_dataset,
    has_active_model
)

from src.segment_naming import run_segment_naming

from src.segment_filters import export_customer_records

from src.report_config import (
    CSV_ENCODING,
    get_report_config,
    get_export_format,
    generate_report_filename
)


class ReportDataExportError(ValueError):
    """Raised when customer data export fails."""


def prepare_customer_data(dataset):
    """Prepare a copy of the active cleaned dataset."""

    validate_dashboard_dataset(dataset)

    return dataset.copy(deep=True)


def prepare_segmented_customer_data(
    dataset,
    model_result,
    selected_features=None
):
    """Prepare customer records with assigned segment names."""

    validate_dashboard_dataset(dataset)

    if not has_active_model(
        dataset,
        model_result,
        selected_features
    ):

        raise ReportDataExportError(
            "An active compatible clustering model is required."
        )

    segmented = model_result[
        "segmented_dataset"
    ].copy(deep=True)

    naming = run_segment_naming(segmented)

    return naming["named_dataset"].copy(deep=True)


def validate_export_dataframe(dataframe):
    """Validate records before CSV generation."""

    if not isinstance(dataframe, pd.DataFrame):

        raise ReportDataExportError(
            "Export data must be a DataFrame."
        )

    if dataframe.empty:

        raise ReportDataExportError(
            "Export data cannot be empty."
        )

    if dataframe.columns.duplicated().any():

        raise ReportDataExportError(
            "Duplicate column names are not supported."
        )

    return True


def build_export_summary(dataframe):
    """Calculate actual export statistics."""

    validate_export_dataframe(dataframe)

    return {
        "total_records": int(len(dataframe)),

        "total_columns": int(len(dataframe.columns)),

        "columns": dataframe.columns.tolist(),

        "missing_values": int(
            dataframe.isna().sum().sum()
        ),

        "duplicate_records": int(
            dataframe.duplicated().sum()
        )
    }


def build_csv_export(
    dataframe,
    report_type,
    timestamp=None
):
    """Generate CSV bytes and download metadata."""

    validate_export_dataframe(dataframe)

    if report_type not in (
        "customer_data",
        "segmented_customers"
    ):

        raise ReportDataExportError(
            "Unsupported customer data report type."
        )

    if timestamp is None:

        timestamp = datetime.now(timezone.utc)

    report = get_report_config(report_type)

    export_format = get_export_format("csv")

    filename = generate_report_filename(
        report_type,
        "csv",
        timestamp
    )

    # Reuse the existing CSV exporter with formula protection.
    content = export_customer_records(dataframe)

    return {
        "status": "success",

        "report_type": report_type,

        "title": report["title"],

        "format": "csv",

        "filename": filename,

        "mime": export_format["mime"],

        "encoding": CSV_ENCODING,

        "content": content,

        "size_bytes": len(content),

        "generated_at": timestamp.astimezone(
            timezone.utc
        ).isoformat(),

        "summary": build_export_summary(dataframe)
    }


def run_customer_data_export(
    dataset,
    model_result=None,
    selected_features=None,
    include_segments=False,
    timestamp=None
):
    """Generate cleaned or segmented customer CSV exports."""

    if not isinstance(include_segments, bool):

        raise ReportDataExportError(
            "include_segments must be boolean."
        )

    if include_segments:

        dataframe = prepare_segmented_customer_data(
            dataset,
            model_result,
            selected_features
        )

        report_type = "segmented_customers"

    else:

        dataframe = prepare_customer_data(dataset)

        report_type = "customer_data"

    result = build_csv_export(
        dataframe,
        report_type,
        timestamp
    )

    result["preview"] = dataframe.head(10).copy()

    result["includes_segments"] = include_segments

    return result
