
"""Reports and export configuration for SegmentIQ."""

from copy import deepcopy
from datetime import datetime, timezone


REPORT_MODULE_NAME = "Reports & Export"

REPORT_DESCRIPTION = (
    "Generate and download customer data, segment summaries, "
    "model evaluation reports and business insights."
)

REPORT_VERSION = "1.0"

REPORT_FILENAME_PREFIX = "segmentiq"

CSV_ENCODING = "utf-8-sig"

DISPLAY_DECIMAL_PLACES = 2


EXPORT_FORMATS = {
    "csv": {
        "label": "CSV",
        "extension": ".csv",
        "mime": "text/csv"
    },

    "html": {
        "label": "Interactive HTML",
        "extension": ".html",
        "mime": "text/html"
    },

    "json": {
        "label": "JSON",
        "extension": ".json",
        "mime": "application/json"
    },

    "txt": {
        "label": "Text Report",
        "extension": ".txt",
        "mime": "text/plain"
    }
}


REPORT_TYPES = {
    "customer_data": {
        "title": "Customer Data Export",
        "description": "Export the active cleaned dataset.",
        "formats": ("csv",),
        "requires_dataset": True,
        "requires_model": False
    },

    "segmented_customers": {
        "title": "Segmented Customer Records",
        "description": "Export customers with assigned segments.",
        "formats": ("csv",),
        "requires_dataset": True,
        "requires_model": True
    },

    "segment_summary": {
        "title": "Customer Segment Summary",
        "description": "Export customer segment characteristics.",
        "formats": ("csv", "json"),
        "requires_dataset": True,
        "requires_model": True
    },

    "model_evaluation": {
        "title": "Model Evaluation Report",
        "description": "Export clustering metrics and configuration.",
        "formats": ("csv", "json", "txt"),
        "requires_dataset": True,
        "requires_model": True
    },

    "business_intelligence": {
        "title": "Business Intelligence Report",
        "description": "Export insights and suggested opportunities.",
        "formats": ("csv", "json", "txt"),
        "requires_dataset": True,
        "requires_model": True
    },

    "analytical_report": {
        "title": "Comprehensive Analytical Report",
        "description": "Export consolidated customer analysis.",
        "formats": ("html", "txt"),
        "requires_dataset": True,
        "requires_model": True
    }
}


ANALYTICAL_REPORT_SECTIONS = (
    "Executive Summary",
    "Dataset Overview",
    "Data Quality",
    "Customer Demographics",
    "Customer Segmentation",
    "Model Configuration",
    "Model Evaluation",
    "Business Insights",
    "Marketing Recommendations",
    "Business Opportunities",
    "Limitations",
    "Conclusion"
)


REPORT_LIMITATIONS = (
    "Customer segments are generated using unsupervised learning.",

    "Classification accuracy is not applicable without "
    "ground-truth labels.",

    "Spending scores do not represent actual monetary expenditure.",

    "Annual income does not represent business revenue.",

    "Business recommendations require real-world validation.",

    "Opportunity scores are heuristic indicators, "
    "not financial forecasts."
)


REPORT_DISCLAIMER = (
    "Reports reflect the active dataset and trained clustering "
    "model at the time of generation. Business recommendations "
    "are suggestions, not measured business outcomes."
)


class ReportConfigError(ValueError):
    """Raised when report configuration is invalid."""


def get_report_config(report_type):
    """Return configuration for a supported report."""

    if report_type not in REPORT_TYPES:

        raise ReportConfigError(
            f"Unsupported report type: {report_type}"
        )

    return deepcopy(REPORT_TYPES[report_type])


def get_export_format(export_format):
    """Return configuration for an export format."""

    if export_format not in EXPORT_FORMATS:

        raise ReportConfigError(
            f"Unsupported export format: {export_format}"
        )

    return deepcopy(EXPORT_FORMATS[export_format])


def validate_report_format(report_type, export_format):
    """Check whether a report supports an export format."""

    report = get_report_config(report_type)

    get_export_format(export_format)

    if export_format not in report["formats"]:

        raise ReportConfigError(
            f"{report_type} does not support {export_format}."
        )

    return True


def is_report_available(
    report_type,
    has_dataset,
    has_model
):
    """Check report availability from validated readiness."""

    report = get_report_config(report_type)

    if (
        not isinstance(has_dataset, bool)
        or not isinstance(has_model, bool)
    ):

        raise ReportConfigError(
            "Readiness values must be boolean."
        )

    if has_model and not has_dataset:

        raise ReportConfigError(
            "A model requires an active dataset."
        )

    if report["requires_dataset"] and not has_dataset:
        return False

    if report["requires_model"] and not has_model:
        return False

    return True


def get_available_reports(
    has_dataset=False,
    has_model=False
):
    """Return report types available in the current state."""

    return [
        report_type

        for report_type in REPORT_TYPES

        if is_report_available(
            report_type,
            has_dataset,
            has_model
        )
    ]


def generate_report_filename(
    report_type,
    export_format,
    timestamp=None
):
    """Generate a standardized UTC report filename."""

    validate_report_format(
        report_type,
        export_format
    )

    if timestamp is None:

        timestamp = datetime.now(timezone.utc)

    if (
        not isinstance(timestamp, datetime)
        or timestamp.utcoffset() is None
    ):

        raise ReportConfigError(
            "Timestamp must be a timezone-aware datetime."
        )

    timestamp = timestamp.astimezone(timezone.utc)

    date_string = timestamp.strftime(
        "%Y%m%d_%H%M%S"
    )

    extension = get_export_format(
        export_format
    )["extension"]

    return (
        f"{REPORT_FILENAME_PREFIX}_"
        f"{report_type}_{date_string}{extension}"
    )


def get_reports_configuration():
    """Return the complete reports module configuration."""

    return {
        "module_name": REPORT_MODULE_NAME,

        "description": REPORT_DESCRIPTION,

        "version": REPORT_VERSION,

        "filename_prefix": REPORT_FILENAME_PREFIX,

        "csv_encoding": CSV_ENCODING,

        "decimal_places": DISPLAY_DECIMAL_PLACES,

        "report_types": deepcopy(REPORT_TYPES),

        "export_formats": deepcopy(EXPORT_FORMATS),

        "report_sections": ANALYTICAL_REPORT_SECTIONS,

        "limitations": REPORT_LIMITATIONS,

        "disclaimer": REPORT_DISCLAIMER
    }
