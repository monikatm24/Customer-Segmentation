
"""Customer segment summary reports for SegmentIQ."""

import json

from datetime import datetime, timezone

from src.dashboard_kpis import (
    validate_dashboard_dataset,
    has_active_model
)

from src.business_insights import build_segment_insights

from src.dashboard_summaries import build_segment_summary

from src.segment_filters import export_customer_records

from src.report_config import (
    REPORT_VERSION,
    REPORT_DISCLAIMER,
    REPORT_LIMITATIONS,
    get_report_config,
    get_export_format,
    validate_report_format,
    generate_report_filename
)


class SegmentReportError(ValueError):
    """Raised when segment report generation fails."""


def prepare_segment_summary(
    dataset,
    model_result,
    selected_features=None
):
    """Prepare actual segment statistics."""

    validate_dashboard_dataset(dataset)

    if not has_active_model(
        dataset,
        model_result,
        selected_features
    ):

        raise SegmentReportError(
            "An active compatible clustering model is required."
        )

    insights = build_segment_insights(
        model_result["segmented_dataset"]
    )

    summary = build_segment_summary(insights)

    return {
        "total_customers": summary["total_customers"],

        "total_segments": summary["metrics"][
            "total_segments"
        ],

        "largest_segments": summary["largest_segments"],

        "largest_segment_share": summary["metrics"][
            "largest_segment_share"
        ],

        "largest_segment_tied": summary[
            "largest_segment_tied"
        ],

        "segment_table": insights.copy(deep=True)
    }


def build_segment_json(summary, generated_at):
    """Convert segment statistics into structured JSON."""

    records = json.loads(
        summary["segment_table"].to_json(
            orient="records",
            force_ascii=False
        )
    )

    payload = {
        "report": "Customer Segment Summary",

        "version": REPORT_VERSION,

        "generated_at": generated_at,

        "total_customers": summary["total_customers"],

        "total_segments": summary["total_segments"],

        "largest_segments": summary["largest_segments"],

        "largest_segment_share": summary[
            "largest_segment_share"
        ],

        "largest_segment_tied": summary[
            "largest_segment_tied"
        ],

        "segments": records,

        "limitations": list(REPORT_LIMITATIONS),

        "disclaimer": REPORT_DISCLAIMER
    }

    return json.dumps(
        payload,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ).encode("utf-8")


def run_segment_summary_report(
    dataset,
    model_result,
    selected_features=None,
    export_format="csv",
    timestamp=None
):
    """Generate a downloadable segment summary report."""

    report_type = "segment_summary"

    validate_report_format(
        report_type,
        export_format
    )

    if timestamp is None:
        timestamp = datetime.now(timezone.utc)

    filename = generate_report_filename(
        report_type,
        export_format,
        timestamp
    )

    generated_at = timestamp.astimezone(
        timezone.utc
    ).isoformat()

    summary = prepare_segment_summary(
        dataset,
        model_result,
        selected_features
    )

    table = summary["segment_table"]

    if export_format == "csv":

        content = export_customer_records(table)

    else:

        content = build_segment_json(
            summary,
            generated_at
        )

    return {
        "status": "success",

        "report_type": report_type,

        "title": get_report_config(
            report_type
        )["title"],

        "format": export_format,

        "filename": filename,

        "mime": get_export_format(
            export_format
        )["mime"],

        "content": content,

        "size_bytes": len(content),

        "generated_at": generated_at,

        "summary": summary,

        "preview": table.head(10).copy(),

        "disclaimer": REPORT_DISCLAIMER
    }
