
"""Business intelligence reports for SegmentIQ."""

import json
from datetime import datetime, timezone

import pandas as pd

from src.dashboard_kpis import (
    validate_dashboard_dataset,
    has_active_model
)

from src.business_opportunities import (
    run_business_opportunities
)

from src.segment_filters import export_customer_records

from src.report_config import (
    REPORT_VERSION,
    REPORT_LIMITATIONS,
    REPORT_DISCLAIMER,
    get_report_config,
    get_export_format,
    validate_report_format,
    generate_report_filename
)


class BusinessReportError(ValueError):
    """Raised when business report generation fails."""


def prepare_business_report(
    dataset,
    model_result,
    selected_features=None
):
    """Generate business insights from active customer segments."""

    validate_dashboard_dataset(dataset)

    if not has_active_model(
        dataset,
        model_result,
        selected_features
    ):
        raise BusinessReportError(
            "An active compatible clustering model is required."
        )

    result = run_business_opportunities(
        model_result["segmented_dataset"]
    )

    strategies = result["strategy_results"]

    insights = strategies["insights"]

    return {
        "overview": insights["overview"],

        "segment_insights":
            insights["segment_insights"].copy(),

        "observations": insights["observations"],

        "highlights": insights["highlights"],

        "strategies": strategies["strategies"],

        "strategy_table":
            strategies["strategy_table"].copy(),

        "strategy_summary":
            strategies["strategy_summary"].copy(),

        "opportunity_table":
            result["opportunity_table"].copy(),

        "priority_summary":
            result["priority_summary"].copy(),

        "opportunity_summary": result["summary"],

        "weights": result["weights"],

        "thresholds": result["thresholds"],

        "analysis_method": insights["analysis_method"],

        "scoring_method": result["scoring_method"],

        "strategy_disclaimer":
            strategies["strategy_disclaimer"],

        "opportunity_disclaimer":
            result["opportunity_disclaimer"],

        "limitations": list(REPORT_LIMITATIONS),

        "disclaimer": REPORT_DISCLAIMER
    }


def build_business_report_table(summary):
    """Combine segment insights, strategies and opportunities."""

    insights = summary["segment_insights"][
        [
            "Cluster",
            "Segment Name",
            "Customers",
            "Percentage",
            "Average Age",
            "Average Income (k$)",
            "Average Spending Score",
            "Income Level",
            "Spending Level",
            "Description"
        ]
    ].copy()

    strategies = summary["strategy_table"][
        [
            "Cluster",
            "Marketing Focus",
            "Suggested Campaign",
            "Suggested Channel",
            "Suggested Offer",
            "Suggested KPI",
            "Measurement Status"
        ]
    ]

    opportunities = summary["opportunity_table"][
        [
            "Cluster",
            "Rank",
            "Opportunity",
            "Suggested Action",
            "Opportunity Score",
            "Priority"
        ]
    ]

    table = insights.merge(
        strategies,
        on="Cluster",
        validate="one_to_one"
    )

    table = table.merge(
        opportunities,
        on="Cluster",
        validate="one_to_one"
    )

    table["Opportunity Score Note"] = (
        summary["opportunity_disclaimer"]
    )

    table["Recommendation Note"] = (
        summary["strategy_disclaimer"]
    )

    return table.sort_values(
        ["Rank", "Cluster"]
    ).reset_index(drop=True)


def dataframe_records(dataframe):
    """Convert DataFrame records into JSON-compatible values."""

    return json.loads(
        dataframe.to_json(
            orient="records",
            force_ascii=False
        )
    )


def build_business_json(summary, generated_at):
    """Generate structured business intelligence JSON."""

    payload = {
        "report": "Business Intelligence Report",

        "version": REPORT_VERSION,

        "generated_at": generated_at
    }

    for key, value in summary.items():

        if isinstance(value, pd.DataFrame):

            payload[key] = dataframe_records(value)

        else:

            payload[key] = value

    return json.dumps(
        payload,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ).encode("utf-8")


def build_business_text(summary, generated_at):
    """Generate a readable business intelligence report."""

    lines = [
        "SEGMENTIQ - BUSINESS INTELLIGENCE REPORT",
        "=" * 60,
        f"Generated at (UTC): {generated_at}",
        "",
        "1. CUSTOMER OVERVIEW",
        "-" * 40
    ]

    for key, value in summary["overview"].items():

        label = key.replace("_", " ").title()

        lines.append(f"{label}: {value}")

    lines.extend([
        "",
        "2. CUSTOMER OBSERVATIONS",
        "-" * 40
    ])

    for segment in summary["observations"]:

        lines.append(segment["segment_name"])

        for observation in segment["observations"]:

            lines.append(f"- {observation}")

        lines.append("")

    lines.extend([
        "3. MARKETING RECOMMENDATIONS",
        "-" * 40
    ])

    for strategy in summary["strategies"]:

        lines.extend([
            strategy["segment_name"],
            f"Objective: {strategy['objective']}",
            f"Campaign: {strategy['campaign']}",
            f"Channel: {strategy['channel']}",
            f"Offer: {strategy['offer']}",
            f"Suggested KPI: {strategy['kpi']}",
            f"Measurement: {strategy['measurement_status']}"
        ])

        for recommendation in strategy["strategies"]:

            lines.append(f"- {recommendation}")

        lines.append("")

    lines.extend([
        summary["strategy_disclaimer"],
        "",
        "4. BUSINESS OPPORTUNITIES",
        "-" * 40
    ])

    for record in summary[
        "opportunity_table"
    ].to_dict(orient="records"):

        lines.extend([
            f"Rank: {record['Rank']}",
            f"Segment: {record['Segment Name']}",
            f"Opportunity: {record['Opportunity']}",
            f"Score: {record['Opportunity Score']:.2f}/100",
            f"Priority: {record['Priority']}",
            f"Suggested action: {record['Suggested Action']}",
            ""
        ])

    lines.extend([
        summary["opportunity_disclaimer"],
        "",
        "5. PRIORITY SUMMARY",
        "-" * 40,
        summary["priority_summary"][
            ["Priority", "Segments", "Customers", "Percentage"]
        ].to_string(index=False),
        "",
        "6. SCORING METHODOLOGY",
        "-" * 40,
        summary["scoring_method"]
    ])

    for key, value in summary["weights"].items():

        lines.append(
            f"{key.replace('_', ' ').title()}: {value:.0%}"
        )

    for key, value in summary["thresholds"].items():

        lines.append(
            f"{key.title()} priority threshold: {value}"
        )

    lines.extend([
        "",
        "7. LIMITATIONS",
        "-" * 40
    ])

    for limitation in summary["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([
        "",
        summary["disclaimer"]
    ])

    return "\n".join(lines).encode("utf-8")


def run_business_report(
    dataset,
    model_result,
    selected_features=None,
    export_format="csv",
    timestamp=None
):
    """Generate a downloadable business intelligence report."""

    report_type = "business_intelligence"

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

    summary = prepare_business_report(
        dataset,
        model_result,
        selected_features
    )

    table = build_business_report_table(summary)

    if export_format == "csv":

        content = export_customer_records(table)

    elif export_format == "json":

        content = build_business_json(
            summary,
            generated_at
        )

    else:

        content = build_business_text(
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
