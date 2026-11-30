
"""Comprehensive analytical reports for SegmentIQ."""

from datetime import datetime, timezone
from html import escape

import pandas as pd

from src.dashboard_kpis import (
    validate_dashboard_dataset,
    has_active_model,
    calculate_customer_kpis,
    calculate_dataset_kpis
)

from src.dashboard_summaries import build_customer_summary

from src.report_segment_summary import prepare_segment_summary

from src.report_model_evaluation import prepare_model_evaluation

from src.report_business import prepare_business_report

from src.report_config import (
    REPORT_VERSION,
    REPORT_LIMITATIONS,
    REPORT_DISCLAIMER,
    ANALYTICAL_REPORT_SECTIONS,
    get_report_config,
    get_export_format,
    validate_report_format,
    generate_report_filename
)


class AnalyticalReportError(ValueError):
    """Raised when analytical report generation fails."""


def prepare_analytical_report(
    dataset,
    model_result,
    selected_features=None,
    cleaning_report=None,
    dataset_source=None
):
    """Collect actual results from existing analytical modules."""

    validate_dashboard_dataset(dataset)

    if not has_active_model(
        dataset,
        model_result,
        selected_features
    ):
        raise AnalyticalReportError(
            "An active compatible clustering model is required."
        )

    return {
        "dataset_source": (
            dataset_source
            if dataset_source is not None
            else "Not available"
        ),

        "customer_kpis":
            calculate_customer_kpis(dataset),

        "dataset_kpis":
            calculate_dataset_kpis(dataset),

        "cleaning_report":
            cleaning_report,

        "demographics":
            build_customer_summary(dataset),

        "segmentation":
            prepare_segment_summary(
                dataset,
                model_result,
                selected_features
            ),

        "model":
            prepare_model_evaluation(
                dataset,
                model_result,
                selected_features
            ),

        "business":
            prepare_business_report(
                dataset,
                model_result,
                selected_features
            ),

        "limitations": list(REPORT_LIMITATIONS),

        "disclaimer": REPORT_DISCLAIMER
    }


def format_value(value):
    """Format report values without inventing missing results."""

    if value is None:
        return "Not available"

    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))

    if isinstance(value, float):

        if pd.isna(value):
            return "Not available"

        return f"{value:,.4f}".rstrip("0").rstrip(".")

    return str(value)


def mapping_to_table(mapping):
    """Convert key-value statistics into a report table."""

    return pd.DataFrame([
        {
            "Metric": key.replace("_", " ").title(),
            "Value": format_value(value)
        }
        for key, value in mapping.items()
    ])


def build_report_sections(summary):
    """Construct the twelve analytical report sections."""

    customers = summary["customer_kpis"]

    segments = summary["segmentation"]

    model = summary["model"]

    business = summary["business"]

    demographics = summary["demographics"]

    cleaning = summary["cleaning_report"]

    executive = (
        f"The active dataset contains "
        f"{customers['total_customers']} customers, "
        f"grouped into {segments['total_segments']} segments "
        f"using K-Means clustering. "
        "The analysis describes customer characteristics "
        "and provides rule-based business recommendations."
    )

    sections = {
        "Executive Summary": [
            executive,
            mapping_to_table(customers)
        ],

        "Dataset Overview": [
            f"Dataset source: {summary['dataset_source']}",
            mapping_to_table(summary["dataset_kpis"])
        ],

        "Data Quality": [
            "Quality statistics refer to the active cleaned dataset.",

            mapping_to_table({
                "missing_values":
                    summary["dataset_kpis"]["missing_values"],

                "duplicate_records":
                    summary["dataset_kpis"]["duplicate_records"]
            })
        ],

        "Customer Demographics": [
            "Gender distribution",
            demographics["gender_distribution"],

            "Age distribution",
            demographics["age_distribution"]
        ],

        "Customer Segmentation": [
            f"Total segments: {segments['total_segments']}",

            "Largest segment(s): "
            + format_value(segments["largest_segments"]),

            "Largest individual segment share: "
            + format_value(
                segments["largest_segment_share"]
            ) + "%",

            segments["segment_table"][
                [
                    "Cluster",
                    "Segment Name",
                    "Customers",
                    "Percentage",
                    "Average Age",
                    "Average Income (k$)",
                    "Average Spending Score",
                    "Income Level",
                    "Spending Level"
                ]
            ]
        ],

        "Model Configuration": [
            mapping_to_table(
                model["training_summary"]
            )
        ],

        "Model Evaluation": [
            model["metric_table"],

            model["evaluation_note"],

            model["quality_summary"]["interpretation"],

            mapping_to_table({
                "negative_silhouette_percentage":
                    model["quality_summary"][
                        "negative_silhouette_percentage"
                    ]
            })
        ],

        "Business Insights": [
            business["analysis_method"]
        ],

        "Marketing Recommendations": [
            business["strategy_disclaimer"],
            business["strategy_table"]
        ],

        "Business Opportunities": [
            business["opportunity_disclaimer"],

            business["opportunity_table"][
                [
                    "Rank",
                    "Segment Name",
                    "Opportunity",
                    "Suggested Action",
                    "Opportunity Score",
                    "Priority"
                ]
            ],

            business["priority_summary"][
                [
                    "Priority",
                    "Segments",
                    "Customers",
                    "Percentage"
                ]
            ],

            business["scoring_method"],

            mapping_to_table(business["weights"]),

            mapping_to_table(business["thresholds"])
        ],

        "Limitations": list(summary["limitations"]),

        "Conclusion": [
            (
                "The clustering results provide a structured "
                "view of customer behavior. Suggested campaigns "
                "and opportunities should be validated using "
                "real-world business and transaction data."
            ),

            summary["disclaimer"]
        ]
    }

    if isinstance(cleaning, dict):

        cleaning_keys = (
            "original_records",
            "final_records",
            "missing_rows_removed",
            "invalid_rows_removed",
            "duplicate_rows_removed",
            "duplicate_id_rows_removed",
            "total_rows_removed",
            "retention_percentage"
        )

        cleaning_stats = {
            key: cleaning[key]
            for key in cleaning_keys
            if key in cleaning
        }

        if cleaning_stats:

            sections["Data Quality"].extend([
                "Dataset cleaning summary",
                mapping_to_table(cleaning_stats)
            ])

        else:

            sections["Data Quality"].append(
                "Detailed cleaning statistics are not available."
            )

    else:

        sections["Data Quality"].append(
            "Detailed cleaning statistics are not available."
        )

    cluster_quality = model[
        "quality_summary"
    ]["cluster_quality"]

    if isinstance(cluster_quality, pd.DataFrame):

        sections["Model Evaluation"].append(
            cluster_quality
        )

    for warning in model["quality_summary"]["warnings"]:

        sections["Model Evaluation"].append(
            f"Warning: {warning}"
        )

    for observation in business["observations"]:

        sections["Business Insights"].append(
            observation["segment_name"]
        )

        sections["Business Insights"].extend(
            observation["observations"]
        )

    return {
        name: sections[name]
        for name in ANALYTICAL_REPORT_SECTIONS
    }


def build_analytical_html(sections, generated_at):
    """Generate a standalone HTML report."""

    navigation = []

    content = []

    for index, (title, blocks) in enumerate(
        sections.items(),
        start=1
    ):

        section_id = f"section-{index}"

        navigation.append(
            f'<li><a href="#{section_id}">'
            f'{escape(title)}</a></li>'
        )

        rendered = []

        for block in blocks:

            if isinstance(block, pd.DataFrame):

                table = block.to_html(
                    index=False,
                    escape=True,
                    border=0,
                    na_rep="Not available",
                    classes="report-table"
                )

                rendered.append(
                    f'<div class="table-wrapper">'
                    f'{table}</div>'
                )

            else:

                rendered.append(
                    f"<p>{escape(format_value(block))}</p>"
                )

        content.append(
            f'<section id="{section_id}">'
            f'<h2>{index}. {escape(title)}</h2>'
            + "\n".join(rendered)
            + "</section>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport"
      content="width=device-width, initial-scale=1">
<title>SegmentIQ - Comprehensive Analytical Report</title>

<style>
* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: #f1f5f9;
    color: #0f172a;
    font-family: Arial, sans-serif;
    line-height: 1.6;
}}

header {{
    background: #0f172a;
    color: white;
    padding: 40px;
}}

header h1 {{
    margin: 0;
    font-size: 32px;
}}

header p {{
    color: #cbd5e1;
}}

main {{
    max-width: 1250px;
    margin: auto;
    padding: 24px;
}}

section, nav {{
    background: white;
    padding: 24px;
    margin-bottom: 20px;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}}

h2 {{
    color: #1e40af;
    margin-top: 0;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 10px;
}}

a {{
    color: #2563eb;
    text-decoration: none;
}}

.table-wrapper {{
    overflow-x: auto;
    margin: 16px 0;
}}

table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}}

th {{
    background: #1e293b;
    color: white;
    text-align: left;
}}

th, td {{
    padding: 10px;
    border-bottom: 1px solid #e2e8f0;
    text-align: left;
    vertical-align: top;
}}

tr:nth-child(even) {{
    background: #f8fafc;
}}

footer {{
    padding: 24px;
    text-align: center;
    color: #64748b;
}}

@media print {{
    body {{
        background: white;
    }}

    nav {{
        display: none;
    }}

    section {{
        border: none;
        padding: 12px 0;
    }}

    tr {{
        break-inside: avoid;
    }}

    header {{
        color: black;
        background: white;
    }}

    header p {{
        color: black;
    }}
}}
</style>
</head>

<body>

<header>
    <h1>SegmentIQ</h1>
    <p>Customer Intelligence and Analytics</p>
    <h3>Comprehensive Analytical Report</h3>
    <p>Generated at (UTC): {escape(generated_at)}</p>
    <p>Report version: {escape(REPORT_VERSION)}</p>
</header>

<main>
    <nav>
        <h2>Table of Contents</h2>
        <ol>
            {"".join(navigation)}
        </ol>
    </nav>

    {"".join(content)}
</main>

<footer>
    SegmentIQ | Customer Segmentation Using K-Means
</footer>

</body>
</html>"""

    return html.encode("utf-8")


def build_analytical_text(sections, generated_at):
    """Generate a plain-text analytical report."""

    lines = [
        "SEGMENTIQ",
        "COMPREHENSIVE ANALYTICAL REPORT",
        "=" * 65,
        f"Generated at (UTC): {generated_at}",
        f"Report version: {REPORT_VERSION}",
        ""
    ]

    for index, (title, blocks) in enumerate(
        sections.items(),
        start=1
    ):

        lines.extend([
            "",
            f"{index}. {title.upper()}",
            "-" * 60
        ])

        for block in blocks:

            if isinstance(block, pd.DataFrame):

                lines.append(
                    block.to_string(
                        index=False,
                        na_rep="Not available"
                    )
                )

            else:

                lines.append(format_value(block))

            lines.append("")

    return "\n".join(lines).encode("utf-8")


def run_analytical_report(
    dataset,
    model_result,
    selected_features=None,
    export_format="html",
    timestamp=None,
    cleaning_report=None,
    dataset_source=None
):
    """Generate the comprehensive downloadable report."""

    report_type = "analytical_report"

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

    summary = prepare_analytical_report(
        dataset,
        model_result,
        selected_features,
        cleaning_report,
        dataset_source
    )

    sections = build_report_sections(summary)

    if export_format == "html":

        content = build_analytical_html(
            sections,
            generated_at
        )

    else:

        content = build_analytical_text(
            sections,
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

        "sections": list(sections),

        "total_sections": len(sections),

        "preview": mapping_to_table(
            summary["customer_kpis"]
        ),

        "disclaimer": REPORT_DISCLAIMER
    }
