
"""Model evaluation reports for SegmentIQ."""

import json
from datetime import datetime, timezone

import pandas as pd

from src.dashboard_kpis import (
    validate_dashboard_dataset,
    has_active_model
)

from src.dashboard_model import build_model_overview

from src.dashboard_config import get_metric_config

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


class ModelReportError(ValueError):
    """Raised when model evaluation reporting fails."""


def prepare_model_evaluation(
    dataset,
    model_result,
    selected_features=None
):
    """Extract evaluation results from the active model."""

    validate_dashboard_dataset(dataset)

    if not has_active_model(
        dataset,
        model_result,
        selected_features
    ):
        raise ModelReportError(
            "An active compatible clustering model is required."
        )

    overview = build_model_overview(model_result)

    records = []

    for metric, value in overview["metrics"].items():

        config = get_metric_config(
            "model",
            metric
        )

        records.append({
            "Metric": config["label"],
            "Value": value,
            "Interpretation": overview[
                "metric_interpretations"
            ][metric]
        })

    return {
        "metrics": overview["metrics"],

        "metric_table": pd.DataFrame(records),

        "training_summary": overview[
            "training_summary"
        ],

        "quality_summary": overview[
            "quality_summary"
        ],

        "evaluation_note": overview[
            "evaluation_note"
        ]
    }


def build_model_report_table(summary):
    """Combine evaluation metrics and training configuration."""

    rows = []

    for record in summary["metric_table"].to_dict(
        orient="records"
    ):

        rows.append({
            "Category": "Model Evaluation",
            "Metric": record["Metric"],
            "Value": record["Value"],
            "Description": record["Interpretation"]
        })

    for name, value in summary[
        "training_summary"
    ].items():

        if isinstance(value, list):
            value = ", ".join(map(str, value))

        rows.append({
            "Category": "Training Configuration",
            "Metric": name.replace("_", " ").title(),
            "Value": value,
            "Description": ""
        })

    quality = summary["quality_summary"]

    rows.append({
        "Category": "Cluster Quality",
        "Metric": "Negative Silhouette Percentage",
        "Value": quality[
            "negative_silhouette_percentage"
        ],
        "Description": quality["interpretation"]
    })

    rows.append({
        "Category": "Evaluation Note",
        "Metric": "Classification Accuracy",
        "Value": "Not applicable",
        "Description": summary["evaluation_note"]
    })

    for warning in quality["warnings"]:

        rows.append({
            "Category": "Warning",
            "Metric": "Model Warning",
            "Value": str(warning),
            "Description": ""
        })

    return pd.DataFrame(rows)


def build_model_json(summary, generated_at):
    """Generate structured JSON evaluation results."""

    quality = summary["quality_summary"]

    cluster_quality = quality["cluster_quality"]

    if isinstance(cluster_quality, pd.DataFrame):

        cluster_quality = json.loads(
            cluster_quality.to_json(
                orient="records",
                force_ascii=False
            )
        )

    payload = {
        "report": "Model Evaluation Report",

        "version": REPORT_VERSION,

        "generated_at": generated_at,

        "metrics": summary["metrics"],

        "metric_details": json.loads(
            summary["metric_table"].to_json(
                orient="records"
            )
        ),

        "training_configuration": summary[
            "training_summary"
        ],

        "cluster_quality": {
            "silhouette_score":
                quality["silhouette_score"],

            "negative_silhouette_percentage":
                quality["negative_silhouette_percentage"],

            "interpretation":
                quality["interpretation"],

            "cluster_details":
                cluster_quality,

            "warnings":
                [str(item) for item in quality["warnings"]]
        },

        "evaluation_note": summary["evaluation_note"],

        "limitations": list(REPORT_LIMITATIONS),

        "disclaimer": REPORT_DISCLAIMER
    }

    return json.dumps(
        payload,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ).encode("utf-8")


def build_model_text(summary, generated_at):
    """Generate a readable plain-text evaluation report."""

    lines = [
        "SEGMENTIQ - MODEL EVALUATION REPORT",
        "=" * 55,
        f"Generated at (UTC): {generated_at}",
        "",
        "1. TRAINING CONFIGURATION",
        "-" * 40
    ]

    for name, value in summary[
        "training_summary"
    ].items():

        if isinstance(value, list):
            value = ", ".join(map(str, value))

        if value is None:
            value = "Not available"

        label = name.replace("_", " ").title()

        lines.append(f"{label}: {value}")

    lines.extend([
        "",
        "2. MODEL EVALUATION",
        "-" * 40
    ])

    for record in summary["metric_table"].to_dict(
        orient="records"
    ):

        value = record["Value"]

        formatted = (
            "Not available"
            if pd.isna(value)
            else f"{value:.4f}"
        )

        lines.extend([
            f"{record['Metric']}: {formatted}",
            record["Interpretation"],
            ""
        ])

    quality = summary["quality_summary"]

    negative = quality[
        "negative_silhouette_percentage"
    ]

    negative_display = (
        "Not available"
        if negative is None
        else f"{negative:.2f}%"
    )

    lines.extend([
        "3. CLUSTER QUALITY",
        "-" * 40,
        quality["interpretation"],
        f"Negative silhouette scores: {negative_display}",
        ""
    ])

    for warning in quality["warnings"]:
        lines.append(f"Warning: {warning}")

    cluster_quality = quality["cluster_quality"]

    if isinstance(cluster_quality, pd.DataFrame):

        lines.extend([
            "",
            cluster_quality.to_string(index=False),
            ""
        ])

    lines.extend([
        "4. EVALUATION NOTE",
        "-" * 40,
        summary["evaluation_note"],
        "",
        "5. LIMITATIONS",
        "-" * 40
    ])

    for limitation in REPORT_LIMITATIONS:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        REPORT_DISCLAIMER
    ])

    return "\n".join(lines).encode("utf-8")


def run_model_evaluation_report(
    dataset,
    model_result,
    selected_features=None,
    export_format="csv",
    timestamp=None
):
    """Generate a downloadable model evaluation report."""

    report_type = "model_evaluation"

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

    summary = prepare_model_evaluation(
        dataset,
        model_result,
        selected_features
    )

    table = build_model_report_table(summary)

    if export_format == "csv":

        content = export_customer_records(table)

    elif export_format == "json":

        content = build_model_json(
            summary,
            generated_at
        )

    else:

        content = build_model_text(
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
