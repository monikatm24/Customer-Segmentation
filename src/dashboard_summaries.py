
"""Customer and segment summaries for the dashboard."""

import pandas as pd

from src.dashboard_kpis import (
    run_dashboard_kpis,
    validate_dashboard_dataset,
    build_metric_cards
)

from src.business_opportunities import (
    run_business_opportunities
)

from src.segmentation_config import (
    AGE_COLUMN,
    GENDER_COLUMN
)


class DashboardSummaryError(ValueError):
    """Raised when dashboard summary generation fails."""


def build_gender_summary(dataset):
    """Calculate customer distribution by gender."""

    validate_dashboard_dataset(dataset)

    if GENDER_COLUMN not in dataset.columns:
        raise DashboardSummaryError(
            "Gender column is missing."
        )

    summary = (
        dataset[GENDER_COLUMN]
        .value_counts(dropna=False)
        .rename_axis("Gender")
        .reset_index(name="Customers")
    )

    summary["Percentage"] = (
        summary["Customers"] / len(dataset) * 100
    ).round(2)

    return summary


def build_age_summary(dataset):
    """Calculate customer distribution by age group."""

    validate_dashboard_dataset(dataset)

    ages = pd.to_numeric(dataset[AGE_COLUMN])

    groups = pd.cut(
        ages,
        bins=[0, 18, 25, 35, 45, 55, 120],
        labels=[
            "1-18",
            "19-25",
            "26-35",
            "36-45",
            "46-55",
            "56+"
        ]
    )

    if groups.isna().any():
        raise DashboardSummaryError(
            "Age values must be between 1 and 120."
        )

    summary = (
        groups.value_counts(sort=False)
        .rename_axis("Age Group")
        .reset_index(name="Customers")
    )

    summary["Percentage"] = (
        summary["Customers"] / len(dataset) * 100
    ).round(2)

    return summary


def build_customer_summary(dataset):
    """Generate demographic summaries."""

    return {
        "gender_distribution": build_gender_summary(
            dataset
        ),
        "age_distribution": build_age_summary(
            dataset
        )
    }


def build_segment_summary(segment_insights):
    """Prepare segment statistics and dashboard metrics."""

    if (
        not isinstance(segment_insights, pd.DataFrame)
        or segment_insights.empty
    ):
        raise DashboardSummaryError(
            "Segment insights cannot be empty."
        )

    required = [
        "Cluster",
        "Segment Name",
        "Customers",
        "Percentage",
        "Average Age",
        "Average Income (k$)",
        "Average Spending Score",
        "Income Level",
        "Spending Level",
        "Color"
    ]

    missing = [
        column for column in required
        if column not in segment_insights.columns
    ]

    if missing:
        raise DashboardSummaryError(
            f"Missing segment columns: {missing}"
        )

    table = segment_insights[required].copy()

    table = table.sort_values(
        ["Customers", "Cluster"],
        ascending=[False, True]
    ).reset_index(drop=True)

    largest_count = table["Customers"].max()

    largest = table.loc[
        table["Customers"] == largest_count
    ]

    largest_names = largest["Segment Name"].tolist()

    total_customers = int(table["Customers"].sum())

    metrics = {
        "total_segments": int(len(table)),

        "largest_segment": ", ".join(largest_names),

        "largest_segment_share": round(
            float(largest_count) / total_customers * 100,
            2
        )
    }

    return {
        "metrics": metrics,

        "cards": build_metric_cards(
            "segmentation",
            metrics
        ),

        "segment_table": table,

        "largest_segments": largest_names,

        "largest_segment_tied": len(largest_names) > 1,

        "total_customers": total_customers
    }


def build_business_summary(business_result):
    """Prepare business opportunity dashboard metrics."""

    summary = business_result["summary"]

    metrics = {
        "total_opportunities":
            summary["total_opportunities"],

        "high_priority":
            summary["high_priority"],

        "highest_score":
            summary["highest_score"]
    }

    return {
        "metrics": metrics,

        "cards": build_metric_cards(
            "business",
            metrics
        ),

        "priority_summary":
            business_result["priority_summary"].copy(),

        "opportunity_table":
            business_result["opportunity_table"].copy(),

        "top_segments":
            list(summary["top_segments"]),

        "disclaimer":
            business_result["opportunity_disclaimer"]
    }


def run_dashboard_summaries(
    dataset=None,
    model_result=None,
    selected_features=None
):
    """Generate summaries for the active dashboard state."""

    kpis = run_dashboard_kpis(
        dataset,
        model_result,
        selected_features
    )

    result = {
        **kpis,

        "customer_summary": None,

        "segment_summary": None,

        "business_summary": None
    }

    if kpis["has_dataset"]:

        result["customer_summary"] = (
            build_customer_summary(dataset)
        )

    if kpis["has_model"]:

        business = run_business_opportunities(
            model_result["segmented_dataset"]
        )

        insights = business["strategy_results"][
            "insights"
        ]["segment_insights"]

        result["segment_summary"] = (
            build_segment_summary(insights)
        )

        result["business_summary"] = (
            build_business_summary(business)
        )

    return result
