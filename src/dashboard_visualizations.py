
"""Interactive dashboard visualizations for SegmentIQ."""

import plotly.express as px

from src.dashboard_model import run_dashboard_model

from src.dashboard_config import DASHBOARD_CHART_HEIGHT

from src.visualizations import (
    apply_chart_theme,
    GENDER_COLORS
)

from src.business_config import PRIORITY_COLORS


CHART_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "segmentiq_dashboard",
        "scale": 2
    }
}


def finalize_chart(figure):
    """Apply consistent dashboard chart styling."""

    return apply_chart_theme(
        figure,
        height=DASHBOARD_CHART_HEIGHT
    )


def create_gender_chart(summary):
    """Visualize customer gender distribution."""

    figure = px.pie(
        summary,
        names="Gender",
        values="Customers",
        color="Gender",
        color_discrete_map=GENDER_COLORS,
        hole=0.55,
        title="Customer Gender Distribution"
    )

    figure.update_traces(
        textinfo="label+percent"
    )

    return finalize_chart(figure)


def create_age_chart(summary):
    """Visualize customer age groups."""

    figure = px.bar(
        summary,
        x="Age Group",
        y="Customers",
        text="Customers",
        color_discrete_sequence=["#2563EB"],
        title="Customer Age Distribution",
        hover_data=["Percentage"]
    )

    figure.update_xaxes(
        categoryorder="array",
        categoryarray=summary["Age Group"].tolist()
    )

    return finalize_chart(figure)


def create_segment_distribution_chart(table):
    """Visualize customer segment distribution."""

    colors = dict(zip(
        table["Segment Name"],
        table["Color"]
    ))

    figure = px.pie(
        table,
        names="Segment Name",
        values="Customers",
        color="Segment Name",
        color_discrete_map=colors,
        hole=0.5,
        title="Customer Segment Distribution"
    )

    figure.update_traces(
        textinfo="percent+value"
    )

    return finalize_chart(figure)


def create_segment_position_chart(table):
    """Compare segment income and spending characteristics."""

    colors = dict(zip(
        table["Segment Name"],
        table["Color"]
    ))

    figure = px.scatter(
        table,
        x="Average Income (k$)",
        y="Average Spending Score",
        size="Customers",
        color="Segment Name",
        color_discrete_map=colors,
        hover_data=[
            "Customers",
            "Percentage",
            "Average Age"
        ],
        size_max=55,
        title="Customer Segment Positioning"
    )

    return finalize_chart(figure)


def create_opportunity_chart(table):
    """Visualize heuristic business opportunity scores."""

    figure = px.bar(
        table,
        x="Opportunity Score",
        y="Segment Name",
        orientation="h",
        color="Priority",
        color_discrete_map=PRIORITY_COLORS,
        text="Opportunity Score",
        hover_data=[
            "Rank",
            "Customers",
            "Opportunity"
        ],
        title="Business Opportunity Rankings"
    )

    figure.update_xaxes(
        range=[0, 105],
        title="Heuristic score (0–100)"
    )

    figure.update_yaxes(
        categoryorder="array",
        categoryarray=table["Segment Name"].tolist(),
        autorange="reversed"
    )

    return finalize_chart(figure)


def create_priority_chart(summary):
    """Visualize segment counts by business priority."""

    figure = px.bar(
        summary,
        x="Priority",
        y="Segments",
        color="Priority",
        color_discrete_map=PRIORITY_COLORS,
        text="Segments",
        hover_data=[
            "Customers",
            "Percentage"
        ],
        title="Business Priority Distribution"
    )

    figure.update_xaxes(
        categoryorder="array",
        categoryarray=["High", "Medium", "Low"]
    )

    figure.update_layout(showlegend=False)

    return finalize_chart(figure)


def export_dashboard_chart_html(figure):
    """Export an interactive dashboard chart."""

    return figure.to_html(
        full_html=True,
        include_plotlyjs=True,
        config=CHART_CONFIG
    )


def run_dashboard_visualizations(
    dataset=None,
    model_result=None,
    selected_features=None
):
    """Generate charts based on dashboard readiness."""

    result = run_dashboard_model(
        dataset,
        model_result,
        selected_features
    )

    charts = {}

    if result["has_dataset"]:

        customer = result["customer_summary"]

        charts["gender_distribution"] = (
            create_gender_chart(
                customer["gender_distribution"]
            )
        )

        charts["age_distribution"] = (
            create_age_chart(
                customer["age_distribution"]
            )
        )

    if result["has_model"]:

        segments = result["segment_summary"][
            "segment_table"
        ]

        business = result["business_summary"]

        charts["segment_distribution"] = (
            create_segment_distribution_chart(
                segments
            )
        )

        charts["segment_positioning"] = (
            create_segment_position_chart(
                segments
            )
        )

        charts["opportunity_ranking"] = (
            create_opportunity_chart(
                business["opportunity_table"]
            )
        )

        charts["priority_distribution"] = (
            create_priority_chart(
                business["priority_summary"]
            )
        )

    return {
        **result,

        "charts": charts,

        "total_charts": len(charts),

        "chart_config": {
            **CHART_CONFIG,
            "toImageButtonOptions":
                CHART_CONFIG["toImageButtonOptions"].copy()
        }
    }
