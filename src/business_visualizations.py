
"""Interactive visualizations for Business Intelligence."""

import plotly.express as px
import plotly.graph_objects as go

from src.business_opportunities import (
    run_business_opportunities
)

from src.business_config import (
    BUSINESS_CHART_HEIGHT,
    PRIORITY_COLORS
)

from src.visualizations import apply_chart_theme


CHART_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "segmentiq_business",
        "scale": 2
    }
}


def finalize_chart(figure):

    return apply_chart_theme(
        figure,
        height=BUSINESS_CHART_HEIGHT
    )


def create_segment_comparison_chart(insights):
    """Compare segment income and spending characteristics."""

    colors = dict(zip(
        insights["Segment Name"],
        insights["Color"]
    ))

    figure = px.scatter(
        insights,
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
        size_max=65,
        title="Customer Segment Positioning"
    )

    return finalize_chart(figure)


def create_segment_difference_chart(insights):
    """Compare segment metrics against dataset averages."""

    figure = go.Figure()

    figure.add_trace(go.Bar(
        name="Income Difference (k$)",
        x=insights["Segment Name"],
        y=insights["Income Difference"],
        marker_color="#2563EB",
        yaxis="y"
    ))

    figure.add_trace(go.Bar(
        name="Spending Difference (points)",
        x=insights["Segment Name"],
        y=insights["Spending Difference"],
        marker_color="#0D9488",
        yaxis="y2"
    ))

    figure.update_layout(
        title="Differences from Overall Customer Averages",
        barmode="group",
        yaxis={
            "title": "Income difference (k$)"
        },
        yaxis2={
            "title": "Spending difference (points)",
            "overlaying": "y",
            "side": "right",
            "showgrid": False
        }
    )

    figure.update_traces(
        offsetgroup="income",
        selector={"name": "Income Difference (k$)"}
    )

    figure.update_traces(
        offsetgroup="spending",
        selector={"name": "Spending Difference (points)"}
    )

    return finalize_chart(figure)


def create_marketing_focus_chart(summary):
    """Display customer coverage by suggested marketing focus."""

    figure = px.bar(
        summary,
        x="Customers",
        y="Marketing Focus",
        orientation="h",
        text="Customers",
        hover_data=["Segments", "Percentage"],
        title="Suggested Marketing Focus by Customer Coverage",
        color_discrete_sequence=["#2563EB"]
    )

    figure.update_yaxes(autorange="reversed")

    return finalize_chart(figure)


def create_opportunity_ranking_chart(table):
    """Display ranked heuristic opportunity scores."""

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
        title="Heuristic Opportunity Rankings"
    )

    figure.update_xaxes(
        range=[0, 105],
        title="Opportunity score (0–100)"
    )

    figure.update_yaxes(
        categoryorder="array",
        categoryarray=table["Segment Name"].tolist(),
        autorange="reversed"
    )

    return finalize_chart(figure)


def create_priority_distribution_chart(summary):
    """Display segment distribution by priority."""

    figure = px.pie(
        summary,
        names="Priority",
        values="Segments",
        color="Priority",
        color_discrete_map=PRIORITY_COLORS,
        hole=0.55,
        hover_data=["Customers"],
        title="Opportunity Priority Distribution"
    )

    figure.update_traces(
        textinfo="label+value"
    )

    return finalize_chart(figure)


def create_score_breakdown_chart(table):
    """Explain the components of opportunity scores."""

    figure = go.Figure()

    components = [
        ("Share Contribution", "#2563EB"),
        ("Income Contribution", "#0D9488"),
        ("Spending Contribution", "#8B5CF6")
    ]

    for column, color in components:

        figure.add_trace(go.Bar(
            name=column,
            x=table[column],
            y=table["Segment Name"],
            orientation="h",
            marker_color=color
        ))

    figure.update_layout(
        title="Opportunity Score Breakdown",
        barmode="stack",
        xaxis_title="Weighted score contribution"
    )

    figure.update_xaxes(range=[0, 100])

    figure.update_yaxes(autorange="reversed")

    return finalize_chart(figure)


def export_business_chart_html(figure):
    """Export a standalone interactive chart."""

    return figure.to_html(
        full_html=True,
        include_plotlyjs=True,
        config=CHART_CONFIG
    )


def run_business_visualizations(segmented_dataset):
    """Execute business analysis and generate all charts."""

    result = run_business_opportunities(
        segmented_dataset
    )

    strategies = result["strategy_results"]

    insights = strategies["insights"]["segment_insights"]

    table = result["opportunity_table"]

    charts = {

        "segment_comparison":
            create_segment_comparison_chart(insights),

        "segment_differences":
            create_segment_difference_chart(insights),

        "marketing_focus":
            create_marketing_focus_chart(
                strategies["strategy_summary"]
            ),

        "opportunity_ranking":
            create_opportunity_ranking_chart(table),

        "priority_distribution":
            create_priority_distribution_chart(
                result["priority_summary"]
            ),

        "score_breakdown":
            create_score_breakdown_chart(table)
    }

    return {

        **result,

        "charts": charts,

        "chart_config": CHART_CONFIG.copy(),

        "total_charts": len(charts),

        "visualization_note": (
            "Charts describe observed customer characteristics "
            "and heuristic business priorities. They do not "
            "represent measured financial outcomes."
        )
    }
