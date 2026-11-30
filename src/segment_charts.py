
"""Customer segment distribution and comparison charts."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.segmentation_config import (
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    get_cluster_color
)

from src.segment_naming import run_segment_naming

from src.segment_profiling import (
    validate_profiling_dataset
)

from src.visualizations import apply_chart_theme


class SegmentChartError(ValueError):
    """Raised when segment chart generation fails."""


# 1. Prepare segment statistics

def prepare_chart_data(df):

    validate_profiling_dataset(df)

    result = run_segment_naming(df)

    named = result["named_dataset"]

    summary = (
        named.groupby(
            [CLUSTER_COLUMN, SEGMENT_NAME_COLUMN],
            sort=True,
            observed=True
        )
        .agg(
            Customers=(CLUSTER_COLUMN, "size"),
            Average_Age=(AGE_COLUMN, "mean"),
            Average_Income=(INCOME_COLUMN, "mean"),
            Average_Spending=(SPENDING_COLUMN, "mean")
        )
        .reset_index()
    )

    summary["Percentage"] = (
        summary["Customers"] / len(named) * 100
    ).round(2)

    summary["Color"] = summary[
        CLUSTER_COLUMN
    ].map(get_cluster_color)

    colors = dict(zip(
        summary[SEGMENT_NAME_COLUMN],
        summary["Color"]
    ))

    return {
        "dataset": named,
        "summary": summary,
        "colors": colors,
        "segment_mapping": result["segment_mapping"]
    }


# 2. Customer distribution donut chart

def create_segment_distribution_chart(df):

    prepared = prepare_chart_data(df)

    summary = prepared["summary"]

    fig = go.Figure(
        go.Pie(
            labels=summary[
                SEGMENT_NAME_COLUMN
            ].tolist(),
            values=summary["Customers"].tolist(),
            hole=0.55,
            marker={
                "colors": summary["Color"].tolist()
            },
            textinfo="percent",
            sort=False,
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Customers: %{value}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            )
        )
    )

    fig = apply_chart_theme(fig, height=420)

    fig.update_layout(
        title="Customer Segment Distribution",
        annotations=[{
            "text": f"<b>{len(df)}</b><br>Customers",
            "x": 0.5,
            "y": 0.5,
            "showarrow": False
        }]
    )

    return fig


# 3. Customer count comparison

def create_segment_size_chart(df):

    prepared = prepare_chart_data(df)

    summary = prepared["summary"]

    fig = px.bar(
        summary,
        x="Customers",
        y=SEGMENT_NAME_COLUMN,
        color=SEGMENT_NAME_COLUMN,
        color_discrete_map=prepared["colors"],
        orientation="h",
        text="Customers",
        title="Customers per Segment"
    )

    fig.update_traces(textposition="outside")

    fig.update_layout(
        showlegend=False,
        xaxis_title="Number of Customers",
        yaxis_title="Customer Segment"
    )

    return apply_chart_theme(fig, height=420)


# 4. Reusable numerical comparison chart

COMPARISON_FEATURES = {
    AGE_COLUMN: (
        "Average_Age",
        "Average Age by Segment",
        "Age (years)"
    ),
    INCOME_COLUMN: (
        "Average_Income",
        "Average Income by Segment",
        "Annual Income (k$)"
    ),
    SPENDING_COLUMN: (
        "Average_Spending",
        "Average Spending Score by Segment",
        "Spending Score (1-100)"
    )
}


def create_feature_comparison_chart(df, feature):

    if feature not in COMPARISON_FEATURES:
        raise SegmentChartError(
            f"Unsupported comparison feature: {feature}"
        )

    prepared = prepare_chart_data(df)

    column, title, axis_label = (
        COMPARISON_FEATURES[feature]
    )

    summary = prepared["summary"].copy()

    summary[column] = summary[column].round(2)

    fig = px.bar(
        summary,
        x=SEGMENT_NAME_COLUMN,
        y=column,
        color=SEGMENT_NAME_COLUMN,
        color_discrete_map=prepared["colors"],
        text=column,
        title=title
    )

    fig.update_traces(textposition="outside")

    fig.add_hline(
        y=float(df[feature].mean()),
        line_dash="dash",
        line_color="#64748B",
        annotation_text="Overall average"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Customer Segment",
        yaxis_title=axis_label
    )

    fig.update_xaxes(tickangle=-25)

    return apply_chart_theme(fig, height=450)


def create_income_comparison_chart(df):

    return create_feature_comparison_chart(
        df, INCOME_COLUMN
    )


def create_spending_comparison_chart(df):

    return create_feature_comparison_chart(
        df, SPENDING_COLUMN
    )


def create_age_comparison_chart(df):

    return create_feature_comparison_chart(
        df, AGE_COLUMN
    )


# 5. Gender distribution

def get_segment_gender_distribution(df):

    prepared = prepare_chart_data(df)

    named = prepared["dataset"]

    distribution = (
        named.groupby(
            [
                CLUSTER_COLUMN,
                SEGMENT_NAME_COLUMN,
                GENDER_COLUMN
            ],
            observed=True,
            sort=True
        )
        .size()
        .reset_index(name="Customers")
    )

    totals = distribution.groupby(
        CLUSTER_COLUMN
    )["Customers"].transform("sum")

    distribution["Percentage"] = (
        distribution["Customers"] / totals * 100
    )

    return distribution


def create_gender_comparison_chart(
    df,
    percentage=False
):

    if not isinstance(percentage, bool):
        raise SegmentChartError(
            "percentage must be True or False."
        )

    distribution = (
        get_segment_gender_distribution(df)
    )

    y_column = (
        "Percentage" if percentage
        else "Customers"
    )

    gender_colors = {
        "Male": "#2563EB",
        "Female": "#0D9488",
        "Other": "#7C3AED",
        "Prefer not to say": "#64748B"
    }

    fig = px.bar(
        distribution,
        x=SEGMENT_NAME_COLUMN,
        y=y_column,
        color=GENDER_COLUMN,
        color_discrete_map=gender_colors,
        barmode="stack",
        title="Gender Distribution by Segment",
        hover_data={
            "Customers": True,
            "Percentage": ":.2f"
        }
    )

    fig.update_layout(
        xaxis_title="Customer Segment",
        yaxis_title=(
            "Percentage (%)"
            if percentage
            else "Number of Customers"
        )
    )

    fig.update_xaxes(tickangle=-25)

    if percentage:
        fig.update_yaxes(range=[0, 100])

    return apply_chart_theme(fig, height=450)


# 6. Segment characteristic heatmap

def get_segment_characteristics(df):

    prepared = prepare_chart_data(df)

    summary = prepared["summary"]

    columns = [
        "Average_Age",
        "Average_Income",
        "Average_Spending"
    ]

    actual = summary.set_index(
        SEGMENT_NAME_COLUMN
    )[columns].copy()

    actual.columns = [
        "Average Age",
        "Average Income",
        "Average Spending"
    ]

    # Normalize each feature independently.
    minimum = actual.min()
    maximum = actual.max()

    ranges = (maximum - minimum).replace(0, 1)

    normalized = (actual - minimum) / ranges

    return {
        "actual": actual,
        "normalized": normalized
    }


def create_segment_heatmap(df):

    characteristics = get_segment_characteristics(df)

    actual = characteristics["actual"]

    normalized = characteristics["normalized"]

    fig = go.Figure(
        go.Heatmap(
            z=normalized.to_numpy().tolist(),
            x=normalized.columns.tolist(),
            y=normalized.index.tolist(),
            customdata=actual.to_numpy().tolist(),
            text=actual.round(2).to_numpy().tolist(),
            texttemplate="%{text}",
            colorscale="Blues",
            zmin=0,
            zmax=1,
            colorbar={
                "title": "Relative level"
            },
            hovertemplate=(
                "<b>%{y}</b><br>"
                "%{x}: %{customdata:.2f}<br>"
                "Relative level: %{z:.2f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="Customer Segment Characteristics",
        xaxis_title="Customer Features",
        yaxis_title="Customer Segment"
    )

    return apply_chart_theme(fig, height=450)


# 7. Complete chart pipeline

def run_segment_charts(segmented_dataset):

    prepared = prepare_chart_data(
        segmented_dataset
    )

    charts = {
        "distribution":
            create_segment_distribution_chart(
                segmented_dataset
            ),

        "segment_size":
            create_segment_size_chart(
                segmented_dataset
            ),

        "income":
            create_income_comparison_chart(
                segmented_dataset
            ),

        "spending":
            create_spending_comparison_chart(
                segmented_dataset
            ),

        "age":
            create_age_comparison_chart(
                segmented_dataset
            ),

        "gender":
            create_gender_comparison_chart(
                segmented_dataset
            ),

        "gender_percentage":
            create_gender_comparison_chart(
                segmented_dataset,
                percentage=True
            ),

        "heatmap":
            create_segment_heatmap(
                segmented_dataset
            )
    }

    return {
        "status": "success",
        "charts": charts,
        "summary": prepared["summary"],
        "named_dataset": prepared["dataset"],
        "color_mapping": prepared["colors"],
        "segment_mapping": prepared["segment_mapping"],
        "total_customers": len(segmented_dataset),
        "total_segments": len(prepared["summary"])
    }
