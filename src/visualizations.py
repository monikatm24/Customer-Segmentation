
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.eda import (
    get_gender_distribution,
    get_age_distribution,
    get_gender_statistics
)


# ========================================
# SegmentIQ visualization theme
# ========================================

PRIMARY_COLOR = "#2563EB"
SECONDARY_COLOR = "#0D9488"
TEXT_COLOR = "#0F172A"
GRID_COLOR = "#E2E8F0"

COLOR_PALETTE = [
    "#2563EB",
    "#0D9488",
    "#F59E0B",
    "#8B5CF6",
    "#EC4899",
    "#64748B"
]

GENDER_COLORS = {
    "Male": "#2563EB",
    "Female": "#0D9488",
    "Other": "#8B5CF6",
    "Prefer not to say": "#64748B"
}

INCOME_COLUMN = "Annual Income (k$)"
SPENDING_COLUMN = "Spending Score (1-100)"


# ========================================
# Apply consistent chart styling
# ========================================

def apply_chart_theme(fig, height=350):

    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",

        font=dict(
            family="Arial, sans-serif",
            size=12,
            color=TEXT_COLOR
        ),

        title=dict(
            font=dict(
                size=17,
                color=TEXT_COLOR
            ),
            x=0.02
        ),

        margin=dict(
            l=30,
            r=30,
            t=60,
            b=40
        ),

        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.15,
            xanchor="center",
            x=0.5
        ),

        hoverlabel=dict(
            bgcolor="#0F172A",
            font_color="#FFFFFF"
        ),

        colorway=COLOR_PALETTE
    )

    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zeroline=False
    )

    return fig


# ========================================
# Empty chart handling
# ========================================

def create_empty_chart(title):

    fig = go.Figure()

    fig.update_layout(title=title)

    fig.add_annotation(
        text="No customer records available",
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(
            size=15,
            color="#64748B"
        )
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    return apply_chart_theme(fig)


# ========================================
# DEMOGRAPHIC ANALYSIS
# ========================================


# Age distribution histogram

def create_age_histogram(df):

    if df.empty:
        return create_empty_chart(
            "Customer Age Distribution"
        )

    fig = px.histogram(
        df,
        x="Age",
        nbins=15,
        title="Customer Age Distribution",
        color_discrete_sequence=[PRIMARY_COLOR],
        labels={"Age": "Age (years)"}
    )

    fig.update_traces(
        marker_line_color="#FFFFFF",
        marker_line_width=1,
        hovertemplate=(
            "Age interval: %{x}<br>"
            "Customers: %{y}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        bargap=0.05,
        showlegend=False
    )

    fig.update_yaxes(
        title="Number of Customers",
        rangemode="tozero"
    )

    return apply_chart_theme(fig)


# Gender distribution donut chart

def create_gender_donut(df):

    if df.empty:
        return create_empty_chart(
            "Gender Distribution"
        )

    distribution = get_gender_distribution(df)

    fig = px.pie(
        distribution,
        names="Gender",
        values="Customers",
        hole=0.62,
        title="Gender Distribution",
        color="Gender",
        color_discrete_map=GENDER_COLORS
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent",

        marker=dict(
            line=dict(
                color="#FFFFFF",
                width=2
            )
        ),

        hovertemplate=(
            "Gender: %{label}<br>"
            "Customers: %{value}<br>"
            "Percentage: %{percent}"
            "<extra></extra>"
        )
    )

    fig.add_annotation(
        text=f"<b>{len(df)}</b><br>Customers",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(
            size=16,
            color=TEXT_COLOR
        )
    )

    return apply_chart_theme(fig)


# Customer age group chart

def create_age_group_chart(df):

    if df.empty:
        return create_empty_chart(
            "Customer Age Groups"
        )

    distribution = get_age_distribution(df)

    fig = px.bar(
        distribution,
        x="Customers",
        y="Age Group",
        orientation="h",
        title="Customer Age Groups",
        text="Customers",
        color_discrete_sequence=[PRIMARY_COLOR],
        custom_data=["Percentage"]
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "Age group: %{y}<br>"
            "Customers: %{x}<br>"
            "Percentage: %{customdata[0]:.2f}%"
            "<extra></extra>"
        )
    )

    fig.update_yaxes(
        autorange="reversed",
        categoryorder="array",
        categoryarray=distribution[
            "Age Group"
        ].astype(str).tolist()
    )

    fig.update_xaxes(
        title="Number of Customers",
        range=[
            0,
            max(
                1,
                distribution["Customers"].max() * 1.2
            )
        ]
    )

    fig.update_layout(showlegend=False)

    return apply_chart_theme(fig, height=400)


# Age distribution by gender

def create_age_gender_boxplot(df):

    if df.empty:
        return create_empty_chart(
            "Age Distribution by Gender"
        )

    fig = px.box(
        df,
        x="Gender",
        y="Age",
        color="Gender",
        title="Age Distribution by Gender",
        color_discrete_map=GENDER_COLORS,
        points="outliers",
        labels={"Age": "Age (years)"}
    )

    fig.update_layout(showlegend=False)

    return apply_chart_theme(fig)


# Average spending score by gender

def create_gender_spending_chart(df):

    if df.empty:
        return create_empty_chart(
            "Average Spending Score by Gender"
        )

    statistics = get_gender_statistics(df)

    fig = px.bar(
        statistics,
        x="Gender",
        y="Average Spending Score",
        color="Gender",
        title="Average Spending Score by Gender",
        color_discrete_map=GENDER_COLORS,
        text="Average Spending Score",
        custom_data=["Customers"]
    )

    fig.update_traces(
        texttemplate="%{y:.2f}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "Gender: %{x}<br>"
            "Average spending score: %{y:.2f}<br>"
            "Customers: %{customdata[0]}"
            "<extra></extra>"
        )
    )

    fig.update_yaxes(
        title="Average Spending Score",
        range=[0, 110]
    )

    fig.update_layout(showlegend=False)

    return apply_chart_theme(fig)


# ========================================
# INCOME AND SPENDING ANALYSIS
# ========================================


# 1. Annual income histogram

def create_income_histogram(df):

    if df.empty:
        return create_empty_chart(
            "Annual Income Distribution"
        )

    fig = px.histogram(
        df,
        x=INCOME_COLUMN,
        nbins=15,
        title="Annual Income Distribution",
        color_discrete_sequence=[PRIMARY_COLOR],
        labels={
            INCOME_COLUMN: "Annual Income (k$)"
        }
    )

    fig.update_traces(
        marker_line_color="#FFFFFF",
        marker_line_width=1,
        hovertemplate=(
            "Income interval: %{x}<br>"
            "Customers: %{y}"
            "<extra></extra>"
        )
    )

    average_income = float(
        df[INCOME_COLUMN].mean()
    )

    fig.add_vline(
        x=average_income,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Mean: {average_income:.2f}",
        annotation_position="top right"
    )

    fig.update_layout(
        bargap=0.05,
        showlegend=False
    )

    fig.update_yaxes(
        title="Number of Customers",
        rangemode="tozero"
    )

    return apply_chart_theme(fig)


# 2. Spending score histogram

def create_spending_histogram(df):

    if df.empty:
        return create_empty_chart(
            "Spending Score Distribution"
        )

    fig = px.histogram(
        df,
        x=SPENDING_COLUMN,
        nbins=15,
        title="Spending Score Distribution",
        color_discrete_sequence=[SECONDARY_COLOR],
        labels={
            SPENDING_COLUMN: "Spending Score (1-100)"
        }
    )

    fig.update_traces(
        marker_line_color="#FFFFFF",
        marker_line_width=1,
        hovertemplate=(
            "Spending interval: %{x}<br>"
            "Customers: %{y}"
            "<extra></extra>"
        )
    )

    average_spending = float(
        df[SPENDING_COLUMN].mean()
    )

    fig.add_vline(
        x=average_spending,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Mean: {average_spending:.2f}",
        annotation_position="top right"
    )

    fig.update_layout(
        bargap=0.05,
        showlegend=False
    )

    fig.update_xaxes(range=[0, 101])

    fig.update_yaxes(
        title="Number of Customers",
        rangemode="tozero"
    )

    return apply_chart_theme(fig)


# 3. Annual income versus spending score

def create_income_spending_scatter(df):

    if df.empty:
        return create_empty_chart(
            "Annual Income vs Spending Score"
        )

    fig = px.scatter(
        df,
        x=INCOME_COLUMN,
        y=SPENDING_COLUMN,
        color="Gender",
        color_discrete_map=GENDER_COLORS,

        title="Annual Income vs Spending Score",

        hover_data={
            "CustomerID": True,
            "Age": True,
            "Gender": True,
            INCOME_COLUMN: ":.2f",
            SPENDING_COLUMN: ":.2f"
        },

        labels={
            INCOME_COLUMN: "Annual Income (k$)",
            SPENDING_COLUMN: "Spending Score (1-100)"
        }
    )

    fig.update_traces(
        marker=dict(
            size=9,
            opacity=0.8,
            line=dict(
                width=0.7,
                color="#FFFFFF"
            )
        )
    )

    fig.update_yaxes(range=[0, 105])

    return apply_chart_theme(
        fig,
        height=450
    )


# 4. Annual income by gender

def create_income_gender_boxplot(df):

    if df.empty:
        return create_empty_chart(
            "Annual Income by Gender"
        )

    fig = px.box(
        df,
        x="Gender",
        y=INCOME_COLUMN,
        color="Gender",
        color_discrete_map=GENDER_COLORS,
        title="Annual Income by Gender",
        points="outliers",

        labels={
            INCOME_COLUMN: "Annual Income (k$)"
        }
    )

    fig.update_layout(showlegend=False)

    return apply_chart_theme(fig)


# 5. Spending score by gender

def create_spending_gender_boxplot(df):

    if df.empty:
        return create_empty_chart(
            "Spending Score by Gender"
        )

    fig = px.box(
        df,
        x="Gender",
        y=SPENDING_COLUMN,
        color="Gender",
        color_discrete_map=GENDER_COLORS,
        title="Spending Score by Gender",
        points="outliers",

        labels={
            SPENDING_COLUMN: "Spending Score (1-100)"
        }
    )

    fig.update_yaxes(range=[0, 105])

    fig.update_layout(showlegend=False)

    return apply_chart_theme(fig)


# 6. Average spending score by age group

def create_age_spending_chart(df):

    if df.empty:
        return create_empty_chart(
            "Average Spending Score by Age Group"
        )

    analysis_df = df.copy()

    age_bins = [
        0, 17, 25, 35, 45, 55, 65, 120
    ]

    age_labels = [
        "Under 18",
        "18-25",
        "26-35",
        "36-45",
        "46-55",
        "56-65",
        "66+"
    ]

    analysis_df["Age Group"] = pd.cut(
        analysis_df["Age"],
        bins=age_bins,
        labels=age_labels,
        include_lowest=True
    )

    statistics = (
        analysis_df.groupby(
            "Age Group",
            observed=True
        )
        .agg(
            Customers=("CustomerID", "count"),
            Average_Spending_Score=(
                SPENDING_COLUMN,
                "mean"
            )
        )
        .reset_index()
    )

    statistics["Average_Spending_Score"] = (
        statistics["Average_Spending_Score"]
        .round(2)
    )

    statistics = statistics.rename(
        columns={
            "Average_Spending_Score":
                "Average Spending Score"
        }
    )

    fig = px.bar(
        statistics,
        x="Age Group",
        y="Average Spending Score",
        text="Average Spending Score",
        title="Average Spending Score by Age Group",
        color_discrete_sequence=[SECONDARY_COLOR],
        custom_data=["Customers"],

        category_orders={
            "Age Group": age_labels
        }
    )

    fig.update_traces(
        texttemplate="%{y:.2f}",
        textposition="outside",
        cliponaxis=False,

        hovertemplate=(
            "Age group: %{x}<br>"
            "Average spending score: %{y:.2f}<br>"
            "Customers: %{customdata[0]}"
            "<extra></extra>"
        )
    )

    fig.update_yaxes(
        title="Average Spending Score",
        range=[0, 110]
    )

    fig.update_layout(showlegend=False)

    return apply_chart_theme(
        fig,
        height=400
    )
