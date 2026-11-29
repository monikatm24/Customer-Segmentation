
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import NUMERICAL_FEATURES

from src.eda import get_correlation_matrix

from src.visualizations import (
    apply_chart_theme,
    create_empty_chart,
    GENDER_COLORS,
    INCOME_COLUMN,
    SPENDING_COLUMN
)


# ========================================
# Feature display labels
# ========================================

FEATURE_LABELS = {
    "Age": "Age",
    "Annual Income (k$)": "Annual Income (k$)",
    "Spending Score (1-100)": "Spending Score"
}


# ========================================
# 1. Correlation heatmap
# ========================================

def create_correlation_heatmap(df):

    if df.empty:
        return create_empty_chart(
            "Feature Correlation Heatmap"
        )

    correlation_matrix = get_correlation_matrix(df)

    labels = [
        FEATURE_LABELS.get(feature, feature)
        for feature in correlation_matrix.columns
    ]

    text_values = [
        [
            "N/A" if pd.isna(value)
            else f"{value:.2f}"
            for value in row
        ]
        for row in correlation_matrix.to_numpy()
    ]

    figure = go.Figure(
        data=go.Heatmap(
            z=correlation_matrix.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[
                [0.0, "#DC2626"],
                [0.5, "#FFFFFF"],
                [1.0, "#2563EB"]
            ],
            text=text_values,
            texttemplate="%{text}",
            textfont={
                "size": 14
            },
            colorbar={
                "title": "Correlation"
            },
            hovertemplate=(
                "%{y} vs %{x}"
                "<br>Correlation: %{z:.4f}"
                "<extra></extra>"
            )
        )
    )

    figure.update_layout(
        title="Feature Correlation Heatmap"
    )

    figure = apply_chart_theme(
        figure,
        height=450
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    figure.update_layout(
        margin={
            "l": 100,
            "r": 40,
            "t": 65,
            "b": 60
        }
    )

    return figure


# ========================================
# 2. Scatter plot matrix
# ========================================

def create_scatter_matrix(df):

    if df.empty:
        return create_empty_chart(
            "Customer Feature Scatter Matrix"
        )

    figure = px.scatter_matrix(
        df,
        dimensions=NUMERICAL_FEATURES,
        color="Gender",
        color_discrete_map=GENDER_COLORS,
        hover_data=["CustomerID"],
        labels=FEATURE_LABELS,
        title="Customer Feature Scatter Matrix"
    )

    figure.update_traces(
        diagonal_visible=False,
        marker={
            "size": 6,
            "opacity": 0.75
        }
    )

    figure = apply_chart_theme(
        figure,
        height=650
    )

    return figure


# ========================================
# 3. Age vs annual income scatter plot
# ========================================

def create_age_income_scatter(df):

    if df.empty:
        return create_empty_chart(
            "Age vs Annual Income"
        )

    figure = px.scatter(
        df,
        x="Age",
        y=INCOME_COLUMN,
        color="Gender",
        color_discrete_map=GENDER_COLORS,
        hover_data=[
            "CustomerID",
            SPENDING_COLUMN
        ],
        labels={
            "Age": "Age (years)",
            INCOME_COLUMN: "Annual Income (k$)",
            SPENDING_COLUMN: "Spending Score"
        },
        title="Age vs Annual Income"
    )

    figure.update_traces(
        marker={
            "size": 9,
            "opacity": 0.75,
            "line": {
                "width": 0.5,
                "color": "#FFFFFF"
            }
        }
    )

    figure = apply_chart_theme(
        figure,
        height=400
    )

    return figure


# ========================================
# 4. Age vs spending score scatter plot
# ========================================

def create_age_spending_scatter(df):

    if df.empty:
        return create_empty_chart(
            "Age vs Spending Score"
        )

    figure = px.scatter(
        df,
        x="Age",
        y=SPENDING_COLUMN,
        color="Gender",
        color_discrete_map=GENDER_COLORS,
        hover_data=[
            "CustomerID",
            INCOME_COLUMN
        ],
        labels={
            "Age": "Age (years)",
            INCOME_COLUMN: "Annual Income (k$)",
            SPENDING_COLUMN: "Spending Score"
        },
        title="Age vs Spending Score"
    )

    figure.update_traces(
        marker={
            "size": 9,
            "opacity": 0.75,
            "line": {
                "width": 0.5,
                "color": "#FFFFFF"
            }
        }
    )

    figure = apply_chart_theme(
        figure,
        height=400
    )

    return figure


# ========================================
# 5. Correlation interpretation
# ========================================

def interpret_correlation(value):

    # Handle undefined correlation values
    if pd.isna(value):
        return "Undefined correlation"

    value = float(value)

    magnitude = abs(value)

    # Handle zero and near-zero correlations
    if magnitude < 0.0001:
        return "No measurable linear correlation"

    # Determine correlation strength
    if magnitude < 0.2:
        strength = "Very weak"

    elif magnitude < 0.4:
        strength = "Weak"

    elif magnitude < 0.6:
        strength = "Moderate"

    elif magnitude < 0.8:
        strength = "Strong"

    else:
        strength = "Very strong"

    # Determine correlation direction
    direction = (
        "positive" if value > 0
        else "negative"
    )

    return (
        f"{strength} {direction} correlation"
    )


# ========================================
# 6. Feature relationship summary
# ========================================

def get_relationship_summary(df):

    expected_columns = [
        "Feature 1",
        "Feature 2",
        "Correlation",
        "Interpretation"
    ]

    # Handle empty datasets
    if df.empty:

        return pd.DataFrame(
            columns=expected_columns
        )

    # Calculate Pearson correlation matrix
    correlation_matrix = get_correlation_matrix(df)

    relationships = []

    # Generate unique feature pairs
    for i, feature_1 in enumerate(
        NUMERICAL_FEATURES
    ):

        for feature_2 in NUMERICAL_FEATURES[i + 1:]:

            value = correlation_matrix.loc[
                feature_1,
                feature_2
            ]

            # Preserve undefined correlations as NaN
            # instead of storing None values
            if pd.isna(value):

                correlation_value = float("nan")

            else:

                correlation_value = round(
                    float(value),
                    4
                )

            relationships.append({
                "Feature 1": FEATURE_LABELS.get(
                    feature_1,
                    feature_1
                ),

                "Feature 2": FEATURE_LABELS.get(
                    feature_2,
                    feature_2
                ),

                "Correlation": correlation_value,

                "Interpretation": interpret_correlation(
                    correlation_value
                )
            })

    # Create relationship summary DataFrame
    summary = pd.DataFrame(
        relationships,
        columns=expected_columns
    )

    # Ensure correlation values always use
    # a numerical data type
    summary["Correlation"] = pd.to_numeric(
        summary["Correlation"],
        errors="coerce"
    ).astype(float)

    # Sort by absolute correlation strength.
    # Undefined correlations remain at the bottom.
    summary = summary.sort_values(
        by="Correlation",
        key=lambda values: pd.to_numeric(
            values,
            errors="coerce"
        ).abs(),
        ascending=False,
        na_position="last"
    )

    return summary.reset_index(drop=True)
