
"""Interactive visualizations for customer prediction."""

import numpy as np
import plotly.graph_objects as go

from src.visualizations import apply_chart_theme

from src.cluster_visualization import (
    create_2d_cluster_chart
)

from src.cluster_visualization_3d import (
    create_3d_cluster_chart
)

from src.prediction_explanation import (
    run_prediction_explanation
)


CUSTOMER_COLOR = "#DC2626"
CENTROID_COLOR = "#0F172A"
SECONDARY_COLOR = "#94A3B8"

CHART_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "segmentiq_prediction",
        "scale": 2
    }
}


class PredictionVisualizationError(ValueError):
    """Raised when prediction visualization fails."""


def create_customer_position_chart(
    prediction,
    training_result
):
    """Display the new customer among existing clusters."""

    features = prediction["features"]

    dataset = training_result["segmented_dataset"]

    centroids = training_result["original_centroids"]

    values = prediction["original_matrix"].iloc[0]

    customer_name = "New Customer"

    if len(features) == 2:

        x, y = features

        figure = create_2d_cluster_chart(
            dataset,
            x_feature=x,
            y_feature=y,
            show_centroids=True,
            original_centroids=centroids
        )

        figure.add_trace(go.Scatter(
            x=[float(values[x])],
            y=[float(values[y])],
            mode="markers",
            name=customer_name,
            marker={
                "size": 19,
                "color": CUSTOMER_COLOR,
                "symbol": "star",
                "line": {
                    "color": "#FFFFFF",
                    "width": 2
                }
            },
            hovertemplate=(
                f"{x}: %{{x:.2f}}<br>"
                f"{y}: %{{y:.2f}}<br>"
                "New customer<extra></extra>"
            )
        ))

        figure.add_trace(go.Scatter(
            x=[
                float(values[x]),
                prediction["original_centroid"][x]
            ],
            y=[
                float(values[y]),
                prediction["original_centroid"][y]
            ],
            mode="lines",
            name="Assigned Centroid Connection",
            line={
                "color": CUSTOMER_COLOR,
                "dash": "dash",
                "width": 2
            },
            hoverinfo="skip"
        ))

    elif len(features) == 3:

        x, y, z = features

        figure = create_3d_cluster_chart(
            dataset,
            x_feature=x,
            y_feature=y,
            z_feature=z,
            show_centroids=True,
            original_centroids=centroids
        )

        figure.add_trace(go.Scatter3d(
            x=[float(values[x])],
            y=[float(values[y])],
            z=[float(values[z])],
            mode="markers",
            name=customer_name,
            marker={
                "size": 9,
                "color": CUSTOMER_COLOR,
                "symbol": "diamond",
                "line": {
                    "color": "#FFFFFF",
                    "width": 2
                }
            },
            hovertemplate=(
                f"{x}: %{{x:.2f}}<br>"
                f"{y}: %{{y:.2f}}<br>"
                f"{z}: %{{z:.2f}}<br>"
                "New customer<extra></extra>"
            )
        ))

        figure.add_trace(go.Scatter3d(
            x=[
                float(values[x]),
                prediction["original_centroid"][x]
            ],
            y=[
                float(values[y]),
                prediction["original_centroid"][y]
            ],
            z=[
                float(values[z]),
                prediction["original_centroid"][z]
            ],
            mode="lines",
            name="Assigned Centroid Connection",
            line={
                "color": CUSTOMER_COLOR,
                "dash": "dash",
                "width": 4
            },
            hoverinfo="skip"
        ))

    else:

        raise PredictionVisualizationError(
            "Two or three model features are required."
        )

    figure.update_layout(
        title="New Customer Position and Assigned Centroid"
    )

    return figure


def create_centroid_distance_chart(distance_table):
    """Compare distances to every cluster centroid."""

    if distance_table.empty:

        raise PredictionVisualizationError(
            "Centroid distances are unavailable."
        )

    table = distance_table.sort_values("Rank")

    colors = [
        color if predicted else SECONDARY_COLOR
        for color, predicted in zip(
            table["Color"],
            table["Is Predicted"]
        )
    ]

    labels = [
        f"{name} | Cluster {cluster}"
        for name, cluster in zip(
            table["Segment Name"],
            table["Cluster"]
        )
    ]

    figure = go.Figure(go.Bar(
        x=table["Distance"].tolist(),
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[
            f"{value:.4f}"
            for value in table["Distance"]
        ],
        textposition="auto",
        customdata=table["Rank"].tolist(),
        hovertemplate=(
            "%{y}<br>"
            "Distance: %{x:.4f}<br>"
            "Rank: %{customdata}"
            "<extra></extra>"
        )
    ))

    figure.update_layout(
        title="Distance to Each Cluster Centroid",
        xaxis_title="Standardized Euclidean Distance",
        yaxis_title="Customer Segment",
        showlegend=False
    )

    figure.update_yaxes(autorange="reversed")

    return apply_chart_theme(figure, height=450)


def create_customer_centroid_comparison_chart(
    prediction
):
    """Compare customer and centroid standardized values."""

    features = prediction["features"]

    customer_values = prediction[
        "scaled_matrix"
    ].iloc[0].tolist()

    centroid_values = [
        prediction["scaled_centroid"][feature]
        for feature in features
    ]

    figure = go.Figure()

    figure.add_trace(go.Bar(
        name="New Customer",
        x=features,
        y=customer_values,
        marker_color=CUSTOMER_COLOR,
        hovertemplate=(
            "%{x}<br>"
            "Customer: %{y:.4f}"
            "<extra></extra>"
        )
    ))

    figure.add_trace(go.Bar(
        name="Assigned Centroid",
        x=features,
        y=centroid_values,
        marker_color=CENTROID_COLOR,
        hovertemplate=(
            "%{x}<br>"
            "Centroid: %{y:.4f}"
            "<extra></extra>"
        )
    ))

    figure.update_layout(
        title="Customer vs Assigned Centroid",
        barmode="group",
        xaxis_title="Model Feature",
        yaxis_title="Standardized Value"
    )

    figure.add_hline(
        y=0,
        line_dash="dot",
        line_color=SECONDARY_COLOR
    )

    return apply_chart_theme(figure, height=400)


def create_feature_contribution_chart(
    feature_distances
):
    """Display contributions to squared centroid distance."""

    if feature_distances.empty:

        raise PredictionVisualizationError(
            "Feature distance information is unavailable."
        )

    table = feature_distances.sort_values(
        "Contribution (%)",
        ascending=False
    )

    figure = go.Figure(go.Bar(
        x=table["Contribution (%)"].tolist(),
        y=table["Feature"].tolist(),
        orientation="h",
        marker_color="#2563EB",
        text=[
            f"{value:.2f}%"
            for value in table["Contribution (%)"]
        ],
        textposition="auto",
        hovertemplate=(
            "%{y}<br>"
            "Contribution: %{x:.2f}%"
            "<extra></extra>"
        )
    ))

    figure.update_layout(
        title="Feature Contributions to Squared Distance",
        xaxis_title="Contribution (%)",
        yaxis_title="Model Feature",
        showlegend=False
    )

    figure.update_xaxes(range=[0, 105])

    figure.update_yaxes(autorange="reversed")

    if np.isclose(
        table["Squared Difference"].sum(),
        0,
        atol=1e-12,
        rtol=0
    ):

        figure.add_annotation(
            text="Customer is approximately at the centroid.",
            x=0.5,
            y=1.08,
            xref="paper",
            yref="paper",
            showarrow=False
        )

    return apply_chart_theme(figure, height=350)


def export_prediction_chart_html(figure):
    """Export an interactive standalone HTML chart."""

    if not isinstance(figure, go.Figure):

        raise PredictionVisualizationError(
            "A valid Plotly figure is required."
        )

    return figure.to_html(
        full_html=True,
        include_plotlyjs=True,
        config=CHART_CONFIG
    )


def build_prediction_charts(
    result,
    training_result
):
    """Build charts from an existing prediction result."""

    prediction = result["prediction"]

    analysis = result["distance_analysis"]

    return {
        "customer_position":
            create_customer_position_chart(
                prediction,
                training_result
            ),

        "centroid_distances":
            create_centroid_distance_chart(
                analysis["distance_table"]
            ),

        "centroid_comparison":
            create_customer_centroid_comparison_chart(
                prediction
            ),

        "feature_contributions":
            create_feature_contribution_chart(
                analysis["feature_distances"]
            )
    }


def run_prediction_visualizations(
    customer_data,
    training_result,
    training_df=None
):
    """Run prediction and generate interactive charts."""

    result = run_prediction_explanation(
        customer_data,
        training_result,
        training_df
    )

    charts = build_prediction_charts(
        result,
        training_result
    )

    return {
        **result,

        "charts": charts,

        "chart_config": CHART_CONFIG.copy(),

        "visualization_dimensions":
            result["prediction"]["n_features"],

        "visualization_note": (
            "Customer position is displayed in original "
            "feature units. Model assignment and centroid "
            "distances are calculated in standardized "
            "feature space."
        )
    }
