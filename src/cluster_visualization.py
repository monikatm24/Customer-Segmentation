
"""
Interactive customer cluster visualization.

SegmentIQ - Phase 6, Step 6.4

Features:
- Interactive 2D scatter plots
- Dynamic customer segment names
- Consistent cluster colors
- Configurable visualization axes
- Cluster centroid markers
- Customer hover information
- Visualization validation
- Standalone HTML export
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.segmentation_config import (
    CUSTOMER_ID_COLUMN,
    GENDER_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    DISTANCE_COLUMN,
    SILHOUETTE_COLUMN,
    CENTROID_COLOR,
    CENTROID_SYMBOL,
    CENTROID_SIZE,
    CUSTOMER_MARKER_SIZE,
    CUSTOMER_MARKER_OPACITY,
    CHART_HEIGHT_2D,
    DEFAULT_2D_FEATURES,
    SegmentationConfigError,
    validate_visualization_features,
    validate_cluster_id,
    get_cluster_color
)

from src.segment_naming import (
    run_segment_naming
)

from src.segment_profiling import (
    SegmentProfilingError,
    validate_profiling_dataset
)

from src.visualizations import (
    apply_chart_theme
)


# ========================================
# 1. Configuration
# ========================================

AXIS_LABELS = {
    AGE_COLUMN: "Age (years)",
    INCOME_COLUMN: "Annual Income (k$)",
    SPENDING_COLUMN: "Spending Score (1-100)"
}

CHART_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "segmentiq_clusters_2d",
        "scale": 2
    }
}

CENTER_NAME = "Cluster Centers"


# ========================================
# 2. Custom exception
# ========================================

class ClusterVisualizationError(ValueError):
    """Raised when cluster visualization fails."""
    pass


# ========================================
# 3. Validate visualization data
# ========================================

def validate_visualization_dataset(
    df,
    x_feature=DEFAULT_2D_FEATURES[0],
    y_feature=DEFAULT_2D_FEATURES[1]
):
    """
    Validate customer records and selected axes.
    """

    try:
        validate_profiling_dataset(df)

        validate_visualization_features(
            [x_feature, y_feature],
            dimensions=2
        )

    except (
        SegmentProfilingError,
        SegmentationConfigError
    ) as error:

        raise ClusterVisualizationError(
            str(error)
        ) from error

    for feature in (x_feature, y_feature):

        if feature not in df.columns:

            raise ClusterVisualizationError(
                f"Missing visualization feature: {feature}"
            )

    return True


# ========================================
# 4. Axis labels
# ========================================

def get_axis_label(feature):
    """Return a readable axis label."""

    if feature not in AXIS_LABELS:

        raise ClusterVisualizationError(
            f"Unsupported axis feature: {feature}"
        )

    return AXIS_LABELS[feature]


# ========================================
# 5. Prepare visualization data
# ========================================

def prepare_visualization_data(
    df,
    x_feature=DEFAULT_2D_FEATURES[0],
    y_feature=DEFAULT_2D_FEATURES[1]
):
    """
    Generate consistent segment names and
    prepare customer visualization records.

    The original DataFrame is not modified.
    """

    validate_visualization_dataset(
        df,
        x_feature,
        y_feature
    )

    naming_result = run_segment_naming(df)

    named_dataset = naming_result[
        "named_dataset"
    ]

    cluster_ids = sorted(
        int(cluster_id)
        for cluster_id in named_dataset[
            CLUSTER_COLUMN
        ].unique()
    )

    color_mapping = {
        cluster_id: get_cluster_color(cluster_id)
        for cluster_id in cluster_ids
    }

    return {
        "dataset": named_dataset,

        "segments":
            naming_result["segments"],

        "segment_mapping":
            naming_result["segment_mapping"],

        "color_mapping":
            color_mapping,

        "cluster_ids":
            cluster_ids,

        "x_feature":
            x_feature,

        "y_feature":
            y_feature,

        "total_customers":
            int(len(named_dataset)),

        "total_clusters":
            int(len(cluster_ids))
    }


# ========================================
# 6. Validate model centroid data
# ========================================

def validate_model_centroids(
    centroids,
    cluster_ids
):
    """
    Validate original-unit centroid coordinates.

    Expected structure:
    - DataFrame
    - Cluster IDs as index or Cluster column
    - Numerical training features as columns
    """

    if not isinstance(centroids, pd.DataFrame):

        raise ClusterVisualizationError(
            "Model centroids must be a DataFrame."
        )

    if centroids.empty:

        raise ClusterVisualizationError(
            "Model centroids cannot be empty."
        )

    if not centroids.columns.is_unique:

        raise ClusterVisualizationError(
            "Centroid columns must be unique."
        )

    centers = centroids.copy(deep=True)

    if CLUSTER_COLUMN in centers.columns:

        centers = centers.set_index(
            CLUSTER_COLUMN
        )

    if not centers.index.is_unique:

        raise ClusterVisualizationError(
            "Centroid cluster IDs must be unique."
        )

    try:

        validated_ids = [
            validate_cluster_id(cluster_id)
            for cluster_id in centers.index
        ]

    except SegmentationConfigError as error:

        raise ClusterVisualizationError(
            str(error)
        ) from error

    if set(validated_ids) != set(cluster_ids):

        raise ClusterVisualizationError(
            "Centroid IDs do not match customer clusters."
        )

    for column in centers.columns:

        if column not in AXIS_LABELS:

            raise ClusterVisualizationError(
                f"Unsupported centroid feature: {column}"
            )

        series = centers[column]

        if (
            not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_complex_dtype(series)
        ):

            raise ClusterVisualizationError(
                "Centroid coordinates must be numerical."
            )

        if series.isna().any():

            raise ClusterVisualizationError(
                "Centroids contain missing values."
            )

        if not np.isfinite(
            series.to_numpy(dtype=float)
        ).all():

            raise ClusterVisualizationError(
                "Centroids contain non-finite values."
            )

    centers.index = validated_ids
    centers.index.name = CLUSTER_COLUMN

    return centers.sort_index()


# ========================================
# 7. Calculate display centers
# ========================================

def calculate_display_centers(
    df,
    x_feature=DEFAULT_2D_FEATURES[0],
    y_feature=DEFAULT_2D_FEATURES[1],
    original_centroids=None
):
    """
    Calculate cluster centers for selected axes.

    If both axes were used during model training,
    actual original-unit model centroids are used.

    Otherwise, observed cluster means are used
    and explicitly identified as such.
    """

    prepared = prepare_visualization_data(
        df,
        x_feature,
        y_feature
    )

    named_dataset = prepared["dataset"]

    cluster_ids = prepared["cluster_ids"]

    centers = named_dataset.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    )[
        [x_feature, y_feature]
    ].mean()

    center_type = "Observed cluster mean"

    if original_centroids is not None:

        validated_centroids = (
            validate_model_centroids(
                original_centroids,
                cluster_ids
            )
        )

        if all(
            feature in validated_centroids.columns
            for feature in (x_feature, y_feature)
        ):

            centers = validated_centroids[
                [x_feature, y_feature]
            ].copy()

            center_type = "Model centroid"

    centers = centers.reset_index()

    centers[SEGMENT_NAME_COLUMN] = centers[
        CLUSTER_COLUMN
    ].map(prepared["segment_mapping"])

    centers["Center Type"] = center_type

    centers["Color"] = centers[
        CLUSTER_COLUMN
    ].map(prepared["color_mapping"])

    return centers


# ========================================
# 8. Customer hover information
# ========================================

def build_customer_hover_data(group):
    """
    Build custom hover data for customer points.

    Returns:
        custom_data: list of customer information
        hover_template: Plotly hover template
    """

    columns = [
        CUSTOMER_ID_COLUMN,
        GENDER_COLUMN,
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN,
        CLUSTER_COLUMN,
        SEGMENT_NAME_COLUMN
    ]

    hover_template = (
        "<b>%{customdata[6]}</b><br>"
        "Customer ID: %{customdata[0]}<br>"
        "Gender: %{customdata[1]}<br>"
        "Age: %{customdata[2]:.0f} years<br>"
        "Annual Income: $%{customdata[3]:.2f}k<br>"
        "Spending Score: %{customdata[4]:.2f}<br>"
        "Cluster: %{customdata[5]}"
    )

    if DISTANCE_COLUMN in group.columns:

        position = len(columns)

        columns.append(DISTANCE_COLUMN)

        hover_template += (
            "<br>Centroid Distance: "
            f"%{{customdata[{position}]:.4f}}"
        )

    if SILHOUETTE_COLUMN in group.columns:

        position = len(columns)

        columns.append(SILHOUETTE_COLUMN)

        hover_template += (
            "<br>Silhouette Score: "
            f"%{{customdata[{position}]:.4f}}"
        )

    hover_template += "<extra></extra>"

    custom_data = group[
        columns
    ].to_numpy(dtype=object).tolist()

    return custom_data, hover_template


# ========================================
# 9. Create individual customer traces
# ========================================

def create_customer_trace(
    group,
    cluster_id,
    segment_name,
    x_feature,
    y_feature
):
    """Create one Plotly scatter trace per cluster."""

    custom_data, hover_template = (
        build_customer_hover_data(group)
    )

    return go.Scatter(
        x=group[x_feature].tolist(),

        y=group[y_feature].tolist(),

        mode="markers",

        name=segment_name,

        legendgroup=f"cluster_{cluster_id}",

        marker={
            "color": get_cluster_color(cluster_id),
            "size": CUSTOMER_MARKER_SIZE,
            "opacity": CUSTOMER_MARKER_OPACITY,
            "line": {
                "color": "#FFFFFF",
                "width": 0.5
            }
        },

        customdata=custom_data,

        hovertemplate=hover_template,

        showlegend=True,

        meta={
            "trace_type": "customers",
            "cluster_id": cluster_id
        }
    )


# ========================================
# 10. Create center markers
# ========================================

def create_center_trace(
    centers,
    x_feature,
    y_feature
):
    """Create a separate trace for cluster centers."""

    center_type = centers[
        "Center Type"
    ].iloc[0]

    if center_type == "Model centroid":

        trace_name = "Model Centroids"

    else:

        trace_name = "Observed Cluster Means"

    custom_data = centers[
        [
            CLUSTER_COLUMN,
            SEGMENT_NAME_COLUMN,
            "Center Type"
        ]
    ].to_numpy(dtype=object).tolist()

    hover_template = (
        "<b>%{customdata[1]}</b><br>"
        "Cluster: %{customdata[0]}<br>"
        "Center Type: %{customdata[2]}<br>"
        f"{get_axis_label(x_feature)}: "
        "%{x:.2f}<br>"
        f"{get_axis_label(y_feature)}: "
        "%{y:.2f}"
        "<extra></extra>"
    )

    return go.Scatter(
        x=centers[x_feature].tolist(),

        y=centers[y_feature].tolist(),

        mode="markers",

        name=trace_name,

        marker={
            "color": CENTROID_COLOR,
            "symbol": CENTROID_SYMBOL,
            "size": CENTROID_SIZE,
            "line": {
                "color": "#FFFFFF",
                "width": 1
            }
        },

        customdata=custom_data,

        hovertemplate=hover_template,

        showlegend=True,

        meta={
            "trace_type": "centers",
            "center_type": center_type
        }
    )


# ========================================
# 11. Build interactive 2D chart
# ========================================

def create_2d_cluster_chart(
    df,
    x_feature=DEFAULT_2D_FEATURES[0],
    y_feature=DEFAULT_2D_FEATURES[1],
    show_centroids=True,
    original_centroids=None
):
    """
    Create an interactive Plotly 2D scatter plot.

    Every customer appears exactly once.
    Cluster assignments are not recalculated.
    """

    if not isinstance(show_centroids, bool):

        raise ClusterVisualizationError(
            "show_centroids must be True or False."
        )

    prepared = prepare_visualization_data(
        df,
        x_feature,
        y_feature
    )

    named_dataset = prepared["dataset"]

    figure = go.Figure()

    for cluster_id in prepared["cluster_ids"]:

        group = named_dataset.loc[
            named_dataset[CLUSTER_COLUMN]
            == cluster_id
        ]

        segment_name = prepared[
            "segment_mapping"
        ][cluster_id]

        trace = create_customer_trace(
            group=group,
            cluster_id=cluster_id,
            segment_name=segment_name,
            x_feature=x_feature,
            y_feature=y_feature
        )

        figure.add_trace(trace)

    if show_centroids:

        centers = calculate_display_centers(
            df,
            x_feature,
            y_feature,
            original_centroids
        )

        figure.add_trace(
            create_center_trace(
                centers,
                x_feature,
                y_feature
            )
        )

    figure = apply_chart_theme(
        figure,
        height=CHART_HEIGHT_2D
    )

    figure.update_layout(
        title={
            "text": "Customer Segments - 2D Visualization",
            "x": 0.02
        },

        xaxis_title=get_axis_label(x_feature),

        yaxis_title=get_axis_label(y_feature),

        hovermode="closest",

        dragmode="zoom",

        legend={
            "title": {"text": "Customer Segments"},
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "left",
            "x": 0
        },

        margin={
            "l": 50,
            "r": 30,
            "t": 65,
            "b": 130
        },

        meta={
            "total_customers":
                prepared["total_customers"],

            "total_clusters":
                prepared["total_clusters"],

            "x_feature":
                x_feature,

            "y_feature":
                y_feature,

            "centroids_visible":
                show_centroids
        }
    )

    figure.update_xaxes(
        showgrid=True,
        zeroline=False
    )

    figure.update_yaxes(
        showgrid=True,
        zeroline=False
    )

    return figure


# ========================================
# 12. Visualization summary
# ========================================

def get_visualization_summary(
    df,
    x_feature=DEFAULT_2D_FEATURES[0],
    y_feature=DEFAULT_2D_FEATURES[1],
    original_centroids=None
):
    """Generate metadata for the visualization."""

    prepared = prepare_visualization_data(
        df,
        x_feature,
        y_feature
    )

    centers = calculate_display_centers(
        df,
        x_feature,
        y_feature,
        original_centroids
    )

    counts = prepared["dataset"].groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    ).size()

    return {
        "total_customers":
            prepared["total_customers"],

        "total_clusters":
            prepared["total_clusters"],

        "x_feature":
            x_feature,

        "y_feature":
            y_feature,

        "x_min":
            float(df[x_feature].min()),

        "x_max":
            float(df[x_feature].max()),

        "y_min":
            float(df[y_feature].min()),

        "y_max":
            float(df[y_feature].max()),

        "center_type":
            centers["Center Type"].iloc[0],

        "cluster_counts": {
            int(cluster_id): int(count)
            for cluster_id, count in counts.items()
        },

        "segment_mapping":
            prepared["segment_mapping"],

        "color_mapping":
            prepared["color_mapping"]
    }


# ========================================
# 13. Export chart as HTML
# ========================================

def export_chart_html(figure):
    """
    Return a standalone interactive HTML chart.

    Plotly JavaScript is embedded so that the
    exported chart can work without internet.
    """

    if not isinstance(figure, go.Figure):

        raise ClusterVisualizationError(
            "HTML export requires a Plotly Figure."
        )

    return figure.to_html(
        full_html=True,
        include_plotlyjs=True,
        config=CHART_CONFIG
    )


# ========================================
# 14. Complete visualization pipeline
# ========================================

def run_2d_visualization(
    segmented_dataset,
    x_feature=DEFAULT_2D_FEATURES[0],
    y_feature=DEFAULT_2D_FEATURES[1],
    show_centroids=True,
    original_centroids=None
):
    """Execute the complete 2D visualization workflow."""

    prepared = prepare_visualization_data(
        segmented_dataset,
        x_feature,
        y_feature
    )

    centers = calculate_display_centers(
        segmented_dataset,
        x_feature,
        y_feature,
        original_centroids
    )

    figure = create_2d_cluster_chart(
        df=segmented_dataset,
        x_feature=x_feature,
        y_feature=y_feature,
        show_centroids=show_centroids,
        original_centroids=original_centroids
    )

    summary = get_visualization_summary(
        segmented_dataset,
        x_feature,
        y_feature,
        original_centroids
    )

    return {
        "status": "success",

        "figure":
            figure,

        "named_dataset":
            prepared["dataset"],

        "segments":
            prepared["segments"],

        "segment_mapping":
            prepared["segment_mapping"],

        "color_mapping":
            prepared["color_mapping"],

        "centers":
            centers,

        "summary":
            summary,

        "chart_config":
            {
                **CHART_CONFIG,
                "toImageButtonOptions":
                    CHART_CONFIG[
                        "toImageButtonOptions"
                    ].copy()
            },

        "show_centroids":
            show_centroids
    }
