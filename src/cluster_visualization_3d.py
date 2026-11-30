
"""
Interactive 3D customer cluster visualization.

SegmentIQ - Phase 6, Step 6.5

Features:
- Interactive 3D scatter plots
- Configurable visualization axes
- Consistent segment names and colors
- Actual model centroids
- Observed cluster means
- Customer hover information
- Configurable camera views
- Standalone HTML export
"""

from copy import deepcopy

import pandas as pd
import plotly.graph_objects as go

from src.segmentation_config import (
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    DEFAULT_3D_FEATURES,
    CHART_HEIGHT_3D,
    CUSTOMER_MARKER_SIZE,
    CUSTOMER_MARKER_OPACITY,
    CENTROID_COLOR,
    CENTROID_SYMBOL,
    CENTROID_SIZE,
    SegmentationConfigError,
    validate_visualization_features,
    get_cluster_color
)

from src.segment_profiling import (
    SegmentProfilingError,
    validate_profiling_dataset
)

from src.cluster_visualization import (
    ClusterVisualizationError,
    prepare_visualization_data,
    validate_model_centroids,
    build_customer_hover_data,
    get_axis_label
)

from src.visualizations import (
    apply_chart_theme
)


# ========================================
# 1. Configuration
# ========================================

CHART_CONFIG_3D = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "segmentiq_clusters_3d",
        "scale": 2
    }
}

CAMERA_VIEWS = {
    "default": {
        "x": 1.6,
        "y": 1.6,
        "z": 1.2
    },
    "front": {
        "x": 0,
        "y": -2.5,
        "z": 0
    },
    "side": {
        "x": 2.5,
        "y": 0,
        "z": 0
    },
    "top": {
        "x": 0,
        "y": 0,
        "z": 2.5
    }
}

DEFAULT_CAMERA_VIEW = "default"


# ========================================
# 2. Custom exception
# ========================================

class ClusterVisualization3DError(
    ClusterVisualizationError
):
    """Raised when 3D visualization fails."""
    pass


# ========================================
# 3. Validate visualization dataset
# ========================================

def validate_3d_visualization_dataset(
    df,
    x_feature=DEFAULT_3D_FEATURES[0],
    y_feature=DEFAULT_3D_FEATURES[1],
    z_feature=DEFAULT_3D_FEATURES[2]
):
    """Validate customer data and all three axes."""

    try:

        validate_profiling_dataset(df)

        validate_visualization_features(
            [x_feature, y_feature, z_feature],
            dimensions=3
        )

    except (
        SegmentProfilingError,
        SegmentationConfigError
    ) as error:

        raise ClusterVisualization3DError(
            str(error)
        ) from error

    return True


# ========================================
# 4. Camera configuration
# ========================================

def get_camera_configuration(
    camera_view=DEFAULT_CAMERA_VIEW
):
    """Return an independent camera configuration."""

    if (
        not isinstance(camera_view, str)
        or camera_view not in CAMERA_VIEWS
    ):

        raise ClusterVisualization3DError(
            "Unsupported camera view. "
            "Choose default, front, side or top."
        )

    return {
        "eye": CAMERA_VIEWS[camera_view].copy(),
        "up": {
            "x": 0,
            "y": 1 if camera_view == "top" else 0,
            "z": 0 if camera_view == "top" else 1
        },
        "center": {
            "x": 0,
            "y": 0,
            "z": 0
        },
        "projection": {
            "type": "perspective"
        }
    }


# ========================================
# 5. Prepare 3D visualization data
# ========================================

def prepare_3d_visualization_data(
    df,
    x_feature=DEFAULT_3D_FEATURES[0],
    y_feature=DEFAULT_3D_FEATURES[1],
    z_feature=DEFAULT_3D_FEATURES[2]
):
    """
    Reuse the existing visualization preparation
    engine and extend it with a third axis.
    """

    validate_3d_visualization_dataset(
        df,
        x_feature,
        y_feature,
        z_feature
    )

    try:

        prepared = prepare_visualization_data(
            df,
            x_feature,
            y_feature
        )

    except ClusterVisualizationError as error:

        raise ClusterVisualization3DError(
            str(error)
        ) from error

    prepared["z_feature"] = z_feature

    prepared["features"] = [
        x_feature,
        y_feature,
        z_feature
    ]

    return prepared


# ========================================
# 6. Calculate 3D display centers
# ========================================

def _calculate_centers(
    prepared,
    original_centroids=None
):
    """
    Internal helper using already prepared data.

    Uses model centroids only when all three
    visualization axes are training features.
    """

    df = prepared["dataset"]

    features = prepared["features"]

    centers = df.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    )[features].mean()

    center_type = "Observed cluster mean"

    if original_centroids is not None:

        try:

            validated = validate_model_centroids(
                original_centroids,
                prepared["cluster_ids"]
            )

        except ClusterVisualizationError as error:

            raise ClusterVisualization3DError(
                str(error)
            ) from error

        if all(
            feature in validated.columns
            for feature in features
        ):

            centers = validated[features].copy()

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


def calculate_3d_display_centers(
    df,
    x_feature=DEFAULT_3D_FEATURES[0],
    y_feature=DEFAULT_3D_FEATURES[1],
    z_feature=DEFAULT_3D_FEATURES[2],
    original_centroids=None
):
    """Calculate display centers in three dimensions."""

    prepared = prepare_3d_visualization_data(
        df,
        x_feature,
        y_feature,
        z_feature
    )

    return _calculate_centers(
        prepared,
        original_centroids
    )


# ========================================
# 7. Create 3D customer trace
# ========================================

def create_3d_customer_trace(
    group,
    cluster_id,
    segment_name,
    x_feature,
    y_feature,
    z_feature
):
    """Create one Scatter3d trace for a cluster."""

    custom_data, hover_template = (
        build_customer_hover_data(group)
    )

    return go.Scatter3d(
        x=group[x_feature].tolist(),

        y=group[y_feature].tolist(),

        z=group[z_feature].tolist(),

        mode="markers",

        name=segment_name,

        legendgroup=f"cluster_{cluster_id}",

        marker={
            "color": get_cluster_color(cluster_id),

            "size": max(
                3,
                CUSTOMER_MARKER_SIZE - 3
            ),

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
# 8. Create 3D center trace
# ========================================

def create_3d_center_trace(
    centers,
    x_feature,
    y_feature,
    z_feature
):
    """Create center markers in three dimensions."""

    center_type = centers[
        "Center Type"
    ].iloc[0]

    trace_name = (
        "Model Centroids"
        if center_type == "Model centroid"
        else "Observed Cluster Means"
    )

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
        "%{y:.2f}<br>"
        f"{get_axis_label(z_feature)}: "
        "%{z:.2f}"
        "<extra></extra>"
    )

    return go.Scatter3d(
        x=centers[x_feature].tolist(),

        y=centers[y_feature].tolist(),

        z=centers[z_feature].tolist(),

        mode="markers",

        name=trace_name,

        marker={
            "color": CENTROID_COLOR,

            "symbol": CENTROID_SYMBOL,

            "size": max(
                6,
                CENTROID_SIZE - 4
            ),

            "opacity": 1,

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
# 9. Configure 3D scene axes
# ========================================

def get_3d_axis_configuration(feature):
    """Return consistent styling for a 3D axis."""

    return {
        "title": {
            "text": get_axis_label(feature)
        },

        "showbackground": True,

        "backgroundcolor": "#F8FAFC",

        "gridcolor": "#CBD5E1",

        "showgrid": True,

        "zeroline": False,

        "showspikes": True,

        "spikecolor": "#94A3B8"
    }


# ========================================
# 10. Internal figure builder
# ========================================

def _build_3d_figure(
    prepared,
    centers,
    show_centroids,
    camera_view
):
    """Build the chart without repeating preparation."""

    if not isinstance(show_centroids, bool):

        raise ClusterVisualization3DError(
            "show_centroids must be True or False."
        )

    camera = get_camera_configuration(
        camera_view
    )

    x_feature, y_feature, z_feature = (
        prepared["features"]
    )

    df = prepared["dataset"]

    figure = go.Figure()

    for cluster_id in prepared["cluster_ids"]:

        group = df.loc[
            df[CLUSTER_COLUMN] == cluster_id
        ]

        figure.add_trace(
            create_3d_customer_trace(
                group=group,

                cluster_id=cluster_id,

                segment_name=prepared[
                    "segment_mapping"
                ][cluster_id],

                x_feature=x_feature,

                y_feature=y_feature,

                z_feature=z_feature
            )
        )

    if show_centroids:

        figure.add_trace(
            create_3d_center_trace(
                centers,
                x_feature,
                y_feature,
                z_feature
            )
        )

    figure = apply_chart_theme(
        figure,
        height=CHART_HEIGHT_3D
    )

    figure.update_layout(
        title={
            "text":
                "Customer Segments - 3D Visualization",

            "x": 0.02
        },

        scene={
            "xaxis": get_3d_axis_configuration(
                x_feature
            ),

            "yaxis": get_3d_axis_configuration(
                y_feature
            ),

            "zaxis": get_3d_axis_configuration(
                z_feature
            ),

            "camera": camera,

            "aspectmode": "cube",

            "dragmode": "orbit",

            "bgcolor": "#FFFFFF"
        },

        hovermode="closest",

        legend={
            "title": {
                "text": "Customer Segments"
            },

            "orientation": "h",

            "yanchor": "top",

            "y": -0.05,

            "xanchor": "left",

            "x": 0
        },

        margin={
            "l": 10,
            "r": 10,
            "t": 65,
            "b": 100
        },

        meta={
            "total_customers":
                prepared["total_customers"],

            "total_clusters":
                prepared["total_clusters"],

            "x_feature": x_feature,

            "y_feature": y_feature,

            "z_feature": z_feature,

            "centroids_visible":
                show_centroids,

            "camera_view":
                camera_view
        }
    )

    return figure


# ========================================
# 11. Public 3D chart function
# ========================================

def create_3d_cluster_chart(
    df,
    x_feature=DEFAULT_3D_FEATURES[0],
    y_feature=DEFAULT_3D_FEATURES[1],
    z_feature=DEFAULT_3D_FEATURES[2],
    show_centroids=True,
    original_centroids=None,
    camera_view=DEFAULT_CAMERA_VIEW
):
    """Create an interactive 3D customer chart."""

    prepared = prepare_3d_visualization_data(
        df,
        x_feature,
        y_feature,
        z_feature
    )

    centers = _calculate_centers(
        prepared,
        original_centroids
    )

    return _build_3d_figure(
        prepared,
        centers,
        show_centroids,
        camera_view
    )


# ========================================
# 12. Visualization summary
# ========================================

def _build_3d_summary(prepared, centers):

    df = prepared["dataset"]

    x_feature, y_feature, z_feature = (
        prepared["features"]
    )

    counts = df.groupby(
        CLUSTER_COLUMN,
        sort=True,
        observed=True
    ).size()

    return {
        "total_customers":
            prepared["total_customers"],

        "total_clusters":
            prepared["total_clusters"],

        "x_feature": x_feature,

        "y_feature": y_feature,

        "z_feature": z_feature,

        "x_min": float(df[x_feature].min()),

        "x_max": float(df[x_feature].max()),

        "y_min": float(df[y_feature].min()),

        "y_max": float(df[y_feature].max()),

        "z_min": float(df[z_feature].min()),

        "z_max": float(df[z_feature].max()),

        "center_type":
            centers["Center Type"].iloc[0],

        "cluster_counts": {
            int(cluster_id): int(count)
            for cluster_id, count in counts.items()
        },

        "segment_mapping":
            prepared["segment_mapping"].copy(),

        "color_mapping":
            prepared["color_mapping"].copy()
    }


def get_3d_visualization_summary(
    df,
    x_feature=DEFAULT_3D_FEATURES[0],
    y_feature=DEFAULT_3D_FEATURES[1],
    z_feature=DEFAULT_3D_FEATURES[2],
    original_centroids=None
):
    """Generate metadata for the 3D chart."""

    prepared = prepare_3d_visualization_data(
        df,
        x_feature,
        y_feature,
        z_feature
    )

    centers = _calculate_centers(
        prepared,
        original_centroids
    )

    return _build_3d_summary(
        prepared,
        centers
    )


# ========================================
# 13. Export interactive HTML
# ========================================

def export_3d_chart_html(figure):
    """Export a standalone interactive 3D chart."""

    if not isinstance(figure, go.Figure):

        raise ClusterVisualization3DError(
            "HTML export requires a Plotly Figure."
        )

    if (
        not figure.data
        or any(
            trace.type != "scatter3d"
            for trace in figure.data
        )
    ):

        raise ClusterVisualization3DError(
            "The figure must contain 3D scatter traces."
        )

    return figure.to_html(
        full_html=True,
        include_plotlyjs=True,
        config=deepcopy(CHART_CONFIG_3D)
    )


# ========================================
# 14. Complete visualization pipeline
# ========================================

def run_3d_visualization(
    segmented_dataset,
    x_feature=DEFAULT_3D_FEATURES[0],
    y_feature=DEFAULT_3D_FEATURES[1],
    z_feature=DEFAULT_3D_FEATURES[2],
    show_centroids=True,
    original_centroids=None,
    camera_view=DEFAULT_CAMERA_VIEW
):
    """
    Execute the complete 3D visualization workflow.

    Preparation and center calculations are
    performed once and reused.
    """

    prepared = prepare_3d_visualization_data(
        segmented_dataset,
        x_feature,
        y_feature,
        z_feature
    )

    centers = _calculate_centers(
        prepared,
        original_centroids
    )

    figure = _build_3d_figure(
        prepared,
        centers,
        show_centroids,
        camera_view
    )

    summary = _build_3d_summary(
        prepared,
        centers
    )

    return {
        "status": "success",

        "figure": figure,

        "named_dataset":
            prepared["dataset"],

        "segments":
            prepared["segments"],

        "segment_mapping":
            prepared["segment_mapping"],

        "color_mapping":
            prepared["color_mapping"],

        "centers": centers,

        "summary": summary,

        "chart_config":
            deepcopy(CHART_CONFIG_3D),

        "show_centroids":
            show_centroids,

        "camera_view":
            camera_view
    }
