
"""
Automated tests for interactive 3D
customer cluster visualization.
"""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from src.segmentation_config import (
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    GENDER_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    DISTANCE_COLUMN,
    SILHOUETTE_COLUMN,
    CHART_HEIGHT_3D,
    CENTROID_SYMBOL,
    DEFAULT_3D_FEATURES,
    get_cluster_color
)

from src.cluster_visualization import (
    run_2d_visualization
)

from src.cluster_visualization_3d import (
    CHART_CONFIG_3D,
    CAMERA_VIEWS,
    ClusterVisualization3DError,
    validate_3d_visualization_dataset,
    get_camera_configuration,
    prepare_3d_visualization_data,
    calculate_3d_display_centers,
    get_3d_axis_configuration,
    create_3d_cluster_chart,
    get_3d_visualization_summary,
    export_3d_chart_html,
    run_3d_visualization
)


# ========================================
# 1. Fixtures
# ========================================

@pytest.fixture
def segmented_df():

    return pd.DataFrame({
        "CustomerID": range(1, 10),

        GENDER_COLUMN: [
            "Male", "Female", "Male",
            "Female", "Male", "Female",
            "Male", "Female", "Male"
        ],

        AGE_COLUMN: [
            22, 24, 26,
            35, 37, 39,
            48, 50, 52
        ],

        INCOME_COLUMN: [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104
        ],

        SPENDING_COLUMN: [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84
        ],

        CLUSTER_COLUMN: [
            0, 0, 0,
            1, 1, 1,
            2, 2, 2
        ],

        DISTANCE_COLUMN: [
            0.1, 0.2, 0.3,
            0.2, 0.3, 0.4,
            0.3, 0.4, 0.5
        ],

        SILHOUETTE_COLUMN: [
            0.7, 0.8, 0.9,
            0.4, 0.5, 0.6,
            -0.1, 0.5, 0.8
        ]
    })


@pytest.fixture
def centroids_2d():

    return pd.DataFrame({
        INCOME_COLUMN: [22.0, 62.0, 102.0],

        SPENDING_COLUMN: [22.0, 52.0, 82.0]

    }, index=pd.Index(
        [0, 1, 2],
        name=CLUSTER_COLUMN
    ))


@pytest.fixture
def centroids_3d(centroids_2d):

    df = centroids_2d.copy()

    df[AGE_COLUMN] = [24.0, 37.0, 50.0]

    return df


@pytest.fixture
def result(segmented_df, centroids_3d):

    return run_3d_visualization(
        segmented_df,
        original_centroids=centroids_3d
    )


# ========================================
# 2. Dataset validation
# ========================================

def test_valid_dataset(segmented_df):

    assert validate_3d_visualization_dataset(
        segmented_df
    )


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "invalid", 123]
)
def test_invalid_dataset_type(value):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        validate_3d_visualization_dataset(value)


def test_empty_dataset(segmented_df):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        validate_3d_visualization_dataset(
            segmented_df.iloc[:0]
        )


@pytest.mark.parametrize(
    "column",
    [
        "CustomerID",
        GENDER_COLUMN,
        AGE_COLUMN,
        INCOME_COLUMN,
        SPENDING_COLUMN,
        CLUSTER_COLUMN
    ]
)
def test_missing_columns(segmented_df, column):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        validate_3d_visualization_dataset(
            segmented_df.drop(columns=column)
        )


@pytest.mark.parametrize(
    "feature",
    [
        "CustomerID",
        GENDER_COLUMN,
        CLUSTER_COLUMN,
        "Unknown",
        "",
        None
    ]
)
def test_invalid_z_feature(segmented_df, feature):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        validate_3d_visualization_dataset(
            segmented_df,
            INCOME_COLUMN,
            SPENDING_COLUMN,
            feature
        )


@pytest.mark.parametrize(
    "axes",
    [
        (AGE_COLUMN, AGE_COLUMN, SPENDING_COLUMN),
        (INCOME_COLUMN, SPENDING_COLUMN, INCOME_COLUMN),
        (AGE_COLUMN, INCOME_COLUMN, INCOME_COLUMN)
    ]
)
def test_duplicate_axes(segmented_df, axes):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        validate_3d_visualization_dataset(
            segmented_df,
            *axes
        )


@pytest.mark.parametrize(
    "axes",
    list(permutations(DEFAULT_3D_FEATURES))
)
def test_all_axis_permutations(segmented_df, axes):

    assert validate_3d_visualization_dataset(
        segmented_df,
        *axes
    )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, 121, 0]
)
def test_invalid_age(segmented_df, value):

    df = segmented_df.copy()

    df[AGE_COLUMN] = df[AGE_COLUMN].astype(float)

    df.loc[0, AGE_COLUMN] = value

    with pytest.raises(
        ClusterVisualization3DError
    ):

        validate_3d_visualization_dataset(df)


# ========================================
# 3. Camera configuration
# ========================================

@pytest.mark.parametrize(
    "view",
    ["default", "front", "side", "top"]
)
def test_camera_views(view):

    camera = get_camera_configuration(view)

    assert camera["eye"] == CAMERA_VIEWS[view]

    assert camera["projection"]["type"] == (
        "perspective"
    )


@pytest.mark.parametrize(
    "view",
    ["invalid", "", None, 123, [], {}]
)
def test_invalid_camera_view(view):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        get_camera_configuration(view)


def test_camera_configuration_independent():

    camera = get_camera_configuration("default")

    camera["eye"]["x"] = 99

    assert CAMERA_VIEWS["default"]["x"] == 1.6


def test_top_camera_up_direction():

    camera = get_camera_configuration("top")

    assert camera["up"] == {
        "x": 0,
        "y": 1,
        "z": 0
    }


# ========================================
# 4. Visualization preparation
# ========================================

def test_prepared_features(segmented_df):

    prepared = prepare_3d_visualization_data(
        segmented_df
    )

    assert prepared["features"] == list(
        DEFAULT_3D_FEATURES
    )


def test_prepared_counts(segmented_df):

    prepared = prepare_3d_visualization_data(
        segmented_df
    )

    assert prepared["total_customers"] == 9

    assert prepared["total_clusters"] == 3


def test_prepared_cluster_ids(segmented_df):

    prepared = prepare_3d_visualization_data(
        segmented_df
    )

    assert prepared["cluster_ids"] == [0, 1, 2]


def test_prepared_segment_names(segmented_df):

    prepared = prepare_3d_visualization_data(
        segmented_df
    )

    assert SEGMENT_NAME_COLUMN in (
        prepared["dataset"].columns
    )


@pytest.mark.parametrize("cluster_id", [0, 1, 2])
def test_prepared_colors(segmented_df, cluster_id):

    prepared = prepare_3d_visualization_data(
        segmented_df
    )

    assert prepared["color_mapping"][
        cluster_id
    ] == get_cluster_color(cluster_id)


def test_original_dataset_unchanged(segmented_df):

    original = segmented_df.copy(deep=True)

    prepare_3d_visualization_data(segmented_df)

    pd.testing.assert_frame_equal(
        original,
        segmented_df
    )


# ========================================
# 5. Display centers
# ========================================

def test_center_count(segmented_df):

    centers = calculate_3d_display_centers(
        segmented_df
    )

    assert len(centers) == 3


def test_observed_center_type(segmented_df):

    centers = calculate_3d_display_centers(
        segmented_df
    )

    assert (
        centers["Center Type"]
        == "Observed cluster mean"
    ).all()


def test_two_feature_model_centers(
    segmented_df,
    centroids_2d
):

    centers = calculate_3d_display_centers(
        segmented_df,
        original_centroids=centroids_2d
    )

    assert (
        centers["Center Type"]
        == "Observed cluster mean"
    ).all()


def test_three_feature_model_centers(
    segmented_df,
    centroids_3d
):

    centers = calculate_3d_display_centers(
        segmented_df,
        original_centroids=centroids_3d
    )

    assert (
        centers["Center Type"]
        == "Model centroid"
    ).all()


@pytest.mark.parametrize(
    "cluster_id,age,income,spending",
    [
        (0, 24, 22, 22),
        (1, 37, 62, 52),
        (2, 50, 102, 82)
    ]
)
def test_center_coordinates(
    segmented_df,
    cluster_id,
    age,
    income,
    spending
):

    centers = calculate_3d_display_centers(
        segmented_df
    ).set_index(CLUSTER_COLUMN)

    assert centers.loc[
        cluster_id, AGE_COLUMN
    ] == pytest.approx(age)

    assert centers.loc[
        cluster_id, INCOME_COLUMN
    ] == pytest.approx(income)

    assert centers.loc[
        cluster_id, SPENDING_COLUMN
    ] == pytest.approx(spending)


def test_model_coordinates_used_directly(
    segmented_df,
    centroids_3d
):

    df = centroids_3d.copy()

    df.loc[0, AGE_COLUMN] = 24.25

    centers = calculate_3d_display_centers(
        segmented_df,
        original_centroids=df
    ).set_index(CLUSTER_COLUMN)

    assert centers.loc[
        0, AGE_COLUMN
    ] == pytest.approx(24.25)


def test_centroid_cluster_column(
    segmented_df,
    centroids_3d
):

    centers = calculate_3d_display_centers(
        segmented_df,
        original_centroids=(
            centroids_3d.reset_index()
        )
    )

    assert (
        centers["Center Type"]
        == "Model centroid"
    ).all()


def test_missing_centroid_cluster(
    segmented_df,
    centroids_3d
):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        calculate_3d_display_centers(
            segmented_df,
            original_centroids=(
                centroids_3d.iloc[:2]
            )
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf]
)
def test_invalid_centroid_coordinates(
    segmented_df,
    centroids_3d,
    value
):

    df = centroids_3d.copy()

    df.loc[0, AGE_COLUMN] = value

    with pytest.raises(
        ClusterVisualization3DError
    ):

        calculate_3d_display_centers(
            segmented_df,
            original_centroids=df
        )


def test_invalid_centroid_type(segmented_df):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        calculate_3d_display_centers(
            segmented_df,
            original_centroids=[]
        )


def test_center_names(result):

    centers = result["centers"]

    expected = centers[
        CLUSTER_COLUMN
    ].map(result["segment_mapping"])

    pd.testing.assert_series_equal(
        centers[SEGMENT_NAME_COLUMN],
        expected,
        check_names=False
    )


def test_centroids_not_modified(
    segmented_df,
    centroids_3d
):

    original = centroids_3d.copy(deep=True)

    calculate_3d_display_centers(
        segmented_df,
        original_centroids=centroids_3d
    )

    pd.testing.assert_frame_equal(
        original,
        centroids_3d
    )


# ========================================
# 6. Customer trace tests
# ========================================

def test_scatter3d_trace_type(result):

    assert all(
        isinstance(trace, go.Scatter3d)
        for trace in result["figure"].data
    )


def test_customer_trace_mode(result):

    assert result["figure"].data[0].mode == (
        "markers"
    )


@pytest.mark.parametrize("cluster_id", [0, 1, 2])
def test_trace_colors(result, cluster_id):

    trace = result["figure"].data[cluster_id]

    assert trace.marker.color == (
        get_cluster_color(cluster_id)
    )


@pytest.mark.parametrize("cluster_id", [0, 1, 2])
def test_trace_names(result, cluster_id):

    trace = result["figure"].data[cluster_id]

    assert trace.name == (
        result["segment_mapping"][cluster_id]
    )


def test_customer_coordinates(result):

    trace = result["figure"].data[0]

    assert list(trace.x) == [20, 22, 24]

    assert list(trace.y) == [20, 22, 24]

    assert list(trace.z) == [22, 24, 26]


def test_customer_ids_appear_once(result):

    customer_ids = []

    for trace in result["figure"].data:

        if trace.meta["trace_type"] == "customers":

            customer_ids.extend(
                row[0]
                for row in trace.customdata
            )

    assert sorted(customer_ids) == list(
        range(1, 10)
    )


@pytest.mark.parametrize(
    "label",
    [
        "Customer ID",
        "Gender",
        "Age",
        "Annual Income",
        "Spending Score",
        "Cluster",
        "Centroid Distance",
        "Silhouette Score"
    ]
)
def test_hover_information(result, label):

    trace = result["figure"].data[0]

    assert label in trace.hovertemplate


def test_hover_without_optional_metrics(segmented_df):

    df = segmented_df.drop(
        columns=[
            DISTANCE_COLUMN,
            SILHOUETTE_COLUMN
        ]
    )

    figure = create_3d_cluster_chart(df)

    trace = figure.data[0]

    assert len(trace.customdata[0]) == 7

    assert "Centroid Distance" not in (
        trace.hovertemplate
    )

    assert "Silhouette Score" not in (
        trace.hovertemplate
    )


# ========================================
# 7. Center trace tests
# ========================================

def test_center_trace_type(result):

    trace = result["figure"].data[-1]

    assert trace.meta["trace_type"] == "centers"


def test_center_symbol(result):

    assert result[
        "figure"
    ].data[-1].marker.symbol == CENTROID_SYMBOL


def test_center_point_count(result):

    trace = result["figure"].data[-1]

    assert len(trace.x) == 3

    assert len(trace.y) == 3

    assert len(trace.z) == 3


def test_model_center_name(result):

    assert result["figure"].data[-1].name == (
        "Model Centroids"
    )


def test_observed_center_name(segmented_df):

    figure = create_3d_cluster_chart(
        segmented_df
    )

    assert figure.data[-1].name == (
        "Observed Cluster Means"
    )


def test_center_hover_coordinates(result):

    template = result[
        "figure"
    ].data[-1].hovertemplate

    assert "%{x:.2f}" in template

    assert "%{y:.2f}" in template

    assert "%{z:.2f}" in template

    assert "Center Type" in template


# ========================================
# 8. Complete chart tests
# ========================================

def test_figure_type(result):

    assert isinstance(
        result["figure"],
        go.Figure
    )


def test_trace_count(result):

    assert len(result["figure"].data) == 4


def test_chart_without_centers(segmented_df):

    figure = create_3d_cluster_chart(
        segmented_df,
        show_centroids=False
    )

    assert len(figure.data) == 3

    assert all(
        trace.meta["trace_type"] == "customers"
        for trace in figure.data
    )


@pytest.mark.parametrize(
    "value",
    [None, "True", 1, 0, []]
)
def test_invalid_center_visibility(
    segmented_df,
    value
):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        create_3d_cluster_chart(
            segmented_df,
            show_centroids=value
        )


def test_chart_height(result):

    assert result["figure"].layout.height == (
        CHART_HEIGHT_3D
    )


@pytest.mark.parametrize(
    "axis,label",
    [
        ("xaxis", "Annual Income (k$)"),
        ("yaxis", "Spending Score (1-100)"),
        ("zaxis", "Age (years)")
    ]
)
def test_scene_axis_labels(result, axis, label):

    scene = result["figure"].layout.scene

    assert getattr(scene, axis).title.text == label


def test_scene_rotation_mode(result):

    assert result[
        "figure"
    ].layout.scene.dragmode == "orbit"


def test_scene_aspect_mode(result):

    assert result[
        "figure"
    ].layout.scene.aspectmode == "cube"


@pytest.mark.parametrize(
    "view",
    ["default", "front", "side", "top"]
)
def test_chart_camera_view(segmented_df, view):

    figure = create_3d_cluster_chart(
        segmented_df,
        camera_view=view
    )

    eye = figure.layout.scene.camera.eye

    assert eye.x == CAMERA_VIEWS[view]["x"]

    assert eye.y == CAMERA_VIEWS[view]["y"]

    assert eye.z == CAMERA_VIEWS[view]["z"]


@pytest.mark.parametrize(
    "axes",
    list(permutations(DEFAULT_3D_FEATURES))
)
def test_chart_axis_permutations(
    segmented_df,
    axes
):

    figure = create_3d_cluster_chart(
        segmented_df,
        *axes
    )

    trace = figure.data[0]

    group = segmented_df.loc[
        segmented_df[CLUSTER_COLUMN] == 0
    ]

    assert list(trace.x) == group[axes[0]].tolist()

    assert list(trace.y) == group[axes[1]].tolist()

    assert list(trace.z) == group[axes[2]].tolist()


@pytest.mark.parametrize("k", range(2, 10))
def test_variable_cluster_counts(segmented_df, k):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = (
        np.arange(len(df)) % k
    )

    figure = create_3d_cluster_chart(df)

    assert len(figure.data) == k + 1


def test_ten_clusters(segmented_df):

    extra = segmented_df.iloc[[0]].copy()

    extra["CustomerID"] = 10

    df = pd.concat(
        [segmented_df, extra],
        ignore_index=True
    )

    df[CLUSTER_COLUMN] = range(10)

    figure = create_3d_cluster_chart(df)

    assert len(figure.data) == 11


def test_nonconsecutive_cluster_ids(segmented_df):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = df[
        CLUSTER_COLUMN
    ].map({
        0: 1,
        1: 4,
        2: 8
    })

    figure = create_3d_cluster_chart(df)

    ids = [
        trace.meta["cluster_id"]
        for trace in figure.data
        if trace.meta["trace_type"] == "customers"
    ]

    assert ids == [1, 4, 8]


def test_constant_age_axis(segmented_df):

    df = segmented_df.copy()

    df[AGE_COLUMN] = 30

    figure = create_3d_cluster_chart(df)

    for trace in figure.data:

        assert all(
            value == 30
            for value in trace.z
        )


def test_chart_metadata(result):

    metadata = result["figure"].layout.meta

    assert metadata["total_customers"] == 9

    assert metadata["total_clusters"] == 3

    assert metadata["centroids_visible"] is True

    assert metadata["camera_view"] == "default"


# ========================================
# 9. Visualization summary
# ========================================

@pytest.mark.parametrize(
    "key,expected",
    [
        ("total_customers", 9),
        ("total_clusters", 3),
        ("x_min", 20),
        ("x_max", 104),
        ("y_min", 20),
        ("y_max", 84),
        ("z_min", 22),
        ("z_max", 52),
        ("center_type", "Model centroid")
    ]
)
def test_summary_values(result, key, expected):

    assert result["summary"][key] == expected


def test_summary_cluster_counts(result):

    assert result["summary"]["cluster_counts"] == {
        0: 3,
        1: 3,
        2: 3
    }


def test_summary_without_centroids(segmented_df):

    summary = get_3d_visualization_summary(
        segmented_df
    )

    assert summary["center_type"] == (
        "Observed cluster mean"
    )


def test_summary_color_mapping(result):

    assert result["summary"]["color_mapping"] == (
        result["color_mapping"]
    )


# ========================================
# 10. HTML export
# ========================================

def test_html_export(result):

    html = export_3d_chart_html(
        result["figure"]
    )

    assert isinstance(html, str)

    assert "<html>" in html

    assert "Plotly.newPlot" in html

    assert "scatter3d" in html


def test_html_export_title(result):

    html = export_3d_chart_html(
        result["figure"]
    )

    assert (
        "Customer Segments - 3D Visualization"
        in html
    )


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "invalid", 123]
)
def test_invalid_html_export(value):

    with pytest.raises(
        ClusterVisualization3DError
    ):

        export_3d_chart_html(value)


def test_empty_figure_export():

    with pytest.raises(
        ClusterVisualization3DError
    ):

        export_3d_chart_html(go.Figure())


def test_2d_figure_export_rejected():

    figure = go.Figure(
        go.Scatter(
            x=[1, 2],
            y=[3, 4]
        )
    )

    with pytest.raises(
        ClusterVisualization3DError
    ):

        export_3d_chart_html(figure)


# ========================================
# 11. Complete pipeline
# ========================================

def test_pipeline_success(result):

    assert result["status"] == "success"


def test_pipeline_required_keys(result):

    expected = {
        "status",
        "figure",
        "named_dataset",
        "segments",
        "segment_mapping",
        "color_mapping",
        "centers",
        "summary",
        "chart_config",
        "show_centroids",
        "camera_view"
    }

    assert expected.issubset(result)


def test_pipeline_preserves_customer_records(
    segmented_df,
    result
):

    pd.testing.assert_frame_equal(
        segmented_df,
        result["named_dataset"][
            segmented_df.columns
        ]
    )


def test_pipeline_does_not_modify_dataset(
    segmented_df
):

    original = segmented_df.copy(deep=True)

    run_3d_visualization(segmented_df)

    pd.testing.assert_frame_equal(
        original,
        segmented_df
    )


def test_pipeline_preserves_index(segmented_df):

    df = segmented_df.copy()

    df.index = range(100, 109)

    result = run_3d_visualization(df)

    pd.testing.assert_index_equal(
        result["named_dataset"].index,
        df.index
    )


def test_pipeline_without_centers(segmented_df):

    result = run_3d_visualization(
        segmented_df,
        show_centroids=False
    )

    assert result["show_centroids"] is False

    assert len(result["figure"].data) == 3


def test_pipeline_camera_selection(segmented_df):

    result = run_3d_visualization(
        segmented_df,
        camera_view="top"
    )

    assert result["camera_view"] == "top"


def test_pipeline_chart_config(result):

    config = result["chart_config"]

    assert config["displaylogo"] is False

    assert config["responsive"] is True

    assert config["scrollZoom"] is True


def test_pipeline_configuration_independent(result):

    result["chart_config"][
        "toImageButtonOptions"
    ]["scale"] = 10

    assert CHART_CONFIG_3D[
        "toImageButtonOptions"
    ]["scale"] == 2


def test_pipeline_determinism(segmented_df):

    first = run_3d_visualization(segmented_df)

    second = run_3d_visualization(segmented_df)

    pd.testing.assert_frame_equal(
        first["centers"],
        second["centers"]
    )

    assert first["segment_mapping"] == (
        second["segment_mapping"]
    )

    assert first["color_mapping"] == (
        second["color_mapping"]
    )


# ========================================
# 12. 2D and 3D integration
# ========================================

def test_consistent_segment_names(segmented_df):

    result_2d = run_2d_visualization(
        segmented_df
    )

    result_3d = run_3d_visualization(
        segmented_df
    )

    assert result_2d["segment_mapping"] == (
        result_3d["segment_mapping"]
    )


def test_consistent_cluster_colors(segmented_df):

    result_2d = run_2d_visualization(
        segmented_df
    )

    result_3d = run_3d_visualization(
        segmented_df
    )

    assert result_2d["color_mapping"] == (
        result_3d["color_mapping"]
    )


def test_consistent_customer_assignments(
    segmented_df
):

    result_2d = run_2d_visualization(
        segmented_df
    )

    result_3d = run_3d_visualization(
        segmented_df
    )

    pd.testing.assert_frame_equal(
        result_2d["named_dataset"],
        result_3d["named_dataset"]
    )


def test_consistent_projected_coordinates(
    segmented_df
):

    result_2d = run_2d_visualization(
        segmented_df
    )

    result_3d = run_3d_visualization(
        segmented_df
    )

    for trace_2d, trace_3d in zip(
        result_2d["figure"].data,
        result_3d["figure"].data
    ):

        assert list(trace_2d.x) == list(trace_3d.x)

        assert list(trace_2d.y) == list(trace_3d.y)


def test_two_feature_model_center_distinction(
    segmented_df,
    centroids_2d
):

    result_2d = run_2d_visualization(
        segmented_df,
        original_centroids=centroids_2d
    )

    result_3d = run_3d_visualization(
        segmented_df,
        original_centroids=centroids_2d
    )

    assert result_2d["summary"]["center_type"] == (
        "Model centroid"
    )

    assert result_3d["summary"]["center_type"] == (
        "Observed cluster mean"
    )


def test_consistent_cluster_counts(segmented_df):

    result_2d = run_2d_visualization(
        segmented_df
    )

    result_3d = run_3d_visualization(
        segmented_df
    )

    assert result_2d["summary"]["cluster_counts"] == (
        result_3d["summary"]["cluster_counts"]
    )
