
"""
Automated tests for interactive 2D
customer cluster visualization.
"""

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
    CHART_HEIGHT_2D,
    CENTROID_SYMBOL,
    get_cluster_color
)

from src.cluster_visualization import (
    CHART_CONFIG,
    ClusterVisualizationError,
    validate_visualization_dataset,
    get_axis_label,
    prepare_visualization_data,
    validate_model_centroids,
    calculate_display_centers,
    build_customer_hover_data,
    create_customer_trace,
    create_center_trace,
    create_2d_cluster_chart,
    get_visualization_summary,
    export_chart_html,
    run_2d_visualization
)


# ========================================
# 1. Test fixtures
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
            0.3, 0.5, 0.8
        ]
    })


@pytest.fixture
def original_centroids():

    return pd.DataFrame({
        INCOME_COLUMN: [22.0, 62.0, 102.0],

        SPENDING_COLUMN: [22.0, 52.0, 82.0]

    }, index=pd.Index(
        [0, 1, 2],
        name=CLUSTER_COLUMN
    ))


@pytest.fixture
def result(
    segmented_df,
    original_centroids
):

    return run_2d_visualization(
        segmented_df,
        original_centroids=original_centroids
    )


# ========================================
# 2. Dataset validation
# ========================================

def test_valid_dataset(segmented_df):

    assert validate_visualization_dataset(
        segmented_df
    )


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "invalid", 123]
)
def test_invalid_dataset_type(value):

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_visualization_dataset(value)


def test_empty_dataset(segmented_df):

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_visualization_dataset(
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
def test_missing_columns(
    segmented_df,
    column
):

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_visualization_dataset(
            segmented_df.drop(columns=column)
        )


@pytest.mark.parametrize(
    "feature",
    [
        "CustomerID",
        GENDER_COLUMN,
        CLUSTER_COLUMN,
        "Unknown",
        ""
    ]
)
def test_invalid_x_axis(
    segmented_df,
    feature
):

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_visualization_dataset(
            segmented_df,
            feature,
            SPENDING_COLUMN
        )


def test_duplicate_axes(segmented_df):

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_visualization_dataset(
            segmented_df,
            INCOME_COLUMN,
            INCOME_COLUMN
        )


@pytest.mark.parametrize(
    "x_feature,y_feature",
    [
        (AGE_COLUMN, INCOME_COLUMN),
        (AGE_COLUMN, SPENDING_COLUMN),
        (INCOME_COLUMN, AGE_COLUMN),
        (INCOME_COLUMN, SPENDING_COLUMN),
        (SPENDING_COLUMN, AGE_COLUMN),
        (SPENDING_COLUMN, INCOME_COLUMN)
    ]
)
def test_valid_axis_combinations(
    segmented_df,
    x_feature,
    y_feature
):

    assert validate_visualization_dataset(
        segmented_df,
        x_feature,
        y_feature
    )


# ========================================
# 3. Axis labels
# ========================================

@pytest.mark.parametrize(
    "feature,expected",
    [
        (AGE_COLUMN, "Age (years)"),
        (INCOME_COLUMN, "Annual Income (k$)"),
        (SPENDING_COLUMN, "Spending Score (1-100)")
    ]
)
def test_axis_labels(feature, expected):

    assert get_axis_label(feature) == expected


@pytest.mark.parametrize(
    "feature",
    ["Unknown", "CustomerID", GENDER_COLUMN]
)
def test_invalid_axis_label(feature):

    with pytest.raises(
        ClusterVisualizationError
    ):

        get_axis_label(feature)


# ========================================
# 4. Visualization preparation
# ========================================

def test_prepared_customer_count(segmented_df):

    prepared = prepare_visualization_data(
        segmented_df
    )

    assert prepared["total_customers"] == 9


def test_prepared_cluster_count(segmented_df):

    prepared = prepare_visualization_data(
        segmented_df
    )

    assert prepared["total_clusters"] == 3


def test_prepared_cluster_ids(segmented_df):

    prepared = prepare_visualization_data(
        segmented_df
    )

    assert prepared["cluster_ids"] == [0, 1, 2]


def test_prepared_segment_names(segmented_df):

    prepared = prepare_visualization_data(
        segmented_df
    )

    assert SEGMENT_NAME_COLUMN in (
        prepared["dataset"].columns
    )

    assert len(prepared["segment_mapping"]) == 3


@pytest.mark.parametrize(
    "cluster_id",
    [0, 1, 2]
)
def test_prepared_colors(
    segmented_df,
    cluster_id
):

    prepared = prepare_visualization_data(
        segmented_df
    )

    assert prepared["color_mapping"][
        cluster_id
    ] == get_cluster_color(cluster_id)


def test_preparation_preserves_original(
    segmented_df
):

    original = segmented_df.copy(deep=True)

    prepare_visualization_data(segmented_df)

    pd.testing.assert_frame_equal(
        segmented_df,
        original
    )


def test_preparation_preserves_index(
    segmented_df
):

    df = segmented_df.copy()

    df.index = range(100, 109)

    prepared = prepare_visualization_data(df)

    pd.testing.assert_index_equal(
        prepared["dataset"].index,
        df.index
    )


# ========================================
# 5. Model centroid validation
# ========================================

def test_valid_centroids(original_centroids):

    validated = validate_model_centroids(
        original_centroids,
        [0, 1, 2]
    )

    pd.testing.assert_frame_equal(
        validated,
        original_centroids
    )


def test_centroid_cluster_column(
    original_centroids
):

    df = original_centroids.reset_index()

    validated = validate_model_centroids(
        df,
        [0, 1, 2]
    )

    pd.testing.assert_frame_equal(
        validated,
        original_centroids
    )


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "invalid", 10]
)
def test_invalid_centroid_type(value):

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            value,
            [0, 1, 2]
        )


def test_empty_centroids():

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            pd.DataFrame(),
            [0, 1, 2]
        )


def test_missing_centroid_cluster(
    original_centroids
):

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            original_centroids.iloc[:2],
            [0, 1, 2]
        )


def test_duplicate_centroid_ids(
    original_centroids
):

    df = original_centroids.copy()

    df.index = [0, 0, 2]

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            df,
            [0, 1, 2]
        )


def test_invalid_centroid_ids(
    original_centroids
):

    df = original_centroids.copy()

    df.index = [0, 1, -1]

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            df,
            [0, 1, 2]
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf]
)
def test_nonfinite_centroid_coordinates(
    original_centroids,
    value
):

    df = original_centroids.copy()

    df.loc[0, INCOME_COLUMN] = value

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            df,
            [0, 1, 2]
        )


def test_nonnumeric_centroids(
    original_centroids
):

    df = original_centroids.copy()

    df[INCOME_COLUMN] = "invalid"

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            df,
            [0, 1, 2]
        )


def test_unsupported_centroid_feature(
    original_centroids
):

    df = original_centroids.copy()

    df["Unknown"] = 10

    with pytest.raises(
        ClusterVisualizationError
    ):

        validate_model_centroids(
            df,
            [0, 1, 2]
        )


# ========================================
# 6. Display centers
# ========================================

def test_display_center_count(segmented_df):

    centers = calculate_display_centers(
        segmented_df
    )

    assert len(centers) == 3


def test_observed_center_type(segmented_df):

    centers = calculate_display_centers(
        segmented_df
    )

    assert (
        centers["Center Type"]
        == "Observed cluster mean"
    ).all()


def test_actual_model_center_type(
    segmented_df,
    original_centroids
):

    centers = calculate_display_centers(
        segmented_df,
        original_centroids=original_centroids
    )

    assert (
        centers["Center Type"]
        == "Model centroid"
    ).all()


@pytest.mark.parametrize(
    "cluster_id,income,spending",
    [
        (0, 22, 22),
        (1, 62, 52),
        (2, 102, 82)
    ]
)
def test_observed_center_coordinates(
    segmented_df,
    cluster_id,
    income,
    spending
):

    centers = calculate_display_centers(
        segmented_df
    ).set_index(CLUSTER_COLUMN)

    assert centers.loc[
        cluster_id, INCOME_COLUMN
    ] == pytest.approx(income)

    assert centers.loc[
        cluster_id, SPENDING_COLUMN
    ] == pytest.approx(spending)


def test_age_axis_observed_mean(
    segmented_df,
    original_centroids
):

    centers = calculate_display_centers(
        segmented_df,
        AGE_COLUMN,
        INCOME_COLUMN,
        original_centroids
    )

    assert (
        centers["Center Type"]
        == "Observed cluster mean"
    ).all()

    assert centers[
        AGE_COLUMN
    ].tolist() == [24, 37, 50]


def test_three_feature_model_centers(
    segmented_df,
    original_centroids
):

    df = original_centroids.copy()

    df[AGE_COLUMN] = [24.0, 37.0, 50.0]

    centers = calculate_display_centers(
        segmented_df,
        AGE_COLUMN,
        INCOME_COLUMN,
        df
    )

    assert (
        centers["Center Type"]
        == "Model centroid"
    ).all()


def test_model_coordinates_used_directly(
    segmented_df,
    original_centroids
):

    df = original_centroids.copy()

    df.loc[0, INCOME_COLUMN] = 22.25

    centers = calculate_display_centers(
        segmented_df,
        original_centroids=df
    )

    assert centers.loc[
        0, INCOME_COLUMN
    ] == pytest.approx(22.25)


def test_center_segment_names(result):

    centers = result["centers"]

    expected = centers[
        CLUSTER_COLUMN
    ].map(result["segment_mapping"])

    pd.testing.assert_series_equal(
        centers[SEGMENT_NAME_COLUMN],
        expected,
        check_names=False
    )


# ========================================
# 7. Customer hover information
# ========================================

def test_hover_customer_count(result):

    df = result["named_dataset"]

    custom_data, template = (
        build_customer_hover_data(df)
    )

    assert len(custom_data) == 9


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
def test_hover_labels(result, label):

    custom_data, template = (
        build_customer_hover_data(
            result["named_dataset"]
        )
    )

    assert label in template


def test_hover_customer_values(result):

    custom_data, template = (
        build_customer_hover_data(
            result["named_dataset"]
        )
    )

    assert custom_data[0][0] == 1
    assert custom_data[0][1] == "Male"
    assert custom_data[0][2] == 22
    assert custom_data[0][3] == 20
    assert custom_data[0][4] == 20


def test_hover_without_optional_metrics(result):

    df = result["named_dataset"].drop(
        columns=[
            DISTANCE_COLUMN,
            SILHOUETTE_COLUMN
        ]
    )

    custom_data, template = (
        build_customer_hover_data(df)
    )

    assert len(custom_data[0]) == 7

    assert "Centroid Distance" not in template

    assert "Silhouette Score" not in template


def test_hover_only_silhouette(result):

    df = result["named_dataset"].drop(
        columns=DISTANCE_COLUMN
    )

    custom_data, template = (
        build_customer_hover_data(df)
    )

    assert len(custom_data[0]) == 8

    assert "customdata[7]" in template

    assert "Silhouette Score" in template


# ========================================
# 8. Customer trace tests
# ========================================

def test_customer_trace_type(result):

    trace = result["figure"].data[0]

    assert isinstance(trace, go.Scatter)


def test_customer_trace_mode(result):

    assert result["figure"].data[0].mode == (
        "markers"
    )


@pytest.mark.parametrize(
    "cluster_id",
    [0, 1, 2]
)
def test_trace_colors(result, cluster_id):

    trace = result["figure"].data[cluster_id]

    assert trace.marker.color == (
        get_cluster_color(cluster_id)
    )


@pytest.mark.parametrize(
    "cluster_id",
    [0, 1, 2]
)
def test_trace_names(result, cluster_id):

    trace = result["figure"].data[cluster_id]

    assert trace.name == (
        result["segment_mapping"][cluster_id]
    )


def test_customer_trace_point_count(result):

    customer_traces = [
        trace
        for trace in result["figure"].data
        if trace.meta["trace_type"] == "customers"
    ]

    assert sum(
        len(trace.x)
        for trace in customer_traces
    ) == 9


def test_customer_coordinates(result):

    trace = result["figure"].data[0]

    assert list(trace.x) == [20, 22, 24]

    assert list(trace.y) == [20, 22, 24]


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


# ========================================
# 9. Center trace tests
# ========================================

def test_center_trace_type(result):

    trace = result["figure"].data[-1]

    assert trace.meta["trace_type"] == "centers"


def test_center_marker_symbol(result):

    trace = result["figure"].data[-1]

    assert trace.marker.symbol == CENTROID_SYMBOL


def test_center_trace_count(result):

    trace = result["figure"].data[-1]

    assert len(trace.x) == 3


def test_model_center_trace_name(result):

    trace = result["figure"].data[-1]

    assert trace.name == "Model Centroids"


def test_observed_center_trace_name(
    segmented_df
):

    figure = create_2d_cluster_chart(
        segmented_df
    )

    assert figure.data[-1].name == (
        "Observed Cluster Means"
    )


def test_center_hover_template(result):

    trace = result["figure"].data[-1]

    assert "Center Type" in trace.hovertemplate


# ========================================
# 10. Complete chart tests
# ========================================

def test_chart_type(result):

    assert isinstance(
        result["figure"],
        go.Figure
    )


def test_chart_trace_count(result):

    assert len(result["figure"].data) == 4


def test_chart_without_centroids(segmented_df):

    figure = create_2d_cluster_chart(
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
def test_invalid_centroid_visibility(
    segmented_df,
    value
):

    with pytest.raises(
        ClusterVisualizationError
    ):

        create_2d_cluster_chart(
            segmented_df,
            show_centroids=value
        )


def test_chart_height(result):

    assert result["figure"].layout.height == (
        CHART_HEIGHT_2D
    )


def test_chart_x_axis(result):

    assert result[
        "figure"
    ].layout.xaxis.title.text == (
        "Annual Income (k$)"
    )


def test_chart_y_axis(result):

    assert result[
        "figure"
    ].layout.yaxis.title.text == (
        "Spending Score (1-100)"
    )


def test_chart_hover_mode(result):

    assert result[
        "figure"
    ].layout.hovermode == "closest"


def test_chart_zoom_mode(result):

    assert result[
        "figure"
    ].layout.dragmode == "zoom"


def test_chart_metadata(result):

    metadata = result["figure"].layout.meta

    assert metadata["total_customers"] == 9

    assert metadata["total_clusters"] == 3

    assert metadata["centroids_visible"] is True


def test_chart_alternative_axes(segmented_df):

    figure = create_2d_cluster_chart(
        segmented_df,
        AGE_COLUMN,
        INCOME_COLUMN
    )

    assert list(figure.data[0].x) == [
        22, 24, 26
    ]

    assert list(figure.data[0].y) == [
        20, 22, 24
    ]


@pytest.mark.parametrize("k", range(2, 10))
def test_variable_cluster_counts(
    segmented_df,
    k
):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = (
        np.arange(len(df)) % k
    )

    figure = create_2d_cluster_chart(df)

    assert len(figure.data) == k + 1


def test_ten_clusters(segmented_df):

    extra = segmented_df.iloc[[0]].copy()

    extra["CustomerID"] = 10

    df = pd.concat(
        [segmented_df, extra],
        ignore_index=True
    )

    df[CLUSTER_COLUMN] = range(10)

    figure = create_2d_cluster_chart(df)

    assert len(figure.data) == 11


def test_nonconsecutive_cluster_ids(
    segmented_df
):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = df[
        CLUSTER_COLUMN
    ].map({
        0: 1,
        1: 4,
        2: 8
    })

    figure = create_2d_cluster_chart(df)

    ids = [
        trace.meta["cluster_id"]
        for trace in figure.data
        if trace.meta["trace_type"] == "customers"
    ]

    assert ids == [1, 4, 8]


def test_constant_axis_values(segmented_df):

    df = segmented_df.copy()

    df[AGE_COLUMN] = 30

    figure = create_2d_cluster_chart(
        df,
        AGE_COLUMN,
        INCOME_COLUMN
    )

    for trace in figure.data:

        assert all(
            value == 30
            for value in trace.x
        )


# ========================================
# 11. Visualization summary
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
        ("center_type", "Model centroid")
    ]
)
def test_summary_values(
    result,
    key,
    expected
):

    assert result["summary"][key] == expected


def test_summary_cluster_counts(result):

    assert result["summary"][
        "cluster_counts"
    ] == {
        0: 3,
        1: 3,
        2: 3
    }


def test_summary_color_mapping(result):

    assert result["summary"][
        "color_mapping"
    ] == result["color_mapping"]


def test_summary_without_model_centroids(
    segmented_df
):

    summary = get_visualization_summary(
        segmented_df
    )

    assert summary["center_type"] == (
        "Observed cluster mean"
    )


# ========================================
# 12. HTML export
# ========================================

def test_html_export(result):

    html = export_chart_html(
        result["figure"]
    )

    assert isinstance(html, str)

    assert "<html>" in html

    assert "Plotly.newPlot" in html


def test_html_export_title(result):

    html = export_chart_html(
        result["figure"]
    )

    assert (
        "Customer Segments - 2D Visualization"
        in html
    )


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "invalid"]
)
def test_invalid_html_export(value):

    with pytest.raises(
        ClusterVisualizationError
    ):

        export_chart_html(value)


# ========================================
# 13. Complete pipeline tests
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
        "show_centroids"
    }

    assert expected.issubset(result)


def test_pipeline_customer_records_preserved(
    segmented_df,
    result
):

    named = result["named_dataset"]

    pd.testing.assert_frame_equal(
        segmented_df,
        named[segmented_df.columns]
    )


def test_pipeline_does_not_modify_data(
    segmented_df
):

    original = segmented_df.copy(deep=True)

    run_2d_visualization(segmented_df)

    pd.testing.assert_frame_equal(
        original,
        segmented_df
    )


def test_pipeline_without_centroids(
    segmented_df
):

    result = run_2d_visualization(
        segmented_df,
        show_centroids=False
    )

    assert result["show_centroids"] is False

    assert len(result["figure"].data) == 3


def test_pipeline_configuration(result):

    assert result["chart_config"][
        "displaylogo"
    ] is False

    assert result["chart_config"][
        "scrollZoom"
    ] is True

    assert result["chart_config"][
        "responsive"
    ] is True


def test_pipeline_configuration_independent(
    result
):

    result["chart_config"][
        "toImageButtonOptions"
    ]["scale"] = 5

    assert CHART_CONFIG[
        "toImageButtonOptions"
    ]["scale"] == 2


def test_pipeline_determinism(segmented_df):

    first = run_2d_visualization(
        segmented_df
    )

    second = run_2d_visualization(
        segmented_df
    )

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


def test_pipeline_without_quality_metrics(
    segmented_df
):

    df = segmented_df.drop(
        columns=[
            DISTANCE_COLUMN,
            SILHOUETTE_COLUMN
        ]
    )

    result = run_2d_visualization(df)

    assert result["status"] == "success"

    assert len(result["figure"].data) == 4
