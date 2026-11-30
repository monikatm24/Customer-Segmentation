
"""Tests for customer segment comparison charts."""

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
    get_cluster_color
)

from src.segment_charts import (
    SegmentChartError,
    prepare_chart_data,
    create_feature_comparison_chart,
    create_gender_comparison_chart,
    get_segment_gender_distribution,
    get_segment_characteristics,
    run_segment_charts
)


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
        ]
    })


@pytest.fixture
def result(segmented_df):

    return run_segment_charts(segmented_df)


def test_pipeline_success(result):

    assert result["status"] == "success"

    assert result["total_customers"] == 9

    assert result["total_segments"] == 3


def test_customer_counts(result):

    assert result["summary"][
        "Customers"
    ].sum() == 9


def test_segment_percentages(result):

    assert result["summary"][
        "Percentage"
    ].sum() == pytest.approx(
        100, abs=0.03
    )


@pytest.mark.parametrize(
    "column,expected",
    [
        ("Average_Age", [24, 37, 50]),
        ("Average_Income", [22, 62, 102]),
        ("Average_Spending", [22, 52, 82])
    ]
)
def test_calculated_averages(
    result,
    column,
    expected
):

    assert result["summary"][
        column
    ].tolist() == pytest.approx(expected)


def test_consistent_colors(result):

    for _, row in result["summary"].iterrows():

        assert row["Color"] == get_cluster_color(
            row[CLUSTER_COLUMN]
        )


def test_dynamic_names(result):

    assert result["summary"][
        SEGMENT_NAME_COLUMN
    ].nunique() == 3


@pytest.mark.parametrize(
    "chart_name",
    [
        "distribution",
        "segment_size",
        "income",
        "spending",
        "age",
        "gender",
        "gender_percentage",
        "heatmap"
    ]
)
def test_chart_generation(result, chart_name):

    figure = result["charts"][chart_name]

    assert isinstance(figure, go.Figure)

    assert len(figure.data) > 0


def test_distribution_values(result):

    trace = result["charts"][
        "distribution"
    ].data[0]

    assert sum(trace.values) == 9

    assert trace.hole == 0.55


def test_gender_counts(segmented_df):

    distribution = (
        get_segment_gender_distribution(
            segmented_df
        )
    )

    assert distribution["Customers"].sum() == 9


def test_gender_percentages(segmented_df):

    distribution = (
        get_segment_gender_distribution(
            segmented_df
        )
    )

    percentages = distribution.groupby(
        CLUSTER_COLUMN
    )["Percentage"].sum()

    assert percentages.tolist() == pytest.approx(
        [100, 100, 100]
    )


def test_heatmap_normalization(segmented_df):

    characteristics = (
        get_segment_characteristics(
            segmented_df
        )
    )

    values = characteristics[
        "normalized"
    ].to_numpy()

    assert values.min() >= 0

    assert values.max() <= 1


def test_heatmap_actual_values(segmented_df):

    characteristics = (
        get_segment_characteristics(
            segmented_df
        )
    )

    assert characteristics["actual"][
        "Average Income"
    ].tolist() == pytest.approx(
        [22, 62, 102]
    )


def test_constant_feature(segmented_df):

    df = segmented_df.copy()

    df[AGE_COLUMN] = 30

    characteristics = (
        get_segment_characteristics(df)
    )

    assert (
        characteristics["normalized"][
            "Average Age"
        ] == 0
    ).all()


def test_invalid_comparison_feature(segmented_df):

    with pytest.raises(SegmentChartError):

        create_feature_comparison_chart(
            segmented_df,
            "CustomerID"
        )


def test_invalid_percentage_option(segmented_df):

    with pytest.raises(SegmentChartError):

        create_gender_comparison_chart(
            segmented_df,
            percentage="yes"
        )


def test_original_dataset_unchanged(segmented_df):

    original = segmented_df.copy(deep=True)

    run_segment_charts(segmented_df)

    pd.testing.assert_frame_equal(
        original,
        segmented_df
    )


@pytest.mark.parametrize("k", [2, 3, 5, 9])
def test_variable_cluster_counts(
    segmented_df,
    k
):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = [
        i % k for i in range(len(df))
    ]

    prepared = prepare_chart_data(df)

    assert len(prepared["summary"]) == k

    assert prepared["summary"][
        "Customers"
    ].sum() == 9


def test_nonconsecutive_cluster_ids(segmented_df):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = df[
        CLUSTER_COLUMN
    ].map({0: 1, 1: 4, 2: 8})

    prepared = prepare_chart_data(df)

    assert prepared["summary"][
        CLUSTER_COLUMN
    ].tolist() == [1, 4, 8]


def test_customer_records_preserved(
    segmented_df,
    result
):

    pd.testing.assert_frame_equal(
        segmented_df,
        result["named_dataset"][
            segmented_df.columns
        ]
    )
