
"""Tests for customer filtering, searching and export."""

from io import BytesIO

import pandas as pd
import pytest

from src.segmentation_config import (
    CUSTOMER_ID_COLUMN,
    CLUSTER_COLUMN,
    SEGMENT_NAME_COLUMN,
    GENDER_COLUMN,
    AGE_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN
)

from src.segment_filters import (
    SegmentFilterError,
    prepare_customer_records,
    get_segment_filter_options,
    validate_filter_range,
    filter_segmented_customers,
    search_customer_records,
    sort_customer_records,
    get_segment_filter_summary,
    get_filtered_segment_distribution,
    export_customer_records,
    run_segment_filtering
)


@pytest.fixture
def segmented_df():

    return pd.DataFrame({
        CUSTOMER_ID_COLUMN: range(1, 10),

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


def test_prepare_records(segmented_df):

    named = prepare_customer_records(
        segmented_df
    )

    assert len(named) == 9

    assert SEGMENT_NAME_COLUMN in named.columns


def test_filter_options(segmented_df):

    options = get_segment_filter_options(
        segmented_df
    )

    assert options["cluster_ids"] == [0, 1, 2]

    assert options["genders"] == [
        "Female", "Male"
    ]

    assert options["age_range"] == (22, 52)

    assert options["income_range"] == (20, 104)

    assert options["spending_range"] == (20, 84)


def test_no_filters(segmented_df):

    result = filter_segmented_customers(
        segmented_df
    )

    assert len(result) == 9


def test_segment_filter(segmented_df):

    named = prepare_customer_records(
        segmented_df
    )

    segment = named.loc[
        0, SEGMENT_NAME_COLUMN
    ]

    result = filter_segmented_customers(
        segmented_df,
        segments=[segment]
    )

    assert len(result) == 3

    assert (
        result[SEGMENT_NAME_COLUMN] == segment
    ).all()


def test_gender_filter(segmented_df):

    result = filter_segmented_customers(
        segmented_df,
        genders=["Female"]
    )

    assert len(result) == 4

    assert (
        result[GENDER_COLUMN] == "Female"
    ).all()


@pytest.mark.parametrize(
    "argument,bounds,expected",
    [
        ("age_range", (22, 26), 3),
        ("income_range", (60, 64), 3),
        ("spending_range", (80, 84), 3),
        ("age_range", (24, 24), 1),
        ("income_range", (200, 300), 0)
    ]
)
def test_range_filters(
    segmented_df,
    argument,
    bounds,
    expected
):

    result = filter_segmented_customers(
        segmented_df,
        **{argument: bounds}
    )

    assert len(result) == expected


def test_combined_filters(segmented_df):

    result = filter_segmented_customers(
        segmented_df,
        genders=["Female"],
        age_range=(30, 45),
        income_range=(60, 64),
        spending_range=(50, 54)
    )

    assert result[
        CUSTOMER_ID_COLUMN
    ].tolist() == [4, 6]


@pytest.mark.parametrize(
    "bounds",
    [
        (50, 20),
        (1,),
        "20-30",
        (float("inf"), 30),
        (float("nan"), 30),
        (True, 30)
    ]
)
def test_invalid_ranges(bounds):

    with pytest.raises(SegmentFilterError):

        validate_filter_range(
            bounds, "Age"
        )


def test_invalid_segment(segmented_df):

    with pytest.raises(SegmentFilterError):

        filter_segmented_customers(
            segmented_df,
            segments=["Unknown Segment"]
        )


def test_invalid_gender(segmented_df):

    with pytest.raises(SegmentFilterError):

        filter_segmented_customers(
            segmented_df,
            genders=["Unknown"]
        )


def test_empty_selection(segmented_df):

    result = filter_segmented_customers(
        segmented_df,
        segments=[]
    )

    assert result.empty


def test_search_customer_id(segmented_df):

    result = filter_segmented_customers(
        segmented_df,
        query="5"
    )

    assert result[
        CUSTOMER_ID_COLUMN
    ].tolist() == [5]


def test_search_segment_name(segmented_df):

    named = prepare_customer_records(
        segmented_df
    )

    name = named.loc[
        0, SEGMENT_NAME_COLUMN
    ]

    result = search_customer_records(
        named,
        name.upper()
    )

    assert len(result) == 3


def test_literal_search(segmented_df):

    result = filter_segmented_customers(
        segmented_df,
        query=".*"
    )

    assert result.empty


def test_invalid_search(segmented_df):

    named = prepare_customer_records(
        segmented_df
    )

    with pytest.raises(SegmentFilterError):

        search_customer_records(named, 123)


def test_sort_ascending(segmented_df):

    result = sort_customer_records(
        segmented_df,
        sort_by=INCOME_COLUMN
    )

    assert result[
        INCOME_COLUMN
    ].is_monotonic_increasing


def test_sort_descending(segmented_df):

    result = sort_customer_records(
        segmented_df,
        sort_by=AGE_COLUMN,
        ascending=False
    )

    assert result[
        AGE_COLUMN
    ].is_monotonic_decreasing


def test_invalid_sort_column(segmented_df):

    with pytest.raises(SegmentFilterError):

        sort_customer_records(
            segmented_df,
            sort_by="Unknown"
        )


def test_filter_summary(segmented_df):

    filtered = filter_segmented_customers(
        segmented_df,
        age_range=(22, 26)
    )

    summary = get_segment_filter_summary(
        segmented_df,
        filtered
    )

    assert summary["total_customers"] == 9

    assert summary["matching_customers"] == 3

    assert summary["excluded_customers"] == 6

    assert summary["matching_percentage"] == 33.33

    assert summary["matching_segments"] == 1

    assert summary["average_age"] == 24

    assert summary["average_income"] == 22


def test_empty_filter_summary(segmented_df):

    filtered = filter_segmented_customers(
        segmented_df,
        query="No matching customer"
    )

    summary = get_segment_filter_summary(
        segmented_df,
        filtered
    )

    assert summary["matching_customers"] == 0

    assert summary["matching_percentage"] == 0

    assert summary["average_age"] is None

    assert summary["average_income"] is None

    assert summary["average_spending"] is None


def test_segment_distribution(segmented_df):

    named = prepare_customer_records(
        segmented_df
    )

    distribution = (
        get_filtered_segment_distribution(named)
    )

    assert distribution["Customers"].sum() == 9

    assert distribution[
        "Percentage"
    ].sum() == pytest.approx(100, abs=0.03)


def test_empty_distribution(segmented_df):

    named = prepare_customer_records(
        segmented_df
    )

    result = get_filtered_segment_distribution(
        named.iloc[:0]
    )

    assert result.empty


def test_csv_export(segmented_df):

    csv_data = export_customer_records(
        segmented_df
    )

    restored = pd.read_csv(
        BytesIO(csv_data)
    )

    pd.testing.assert_frame_equal(
        restored,
        segmented_df
    )


def test_safe_csv_export():

    df = pd.DataFrame({
        "Text": ["=1+1", "+123", "@value", "Normal"],
        "Number": [-10, 20, 30, 40]
    })

    restored = pd.read_csv(
        BytesIO(export_customer_records(df))
    )

    assert restored["Text"].tolist() == [
        "'=1+1", "'+123", "'@value", "Normal"
    ]

    assert restored["Number"].tolist() == [
        -10, 20, 30, 40
    ]


def test_empty_csv_export(segmented_df):

    csv_data = export_customer_records(
        segmented_df.iloc[:0]
    )

    restored = pd.read_csv(
        BytesIO(csv_data)
    )

    assert restored.empty

    assert list(restored.columns) == list(
        segmented_df.columns
    )


def test_segment_names_preserved(segmented_df):

    named = prepare_customer_records(
        segmented_df
    )

    filtered = filter_segmented_customers(
        segmented_df,
        age_range=(22, 26)
    )

    expected = named.loc[
        named[AGE_COLUMN].between(22, 26)
    ]

    assert filtered[
        SEGMENT_NAME_COLUMN
    ].tolist() == expected[
        SEGMENT_NAME_COLUMN
    ].tolist()


def test_original_dataset_unchanged(segmented_df):

    original = segmented_df.copy(deep=True)

    run_segment_filtering(
        segmented_df,
        genders=["Female"]
    )

    pd.testing.assert_frame_equal(
        segmented_df,
        original
    )


def test_complete_pipeline(segmented_df):

    result = run_segment_filtering(
        segmented_df,
        genders=["Female"],
        sort_by=AGE_COLUMN,
        ascending=False
    )

    assert result["status"] == "success"

    assert len(result["all_customers"]) == 9

    assert len(result["filtered_customers"]) == 4

    assert result["filtered_customers"][
        AGE_COLUMN
    ].is_monotonic_decreasing

    filtered_csv = pd.read_csv(
        BytesIO(result["filtered_csv"])
    )

    complete_csv = pd.read_csv(
        BytesIO(result["complete_csv"])
    )

    assert len(filtered_csv) == 4

    assert len(complete_csv) == 9
