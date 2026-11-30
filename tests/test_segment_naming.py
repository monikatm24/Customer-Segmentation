
"""
Automated tests for dynamic customer segment naming.
"""

import numpy as np
import pandas as pd
import pytest

from src.segmentation_config import (
    CLUSTER_COLUMN,
    INCOME_COLUMN,
    SPENDING_COLUMN,
    SEGMENT_NAME_COLUMN,
    get_cluster_color
)

from src.segment_naming import (
    SegmentNamingError,
    validate_segmented_dataset,
    validate_real_number,
    calculate_behavior_thresholds,
    classify_behavior,
    calculate_cluster_characteristics,
    generate_segment_names,
    get_segment_name_mapping,
    assign_segment_names,
    get_segment_details,
    get_naming_summary,
    run_segment_naming
)


# ========================================
# 1. Test datasets
# ========================================

@pytest.fixture
def segmented_df():

    return pd.DataFrame({
        "CustomerID": range(1, 16),

        "Gender": [
            "Male", "Female", "Male"
        ] * 5,

        "Age": [
            22, 24, 26,
            30, 32, 34,
            40, 42, 44,
            25, 27, 29,
            45, 47, 49
        ],

        INCOME_COLUMN: [
            20, 22, 24,
            60, 62, 64,
            100, 102, 104,
            20, 22, 24,
            100, 102, 104
        ],

        SPENDING_COLUMN: [
            20, 22, 24,
            50, 52, 54,
            80, 82, 84,
            80, 82, 84,
            20, 22, 24
        ],

        CLUSTER_COLUMN: [
            0, 0, 0,
            1, 1, 1,
            2, 2, 2,
            3, 3, 3,
            4, 4, 4
        ]
    })


@pytest.fixture
def naming_result(segmented_df):
    return run_segment_naming(segmented_df)


# ========================================
# 2. Dataset validation
# ========================================

def test_valid_dataset(segmented_df):
    assert validate_segmented_dataset(segmented_df)


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "dataset", 123]
)
def test_invalid_dataset_type(value):
    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(value)


def test_empty_dataset(segmented_df):
    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(
            segmented_df.iloc[0:0]
        )


@pytest.mark.parametrize(
    "column",
    [
        "CustomerID",
        "Gender",
        "Age",
        INCOME_COLUMN,
        SPENDING_COLUMN,
        CLUSTER_COLUMN
    ]
)
def test_missing_columns(segmented_df, column):
    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(
            segmented_df.drop(columns=column)
        )


def test_duplicate_columns(segmented_df):

    df = pd.concat(
        [segmented_df, segmented_df[[INCOME_COLUMN]]],
        axis=1
    )

    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(df)


@pytest.mark.parametrize(
    "value",
    [-1, 10, 100, 1.5, "1", True, None, np.nan]
)
def test_invalid_cluster_ids(segmented_df, value):

    df = segmented_df.copy()
    df[CLUSTER_COLUMN] = df[CLUSTER_COLUMN].astype(object)
    df.loc[0, CLUSTER_COLUMN] = value

    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(df)


def test_single_cluster(segmented_df):

    df = segmented_df.copy()
    df[CLUSTER_COLUMN] = 0

    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(df)


@pytest.mark.parametrize(
    "column",
    [INCOME_COLUMN, SPENDING_COLUMN]
)
@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf]
)
def test_invalid_numeric_values(
    segmented_df, column, value
):

    df = segmented_df.copy()
    df[column] = df[column].astype(float)
    df.loc[0, column] = value

    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(df)


@pytest.mark.parametrize(
    "column",
    [INCOME_COLUMN, SPENDING_COLUMN]
)
def test_non_numeric_columns(segmented_df, column):

    df = segmented_df.copy()
    df[column] = df[column].astype(str)

    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(df)


def test_negative_income(segmented_df):

    df = segmented_df.copy()
    df.loc[0, INCOME_COLUMN] = -10

    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(df)


@pytest.mark.parametrize("value", [0, 101, -5])
def test_invalid_spending_score(segmented_df, value):

    df = segmented_df.copy()
    df.loc[0, SPENDING_COLUMN] = value

    with pytest.raises(SegmentNamingError):
        validate_segmented_dataset(df)


# ========================================
# 3. Numerical validation
# ========================================

@pytest.mark.parametrize(
    "value",
    [0, 10, -5, 3.5, np.int64(4), np.float64(2.5)]
)
def test_valid_real_numbers(value):
    assert validate_real_number(value) == float(value)


@pytest.mark.parametrize(
    "value",
    [
        True, False, "20", None,
        np.nan, np.inf, -np.inf, 2 + 3j
    ]
)
def test_invalid_real_numbers(value):
    with pytest.raises(SegmentNamingError):
        validate_real_number(value)


# ========================================
# 4. Threshold calculation
# ========================================

def test_threshold_columns(segmented_df):

    result = calculate_behavior_thresholds(
        segmented_df
    )

    assert set(result) == {
        INCOME_COLUMN,
        SPENDING_COLUMN
    }


@pytest.mark.parametrize(
    "column",
    [INCOME_COLUMN, SPENDING_COLUMN]
)
def test_threshold_values(segmented_df, column):

    result = calculate_behavior_thresholds(
        segmented_df
    )[column]

    assert result["lower"] == pytest.approx(
        segmented_df[column].quantile(1 / 3)
    )

    assert result["upper"] == pytest.approx(
        segmented_df[column].quantile(2 / 3)
    )


def test_threshold_order(segmented_df):

    thresholds = calculate_behavior_thresholds(
        segmented_df
    )

    for result in thresholds.values():

        assert (
            result["minimum"]
            <= result["lower"]
            <= result["upper"]
            <= result["maximum"]
        )


def test_constant_thresholds(segmented_df):

    df = segmented_df.copy()
    df[INCOME_COLUMN] = 50

    thresholds = calculate_behavior_thresholds(df)

    assert thresholds[INCOME_COLUMN]["lower"] == 50
    assert thresholds[INCOME_COLUMN]["upper"] == 50


# ========================================
# 5. Behavior classification
# ========================================

@pytest.mark.parametrize(
    "value,expected",
    [
        (10, "Low"),
        (29.99, "Low"),
        (30, "Moderate"),
        (45, "Moderate"),
        (70, "Moderate"),
        (70.01, "High"),
        (100, "High")
    ]
)
def test_behavior_classification(value, expected):

    assert classify_behavior(
        value, 30, 70
    ) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (49, "Low"),
        (50, "Moderate"),
        (51, "High")
    ]
)
def test_equal_thresholds(value, expected):

    assert classify_behavior(
        value, 50, 50
    ) == expected


def test_reversed_thresholds():

    with pytest.raises(SegmentNamingError):
        classify_behavior(50, 70, 30)


# ========================================
# 6. Cluster characteristics
# ========================================

def test_characteristics_count(segmented_df):

    result = calculate_cluster_characteristics(
        segmented_df
    )

    assert len(result) == 5


def test_customer_counts(segmented_df):

    result = calculate_cluster_characteristics(
        segmented_df
    )

    assert result["Customers"].tolist() == [3] * 5
    assert result["Customers"].sum() == 15


def test_customer_percentages(segmented_df):

    result = calculate_cluster_characteristics(
        segmented_df
    )

    assert result["Percentage"].sum() == (
        pytest.approx(100)
    )


def test_average_income(segmented_df):

    result = calculate_cluster_characteristics(
        segmented_df
    )

    assert result["Average Income (k$)"].tolist() == [
        22, 62, 102, 22, 102
    ]


def test_average_spending(segmented_df):

    result = calculate_cluster_characteristics(
        segmented_df
    )

    assert result["Average Spending Score"].tolist() == [
        22, 52, 82, 82, 22
    ]


# ========================================
# 7. Dynamic segment names
# ========================================

def test_expected_segment_names(segmented_df):

    segments = generate_segment_names(segmented_df)

    mapping = get_segment_name_mapping(segments)

    assert mapping == {
        0: "Budget Customers",
        1: "Balanced Customers",
        2: "Premium Customers",
        3: "High Spenders",
        4: "High Potential Customers"
    }


def test_unique_segment_names(segmented_df):

    segments = generate_segment_names(segmented_df)

    assert segments[SEGMENT_NAME_COLUMN].is_unique


def test_segment_colors(segmented_df):

    segments = generate_segment_names(segmented_df)

    for _, row in segments.iterrows():

        assert row["Color"] == get_cluster_color(
            int(row[CLUSTER_COLUMN])
        )


def test_segment_descriptions(segmented_df):

    segments = generate_segment_names(segmented_df)

    assert segments["Description"].str.len().gt(0).all()


def test_duplicate_segment_names(segmented_df):

    df = segmented_df.copy()

    df[INCOME_COLUMN] = 50
    df[SPENDING_COLUMN] = 50

    segments = generate_segment_names(df)

    assert segments[SEGMENT_NAME_COLUMN].is_unique

    assert set(segments["Base Segment Name"]) == {
        "Balanced Customers"
    }

    assert segments.loc[
        segments[CLUSTER_COLUMN] == 0,
        SEGMENT_NAME_COLUMN
    ].iloc[0] == "Balanced Customers (Cluster 0)"


def test_cluster_label_independence(segmented_df):

    original = get_segment_name_mapping(
        generate_segment_names(segmented_df)
    )

    df = segmented_df.copy()

    replacement = {
        0: 4,
        1: 3,
        2: 2,
        3: 1,
        4: 0
    }

    df[CLUSTER_COLUMN] = (
        df[CLUSTER_COLUMN].map(replacement)
    )

    renamed = get_segment_name_mapping(
        generate_segment_names(df)
    )

    for old_id, new_id in replacement.items():
        assert original[old_id] == renamed[new_id]


def test_row_order_independence(segmented_df):

    original = generate_segment_names(segmented_df)

    shuffled = segmented_df.sample(
        frac=1,
        random_state=42
    )

    result = generate_segment_names(shuffled)

    pd.testing.assert_frame_equal(
        original,
        result
    )


@pytest.mark.parametrize("k", range(2, 11))
def test_variable_cluster_counts(segmented_df, k):

    df = segmented_df.copy()

    df[CLUSTER_COLUMN] = np.arange(len(df)) % k

    segments = generate_segment_names(df)

    assert len(segments) == k
    assert segments[SEGMENT_NAME_COLUMN].is_unique
    assert segments["Customers"].sum() == len(df)


# ========================================
# 8. Segment mapping
# ========================================

def test_valid_mapping(naming_result):

    mapping = naming_result["segment_mapping"]

    assert set(mapping) == set(range(5))


def test_empty_mapping():

    with pytest.raises(SegmentNamingError):
        get_segment_name_mapping(pd.DataFrame())


def test_missing_mapping_columns():

    with pytest.raises(SegmentNamingError):
        get_segment_name_mapping(
            pd.DataFrame({"Cluster": [0, 1]})
        )


def test_duplicate_mapping_ids(naming_result):

    segments = naming_result["segments"].copy()

    segments.loc[1, CLUSTER_COLUMN] = 0

    with pytest.raises(SegmentNamingError):
        get_segment_name_mapping(segments)


@pytest.mark.parametrize(
    "name",
    ["", " ", None, 123]
)
def test_invalid_mapping_names(naming_result, name):

    segments = naming_result["segments"].copy()

    segments[SEGMENT_NAME_COLUMN] = (
        segments[SEGMENT_NAME_COLUMN].astype(object)
    )

    segments.loc[0, SEGMENT_NAME_COLUMN] = name

    with pytest.raises(SegmentNamingError):
        get_segment_name_mapping(segments)


def test_duplicate_mapping_names(naming_result):

    segments = naming_result["segments"].copy()

    segments[SEGMENT_NAME_COLUMN] = "Same Name"

    with pytest.raises(SegmentNamingError):
        get_segment_name_mapping(segments)


# ========================================
# 9. Customer name assignment
# ========================================

def test_all_customers_named(naming_result):

    df = naming_result["named_dataset"]

    assert df[SEGMENT_NAME_COLUMN].notna().all()


def test_customer_count_preserved(
    segmented_df, naming_result
):

    assert len(
        naming_result["named_dataset"]
    ) == len(segmented_df)


def test_original_dataset_unchanged(segmented_df):

    original = segmented_df.copy(deep=True)

    run_segment_naming(segmented_df)

    pd.testing.assert_frame_equal(
        segmented_df,
        original
    )


def test_cluster_assignments_preserved(
    segmented_df, naming_result
):

    pd.testing.assert_series_equal(
        segmented_df[CLUSTER_COLUMN],
        naming_result["named_dataset"][CLUSTER_COLUMN]
    )


def test_original_columns_preserved(
    segmented_df, naming_result
):

    named = naming_result["named_dataset"]

    pd.testing.assert_frame_equal(
        segmented_df,
        named[segmented_df.columns]
    )


def test_missing_segment_mapping(
    segmented_df, naming_result
):

    segments = naming_result["segments"].iloc[:-1]

    with pytest.raises(SegmentNamingError):
        assign_segment_names(
            segmented_df,
            segments
        )


def test_existing_names_replaced(segmented_df):

    df = segmented_df.copy()
    df[SEGMENT_NAME_COLUMN] = "Old Name"

    result = run_segment_naming(df)

    assert "Old Name" not in (
        result["named_dataset"][SEGMENT_NAME_COLUMN]
        .unique()
    )

    assert (df[SEGMENT_NAME_COLUMN] == "Old Name").all()


# ========================================
# 10. Individual segment details
# ========================================

def test_segment_details(naming_result):

    details = get_segment_details(
        naming_result["segments"],
        2
    )

    assert details[SEGMENT_NAME_COLUMN] == (
        "Premium Customers"
    )

    assert details["Customers"] == 3


@pytest.mark.parametrize(
    "cluster_id",
    [-1, 5, 10, "2", True]
)
def test_invalid_segment_details(
    naming_result, cluster_id
):

    with pytest.raises(SegmentNamingError):
        get_segment_details(
            naming_result["segments"],
            cluster_id
        )


# ========================================
# 11. Naming summary
# ========================================

def test_summary_customer_count(naming_result):

    assert naming_result["summary"][
        "total_customers"
    ] == 15


def test_summary_segment_count(naming_result):

    assert naming_result["summary"][
        "total_segments"
    ] == 5


def test_summary_unique_names(naming_result):

    assert naming_result["summary"][
        "unique_segment_names"
    ] == 5


def test_summary_all_named(naming_result):

    assert naming_result["summary"][
        "all_customers_named"
    ] is True


def test_summary_largest_segment(naming_result):

    assert naming_result["summary"][
        "largest_segment_customers"
    ] == 3


def test_summary_smallest_segment(naming_result):

    assert naming_result["summary"][
        "smallest_segment_customers"
    ] == 3


def test_summary_missing_names(
    segmented_df, naming_result
):

    with pytest.raises(SegmentNamingError):
        get_naming_summary(
            segmented_df,
            naming_result["segments"]
        )


def test_summary_incorrect_names(naming_result):

    df = naming_result["named_dataset"].copy()

    df.loc[0, SEGMENT_NAME_COLUMN] = "Incorrect Name"

    with pytest.raises(SegmentNamingError):
        get_naming_summary(
            df,
            naming_result["segments"]
        )


# ========================================
# 12. Complete pipeline tests
# ========================================

def test_pipeline_success(naming_result):

    assert naming_result["status"] == "success"


def test_pipeline_required_keys(naming_result):

    required = {
        "status",
        "thresholds",
        "segments",
        "segment_mapping",
        "named_dataset",
        "summary",
        "naming_method",
        "lower_quantile",
        "upper_quantile"
    }

    assert required.issubset(naming_result)


def test_pipeline_determinism(segmented_df):

    first = run_segment_naming(segmented_df)
    second = run_segment_naming(segmented_df)

    assert first["segment_mapping"] == (
        second["segment_mapping"]
    )

    pd.testing.assert_frame_equal(
        first["named_dataset"],
        second["named_dataset"]
    )


def test_pipeline_preserves_index(segmented_df):

    df = segmented_df.copy()
    df.index = range(100, 115)

    result = run_segment_naming(df)

    pd.testing.assert_index_equal(
        df.index,
        result["named_dataset"].index
    )


def test_pipeline_preserves_model_metrics(segmented_df):

    df = segmented_df.copy()

    df["Distance to Centroid"] = 0.5
    df["Silhouette Score"] = 0.6

    result = run_segment_naming(df)

    pd.testing.assert_series_equal(
        df["Distance to Centroid"],
        result["named_dataset"]["Distance to Centroid"]
    )

    pd.testing.assert_series_equal(
        df["Silhouette Score"],
        result["named_dataset"]["Silhouette Score"]
    )
